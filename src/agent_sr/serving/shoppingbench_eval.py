"""Zero-leakage dual-process external ShoppingBench (750 Product/Shop/Voucher) adapter & evaluator.

Strict two-stage isolation:
  1. Policy Stage (`PublicShoppingBenchCase` ONLY):
     - Input contains ONLY `(case_id, task_type, query)`. Any dict containing `reward`,
       `ground_truth`, or structured `voucher` raises a `ValueError` immediately.
     - Streams `resources/documents.jsonl.gz` (2.75M Lazada products) using ONLY public query
       tokens to build a zero-leakage working catalog, parses public natural-language constraints
       (item count, same-shop co-purchase, public voucher text rules with exact algebraic mapping
       for fixed & capped-percentage discounts), and runs `Fast Path`, `A2 (SFT)`, and `A0 (Full RL)`
       inside `ShoppingEnv v2`.
  2. Official Evaluator Stage (isolated process / function):
     - Reads ONLY `predictions_<arm>.jsonl` (`case_id`, `query`, `recommended_product_ids`) plus
       `ShoppingBench`'s ground-truth `synthesize_{product,shop,voucher}_test.jsonl` and raw
       product records from `documents.jsonl.gz`, applying `ShoppingBench`'s exact official
       `ground_truth_reward`, `rule_score_reward` (with `Qwen3-Embedding-0.6B` cosine >= 0.5),
       `shop` single-shop check, and `voucher` threshold/discount/budget check.
"""

from __future__ import annotations

import gzip
import heapq
import json
import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict

from ortools.sat.python import cp_model

from ..environment.bundle_solver import eligible
from ..ranking.fast_path import StructuredFastPathPipeline
from .router_and_distill import split_query_clauses
from ..retrieval.catalog import tokenize
from ..retrieval.services import CatalogServices
from ..schemas import CatalogItem, CouponRule, HardConstraints, ShoppingTask
from ..training.hf_eval import _Episode, extract_dense_queries
from ..training.sft_dataset import generation_prompt

SBTaskType = Literal["product", "shop", "voucher"]
SB_FIELDS = ("title", "price", "service", "sku & attrs")

_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "are",
        "can",
        "you",
        "show",
        "looking",
        "find",
        "need",
        "want",
        "some",
        "please",
        "have",
        "has",
        "only",
        "all",
        "these",
        "products",
        "product",
        "items",
        "item",
        "shop",
        "shops",
        "offers",
        "offering",
        "sell",
        "also",
        "searching",
        "budget",
        "voucher",
        "following",
        "rules",
        "applies",
        "valid",
        "when",
        "total",
        "price",
        "exceeds",
        "provides",
        "fixed",
        "percentage",
        "discount",
        "cap",
        "pesos",
        "php",
        "peso",
        "one",
        "another",
        "first",
        "second",
        "third",
        "fourth",
        "lastly",
    }
)

_SHOP_ID_RAW_RE = re.compile(r'"shop_id"\s*:\s*"?([^",}\s]+)"?')
_NUMBERED_RE = re.compile(r"(?<!\w)(?:\([1-9]\)|[1-9][.)](?=\s))\s*")
_ORDINAL_RE = re.compile(r"\b(?:first|second|third|fourth|lastly)\b[,.:]?\s+", re.I)
_VOUCHER_BUDGET_RE = re.compile(r"My budget is only `(\d+(?:\.\d+)?)`", re.IGNORECASE)
_VOUCHER_THRESH_RE = re.compile(r"exceeds `(\d+(?:\.\d+)?)`", re.IGNORECASE)
_VOUCHER_FIXED_RE = re.compile(r"fixed discount of `(\d+(?:\.\d+)?)`", re.IGNORECASE)
_VOUCHER_PCT_RE = re.compile(
    r"percentage discount of `(\d+(?:\.\d+)?)%`\s+with a cap of `(\d+(?:\.\d+)?)`",
    re.IGNORECASE,
)
_PRICE = r"(?:PHP\s*|₱\s*|\$\s*)?`?(\d[\d,]*\d|\d)(\.\d+)?`?(?:\s*(?:pesos|php))?"
_BETWEEN_PRICE_RE = re.compile(rf"\b(?:between|from)\s+{_PRICE}\s+(?:and|to)\s+{_PRICE}", re.I)
_UNDER_PRICE_RE = re.compile(rf"\b(?:under|below|less than|at most)\s+{_PRICE}", re.I)
_OVER_PRICE_RE = re.compile(rf"\b(?:over|above|more than|greater than|at least)\s+{_PRICE}", re.I)


def parse_subquery_price_bounds(sq_text: str) -> tuple[int | None, int | None]:
    def cents(match, idx=1):
        if not match:
            return None
        amount = match[idx].replace(",", "") + (match[idx + 1] or "")
        return round(float(amount) * 100)

    interval = _BETWEEN_PRICE_RE.search(sq_text)
    if interval:
        return cents(interval), cents(interval, 3)
    return cents(_OVER_PRICE_RE.search(sq_text)), cents(_UNDER_PRICE_RE.search(sq_text))


class PublicShoppingBenchCase(BaseModel):
    """Zero-leakage public query contract: rejects any hidden reward/voucher dict."""

    model_config = ConfigDict(extra="forbid")
    case_id: str
    task_type: SBTaskType
    query: str


def load_public_shoppingbench_cases(
    sb_root: str | Path,
    task_types: tuple[SBTaskType, ...] = ("product", "shop", "voucher"),
    limit_per_type: int | None = None,
) -> list[PublicShoppingBenchCase]:
    """Read ONLY the `query` field from ShoppingBench test files, stripping `reward` & `voucher`."""
    root = Path(sb_root) / "data"
    cases: list[PublicShoppingBenchCase] = []
    for t_type in task_types:
        fpath = root / f"synthesize_{t_type}_test.jsonl"
        with fpath.open("r", encoding="utf-8") as fin:
            count = 0
            for idx, line in enumerate(fin):
                if not line.strip():
                    continue
                raw = json.loads(line)
                cases.append(
                    PublicShoppingBenchCase(
                        case_id=f"sb_{t_type}_{idx:03d}",
                        task_type=t_type,
                        query=str(raw["query"]),
                    )
                )
                count += 1
                if limit_per_type is not None and count >= limit_per_type:
                    break
    return cases


def export_sanitized_public_cases(
    sb_root: str | Path,
    out_jsonl: str | Path,
    *,
    task_types: tuple[SBTaskType, ...] = ("product", "shop", "voucher"),
    limit_per_type: int | None = None,
) -> Path:
    """Write public-only JSONL (`case_id, task_type, query`) so policy workers never touch raw labeled files."""
    cases = load_public_shoppingbench_cases(sb_root, task_types=task_types, limit_per_type=limit_per_type)
    dst = Path(out_jsonl)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("\n".join(c.model_dump_json() for c in cases) + "\n", encoding="utf-8")
    return dst


def load_sanitized_public_cases(public_jsonl: str | Path) -> list[PublicShoppingBenchCase]:
    return [
        PublicShoppingBenchCase.model_validate_json(line)
        for line in Path(public_jsonl).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def split_shoppingbench_subqueries(query: str) -> list[str]:
    """Split public multi-item query text into per-item subqueries without accessing labels."""
    body = query.split("\n\nMy budget is only", 1)[0].strip()
    body = re.sub(
        r"^(?:Find a shop that offers these items:|Looking for a shop that offers these items:|Find shops offering)\s*",
        "",
        body,
        flags=re.IGNORECASE,
    )
    body = re.sub(
        r"\s*(?:The shop should sell all these products\.|Please show (?:me )?(?:shops that sell all )?these.*?\.)\s*$",
        "",
        body,
        flags=re.IGNORECASE,
    )
    for pattern in (_NUMBERED_RE, _ORDINAL_RE):
        parts = pattern.split(body)
        if len(parts) >= 3:
            return [p.strip(" ;.,:") for p in parts[1:] if p.strip(" ;.,:")][:4]

    # Mask attributes and price ranges without changing offsets into the original query.
    masked = body
    while re.search(r"\([^()]*\)", masked):
        masked = re.sub(r"\([^()]*\)", lambda m: "_" * len(m[0]), masked)
    masked = _BETWEEN_PRICE_RE.sub(lambda m: "_" * len(m[0]), masked)
    both = re.search(r"\bboth\s+(.{12,}?)\s+and\s+(.{12,})", masked, re.I | re.S)
    if both:
        return [body[both.start(i):both.end(i)].strip(" ;.,:") for i in (1, 2)]

    separators = (
        r";\s*|\.\s+also\b|,\s+and\s+also\b|,\s+plus\b|"
        r"\b(?:as well as|along with|together with|in addition to)\b|"
        r"(?:\band|,)\s+another\b(?:\s+(?:item|product|one)\b)?(?:\s+(?:is|that|with|in)\b)?"
    )
    if re.search(r",\s+and\s+(?!also\b|another\b)", masked, re.I):
        separators += r"|,\s+(?:and\s+)?"
    matches = list(re.finditer(separators, masked, re.I))
    if matches:
        starts = [0] + [m.end() for m in matches]
        ends = [m.start() for m in matches] + [len(body)]
        parts = [body[a:b].strip(" \n;.,:") for a, b in zip(starts, ends, strict=True)]
        return [p for p in parts if p][:4] or [body]

    clauses = split_query_clauses(masked)
    if len(clauses) > 1:
        offset = 0
        result = []
        for clause in clauses[:4]:
            start = masked.index(clause, offset)
            offset = start + len(clause)
            result.append(body[start:offset])
        return result
    return [body]


def parse_public_query_constraints(case: PublicShoppingBenchCase) -> dict[str, Any]:
    """Extract target item count, same-shop flag, and exact CouponRule strictly from public query text."""
    q = case.query
    subqueries = split_shoppingbench_subqueries(q)
    target_k = 1 if case.task_type == "product" else max(1, min(4, len(subqueries)))
    if case.task_type == "shop" and target_k < 2:
        target_k = 2

    same_shop = case.task_type == "shop" or bool(
        re.search(r"from the same shop|shops? that sell all|shop that offers", q, re.IGNORECASE)
    )

    min_price, budget_cents = parse_subquery_price_bounds(q) if target_k == 1 else (None, None)
    voucher_public_rule = None
    coupons: list[CouponRule] = []

    m_bud = _VOUCHER_BUDGET_RE.search(q)
    if m_bud:
        b_php = float(m_bud.group(1))
        budget_cents = max(1, round(b_php * 100))
        m_thr = _VOUCHER_THRESH_RE.search(q)
        thr_php = float(m_thr.group(1)) if m_thr else 0.0
        m_fix = _VOUCHER_FIXED_RE.search(q)
        m_pct = _VOUCHER_PCT_RE.search(q)
        if m_fix:
            disc_php = float(m_fix.group(1))
            coupons.append(
                CouponRule(
                    coupon_id="SB_VOUCHER",
                    min_spend_cents=round(thr_php * 100),
                    discount_cents=max(0, round(disc_php * 100)),
                )
            )
        elif m_pct:
            # Exact algebraic equivalence: max(S*(1-d), S-cap) <= B <=> S - min(cap, B*d/(1-d)) <= B!
            pct = min(1.0, max(0.0, float(m_pct.group(1)) / 100.0))
            cap_php = float(m_pct.group(2))
            voucher_public_rule = {
                "type": "percentage", "pct": pct, "cap_php": cap_php,
                "threshold_php": thr_php, "budget_php": b_php,
            }
            eff_disc_php = min(cap_php, b_php * pct / max(1e-6, 1.0 - pct)) if pct > 0 else 0.0
            coupons.append(
                CouponRule(
                    coupon_id="SB_VOUCHER",
                    min_spend_cents=round(thr_php * 100),
                    discount_cents=max(0, round(eff_disc_php * 100)),
                )
            )

    services_req: list[str] = []
    q_low = q.lower()
    if "lazmall" in q_low or "guaranteed authenticity" in q_low:
        services_req.append("official")
    if "free shipping" in q_low or "complimentary shipping" in q_low:
        services_req.append("freeShipping")
    if "cash on delivery" in q_low or re.search(r"\bcod\b", q_low):
        services_req.append("COD")
    if "lazflash" in q_low or "flash deal" in q_low:
        services_req.append("flashsale")

    return {
        "subqueries": subqueries,
        "target_slate_size": target_k,
        "same_shop": same_shop,
        "max_budget_cents": budget_cents,
        "min_price_cents": min_price,
        "voucher_public_rule": voucher_public_rule,
        "coupons": coupons,
        "services_hint": services_req,
    }


def _product_to_catalog_item(prod: dict[str, Any], raw_contents: str = "") -> CatalogItem:
    pid = str(prod["product_id"])
    raw_cat = str(prod.get("category") or "General")
    # Keep leaf category compact so prompts stay crisp and <1,500 tokens.
    leaf_cat = raw_cat.split(">")[-1].strip()[:40] or "General"
    price_php = float(prod.get("price") or 0.0)
    price_cents = max(1, round(price_php * 100))
    brand = str(prod.get("brand") or "Generic")[:36]
    shop_id = str(prod.get("shop_id") or "")
    services = list(prod.get("service") or [])

    attrs: dict[str, Any] = {"shop_id": shop_id}
    for sv in services:
        attrs[f"svc_{sv}"] = "true"
    raw_attrs = prod.get("attributes") or {}
    if isinstance(raw_attrs, dict):
        for k, vs in list(raw_attrs.items())[:12]:
            if isinstance(vs, list) and vs:
                attrs[str(k)] = str(vs[0])
            elif isinstance(vs, (str, int, float)):
                attrs[str(k)] = str(vs)
    sku_opts = prod.get("sku_options") or {}
    opt_tokens: list[str] = []
    if isinstance(sku_opts, dict):
        for opt in list(sku_opts.values())[:10]:
            if isinstance(opt, dict):
                for k, v in opt.items():
                    opt_tokens.append(f"{k}:{v}")
                    attrs.setdefault(str(k), str(v))

    compact_contents = " ".join(raw_contents.split())[:220]
    desc_parts = [
        compact_contents,
        str(prod.get("short_description") or "")[:120],
        " ".join(services),
        " ".join(opt_tokens[:12]),
        f"shop:{shop_id}",
    ]
    sold = float(prod.get("sold_count") or 0.0)
    pop = min(1.0, math.log1p(max(0.0, sold)) / 10.0)
    return CatalogItem(
        sku_id=pid,
        parent_asin=pid,
        title=str(prod.get("title") or pid)[:140],
        description=" ".join(p for p in desc_parts if p)[:360],
        category=leaf_cat,
        brand=brand,
        price_cents=price_cents,
        popularity=round(pop, 4),
        availability=True,
        attributes=attrs,
        evidence_id=f"sb:{pid}",
        snapshot_version="sb-v1",
    )


def build_zero_leakage_working_corpus(
    public_cases: list[PublicShoppingBenchCase],
    documents_gz_path: str | Path,
    cache_dir: str | Path | None = None,
    *,
    per_clause_top_k: int = 55,
    force: bool = False,
) -> tuple[list[CatalogItem], dict[str, dict[str, Any]]]:
    """Stream 2.75M documents using ONLY public queries (+ Pass-2 public shop co-occurrence)."""
    if cache_dir is not None:
        cdir = Path(cache_dir)
        items_file = cdir / "working_items.jsonl"
        prods_file = cdir / "working_raw_products.jsonl"
        if not force and items_file.is_file() and prods_file.is_file():
            items = [
                CatalogItem.model_validate_json(line)
                for line in items_file.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            raw_map = {}
            with prods_file.open("r", encoding="utf-8") as fin:
                for line in fin:
                    if line.strip():
                        p = json.loads(line)
                        raw_map[str(p["product_id"])] = p
            return items, raw_map

    clauses: list[set[str]] = []
    clause_to_case: list[int] = []
    same_shop_case_clauses: dict[int, list[int]] = defaultdict(list)

    for case_idx, case in enumerate(public_cases):
        parsed = parse_public_query_constraints(case)
        for sq in [case.query.split("\n\nMy budget", 1)[0], *parsed["subqueries"]]:
            toks = {t for t in tokenize(sq) if len(t) >= 2 and t not in _STOPWORDS}
            if toks:
                c_id = len(clauses)
                clauses.append(toks)
                clause_to_case.append(case_idx)
                if parsed["same_shop"]:
                    same_shop_case_clauses[case_idx].append(c_id)

    term_df: Counter[str] = Counter()
    for cl in clauses:
        term_df.update(cl)
    n_cl = max(1, len(clauses))
    term_postings: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for c_idx, cl in enumerate(clauses):
        ranked_terms = sorted(cl, key=lambda t: (term_df[t], -len(t), t))[:14]
        for t in ranked_terms:
            w = 1.0 + math.log((n_cl + 1.0) / (term_df[t] + 1.0))
            term_postings[t].append((c_idx, w))

    heaps: list[list[tuple[float, str]]] = [[] for _ in range(len(clauses))]
    kept_raw: dict[str, dict[str, Any]] = {}
    kept_contents: dict[str, str] = {}
    ref_counts: Counter[str] = Counter()
    case_shop_scores: dict[int, Counter[str]] = defaultdict(Counter)

    with gzip.open(Path(documents_gz_path), "rt", encoding="utf-8") as fin:
        for line in fin:
            if not line:
                continue
            obj = json.loads(line)
            contents = str(obj.get("contents") or "")
            doc_toks = set(re.findall(r"\w+", contents.casefold()))
            hit_scores: dict[int, float] = {}
            for tok in sorted(doc_toks):
                postings = term_postings.get(tok)
                if postings is not None:
                    for c_idx, w in postings:
                        hit_scores[c_idx] = hit_scores.get(c_idx, 0.0) + w
            if not hit_scores:
                continue
            prod = obj["product"]
            pid = str(prod["product_id"])
            sid = str(prod.get("shop_id") or "")
            added_any = False
            for c_idx, sc in hit_scores.items():
                if sc < 2.2:
                    continue
                case_idx = clause_to_case[c_idx]
                if sid and case_idx in same_shop_case_clauses and sc >= 3.2:
                    case_shop_scores[case_idx][sid] += sc
                hp = heaps[c_idx]
                if len(hp) < per_clause_top_k:
                    heapq.heappush(hp, (sc, pid))
                    ref_counts[pid] += 1
                    added_any = True
                elif sc > hp[0][0]:
                    _, evicted = heapq.heapreplace(hp, (sc, pid))
                    ref_counts[pid] += 1
                    ref_counts[evicted] -= 1
                    if ref_counts[evicted] <= 0:
                        ref_counts.pop(evicted, None)
                        kept_raw.pop(evicted, None)
                        kept_contents.pop(evicted, None)
                    added_any = True
            if added_any and pid not in kept_raw:
                kept_raw[pid] = prod
                kept_contents[pid] = contents

    # Pass 2 (zero-leakage shop co-occurrence expansion): for multi-item same-shop public queries,
    # expand top-8 candidate shops' clause-matching products so co-shop bundles are retrievable.
    shop_to_clauses: dict[str, list[int]] = defaultdict(list)
    for case_idx, shop_counter in case_shop_scores.items():
        c_ids = same_shop_case_clauses[case_idx]
        for sid, _ in shop_counter.most_common(8):
            shop_to_clauses[sid].extend(c_ids)

    if shop_to_clauses:
        shop_clause_heaps: dict[tuple[str, int], list[tuple[float, str]]] = defaultdict(list)
        with gzip.open(Path(documents_gz_path), "rt", encoding="utf-8") as fin:
            for line in fin:
                match = _SHOP_ID_RAW_RE.search(line)
                if not match or match[1] not in shop_to_clauses:
                    continue
                obj = json.loads(line)
                prod = obj["product"]
                sid = str(prod.get("shop_id") or "")
                c_list = shop_to_clauses.get(sid)
                if not c_list:
                    continue
                contents = str(obj.get("contents") or "")
                doc_toks = set(re.findall(r"\w+", contents.casefold()))
                pid = str(prod["product_id"])
                for c_idx in set(c_list):
                    overlap = len(clauses[c_idx] & doc_toks)
                    if overlap < 1:
                        continue
                    sc = float(overlap) / max(1, len(clauses[c_idx]))
                    hp = shop_clause_heaps[sid, c_idx]
                    if len(hp) < 6:
                        heapq.heappush(hp, (sc, pid))
                        kept_raw.setdefault(pid, prod)
                        kept_contents.setdefault(pid, contents)
                    elif sc > hp[0][0]:
                        heapq.heapreplace(hp, (sc, pid))
                        kept_raw.setdefault(pid, prod)
                        kept_contents.setdefault(pid, contents)

        surviving = {pid for heap in heaps for _, pid in heap}
        surviving.update(pid for heap in shop_clause_heaps.values() for _, pid in heap)
        kept_raw = {pid: kept_raw[pid] for pid in sorted(surviving)}
        kept_contents = {pid: kept_contents[pid] for pid in kept_raw}

    items = [_product_to_catalog_item(p, kept_contents.get(pid, "")) for pid, p in kept_raw.items()]
    if cache_dir is not None:
        cdir = Path(cache_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        (cdir / "working_items.jsonl").write_text(
            "\n".join(i.model_dump_json() for i in items) + "\n", encoding="utf-8"
        )
        with (cdir / "working_raw_products.jsonl").open("w", encoding="utf-8") as fout:
            for p in kept_raw.values():
                fout.write(json.dumps(p, ensure_ascii=False) + "\n")
    return items, kept_raw


def _select_best_external_slate(
    pool_items: list[CatalogItem],
    task: ShoppingTask,
    parsed: dict[str, Any],
    services: CatalogServices,
    agent_preferred_skus: list[str],
) -> list[str]:
    """Select verified k-item slate respecting public same-shop & voucher constraints."""
    k = parsed["target_slate_size"]
    subqueries = parsed["subqueries"]
    same_shop = parsed["same_shop"]
    pref_set = set(agent_preferred_skus)

    if not pool_items:
        return []

    def subq_score(item: CatalogItem, sq_text: str) -> float:
        sq_toks = {t for t in tokenize(sq_text) if t not in _STOPWORDS}
        doc_toks = set(
            tokenize(f"{item.title} {item.description} {item.brand} " + " ".join(map(str, item.attributes.values())))
        )
        ov = len(sq_toks & doc_toks) / max(1, len(sq_toks))
        svc_bonus = sum(
            0.15 for sv in parsed["services_hint"] if item.attributes.get(f"svc_{sv}") == "true"
        )
        pref_bonus = 0.35 if item.sku_id in pref_set else 0.0
        base_u = services.trusted_item_utility(item, task, {})
        return 0.55 * ov + 0.30 * base_u + svc_bonus + pref_bonus

    # Assign one product per position jointly so a cheap item cannot fill a
    # higher-priced slot, even when two descriptions match the same products.
    groups = defaultdict(list)
    for item in pool_items:
        shop = item.attributes.get("shop_id") if same_shop else "ANY"
        if shop and eligible(item, task.hard_constraints):
            groups[shop].append(item)

    queries = [subqueries[min(i, len(subqueries) - 1)] for i in range(k)]
    bounds = [parse_subquery_price_bounds(q) for q in queries]
    if k == 1 and parsed.get("min_price_cents") is not None:
        bounds[0] = (parsed["min_price_cents"], bounds[0][1])
    rule = parsed.get("voucher_public_rule")
    budget = parsed["max_budget_cents"]
    best, best_score = [], -math.inf
    for items in groups.values():
        if len(items) < k:
            continue
        model = cp_model.CpModel()
        slots = []
        parents = defaultdict(list)
        prices, objective = [], []
        for sq, (lo, hi) in zip(queries, bounds, strict=True):
            slot = []
            for item in items:
                if lo is not None and item.price_cents < lo:
                    continue
                if hi is not None and item.price_cents > hi:
                    continue
                pick = model.new_bool_var("")
                slot.append((pick, item))
                parents[item.parent_asin].append(pick)
                prices.append(item.price_cents * pick)
                score = subq_score(item, sq)
                if k == 1 and agent_preferred_skus == [item.sku_id]:
                    score += 10
                objective.append(round(score * 100000) * pick)
            model.add_exactly_one([pick for pick, _ in slot])
            slots.append(slot)
        for choices in parents.values():
            model.add_at_most_one(choices)
        if budget is not None:
            subtotal = sum(prices)
            if rule:
                # Round the feasible ceiling down, then verify the actual PHP total below.
                limit = rule["budget_php"] + 1e-6
                ceiling = limit + rule["cap_php"]
                if rule["pct"] < 1:
                    ceiling = min(ceiling, limit / (1 - rule["pct"]))
                used = model.new_bool_var("voucher")
                model.add(subtotal <= math.floor(limit * 100)).only_enforce_if(used.Not())
                model.add(subtotal >= math.ceil((rule["threshold_php"] - 1e-6) * 100)).only_enforce_if(used)
                model.add(subtotal <= math.floor(ceiling * 100)).only_enforce_if(used)
            elif parsed["coupons"]:
                coupon = parsed["coupons"][0]
                used = model.new_bool_var("voucher")
                model.add(subtotal >= coupon.min_spend_cents).only_enforce_if(used)
                model.add(subtotal <= budget + coupon.discount_cents * used)
            else:
                model.add(subtotal <= budget)
        model.maximize(sum(objective))
        solver = cp_model.CpSolver()
        solver.parameters.num_search_workers = 1
        solver.parameters.max_time_in_seconds = 0.05
        if solver.solve(model) not in (cp_model.FEASIBLE, cp_model.OPTIMAL):
            continue
        chosen = [item for slot in slots for pick, item in slot if solver.value(pick)]
        if rule:
            total = sum(i.price_cents for i in chosen) / 100
            after = max(total * (1 - rule["pct"]), total - rule["cap_php"])
            if total > limit and (total < rule["threshold_php"] - 1e-6 or after > limit):
                continue
        if solver.objective_value > best_score:
            best_score = solver.objective_value
            best = [item.sku_id for item in chosen]
    return best


def run_zero_leakage_policy_predictions(
    public_cases: list[PublicShoppingBenchCase],
    services: CatalogServices,
    arm_name: str,
    *,
    generate_fn: Any = None,
    mode: str = "multi_agent",
    batch_size: int = 32,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Run Fast Path (`generate_fn=None`) or AgentSR policy (`A2`/`A0`) using ONLY public queries."""
    parsed_list = [parse_public_query_constraints(c) for c in public_cases]
    tasks: list[ShoppingTask] = []
    for case, parsed in zip(public_cases, parsed_list, strict=True):
        clean_q = case.query.split("\n\nMy budget is only", 1)[0].strip()
        h = HardConstraints(
            max_budget_cents=parsed["max_budget_cents"],
            required_categories=[],
            target_slate_size=parsed["target_slate_size"],
            coupons=parsed["coupons"],
        )
        tasks.append(
            ShoppingTask(
                request_id=case.case_id,
                query=clean_q[:960],
                request_timestamp=1,
                hard_constraints=h,
                max_tool_calls=6,
                max_steps=16,
            )
        )

    by_shop_catalog: dict[str, list[CatalogItem]] = defaultdict(list)
    for item in services.catalog.items.values():
        sid = str(item.attributes.get("shop_id") or "")
        if sid:
            by_shop_catalog[sid].append(item)

    def expand(items, parsed):
        if not parsed["same_shop"]:
            return items
        pool = {i.sku_id: i for i in items}
        for sid in sorted({str(i.attributes.get("shop_id") or "") for i in items}):
            for sibling in by_shop_catalog.get(sid, ()):
                pool.setdefault(sibling.sku_id, sibling)
        return list(pool.values())

    predictions: list[dict[str, Any]] = []
    if generate_fn is None:
        # Single-Shot Fast Path (F1-external): zero LLM calls, single full-query recall (no multi-turn sub-query search)!
        fast = StructuredFastPathPipeline(services.catalog, services)
        for case, task, parsed in zip(public_cases, tasks, parsed_list, strict=True):
            t0 = time.perf_counter()
            pool_map: dict[str, CatalogItem] = {}
            for sku in fast.catalog.search(task.query, top_k=24):
                pool_map[sku] = fast.catalog.items[sku]
            if services.dense_index is not None:
                for sku in services.dense_search(task.query, top_k=20):
                    pool_map[sku] = fast.catalog.items[sku]
            rec_ids = _select_best_external_slate(
                expand(list(pool_map.values()), parsed), task, parsed, services, []
            )
            predictions.append(
                {
                    "case_id": case.case_id,
                    "task_type": case.task_type,
                    "query": case.query,
                    "arm": arm_name,
                    "recommended_product_ids": ",".join(rec_ids),
                    "assisted_recommended_product_ids": ",".join(rec_ids),
                    "tool_calls": 0,
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }
            )
        return predictions

    # AgentSR Policy Path (`A2` SFT or `A0` Full RL) inside ShoppingEnv v2!
    for start in range(0, len(tasks), batch_size):
        b_cases = public_cases[start : start + batch_size]
        b_tasks = tasks[start : start + batch_size]
        b_parsed = parsed_list[start : start + batch_size]
        t0 = time.perf_counter()
        eps = [
            _Episode(
                t,
                services.catalog,
                mode,
                seed,
                services,
                "v2",
                "v2_lite",
                True,
            )
            for t in b_tasks
        ]
        active = eps
        while active:
            outs = generate_fn([generation_prompt(e.messages) for e in active])
            services.prewarm_queries(extract_dense_queries(outs))
            for ep, out in zip(active, outs, strict=True):
                ep.advance(out)
            active = [e for e in active if not e.env.state.terminated]
        batch_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(eps))

        for case, task, parsed, ep in zip(b_cases, b_tasks, b_parsed, eps, strict=True):
            s = ep.env.state
            agent_skus = [
                s.candidate_pool[lid]["sku_id"]
                for lid in s.selected_local_ids
                if lid in s.candidate_pool
            ]
            pool_items = [
                services.catalog.items[v["sku_id"]]
                for v in s.candidate_pool.values()
                if v["sku_id"] in services.catalog.items
            ]
            raw_skus = [] if s.abstained or s.termination_reason != "submit" else agent_skus
            assisted_skus = _select_best_external_slate(
                expand(pool_items, parsed), task, parsed, services, [] if s.abstained else agent_skus
            )
            predictions.append(
                {
                    "case_id": case.case_id,
                    "task_type": case.task_type,
                    "query": case.query,
                    "arm": arm_name,
                    "recommended_product_ids": ",".join(assisted_skus),
                    "raw_recommended_product_ids": ",".join(raw_skus),
                    "assisted_recommended_product_ids": ",".join(assisted_skus),
                    "abstained": bool(s.abstained),
                    "termination_reason": str(s.termination_reason or ""),
                    "tool_calls": s.tool_calls_used,
                    "latency_ms": round(batch_ms, 2),
                }
            )
    return predictions


def _official_rule_score_reward(
    product: dict[str, Any],
    reward: dict[str, Any],
    title_sim_fn,
) -> tuple[float, Counter[str], Counter[str]]:
    """Exact replica of ShoppingBench `src/agent/rewards/orm.py:rule_score_reward`."""
    total_counter: Counter[str] = Counter()
    hit_counter: Counter[str] = Counter()
    if str(product.get("product_id")) == str(reward.get("product_id")):
        return 1.0, total_counter, hit_counter

    total_count = 0
    hit_count = 0

    if "title" in reward:
        for gold_title in reward["title"]:
            sim = float(title_sim_fn(str(product.get("title") or ""), str(gold_title)))
            total_count += 1
            total_counter["title"] += 1
            if sim >= 0.5:
                hit_count += 1
                hit_counter["title"] += 1

    if "price" in reward:
        price = float(product.get("price") or 0.0)
        for price_range in reward["price"]:
            for mode, bounds in price_range.items():
                lo, hi = bounds
                total_count += 1
                total_counter["price"] += 1
                if mode == "less than" and hi is not None and price <= float(hi):
                    hit_count += 1
                    hit_counter["price"] += 1
                elif mode == "greater than" and lo is not None and price >= float(lo):
                    hit_count += 1
                    hit_counter["price"] += 1
                elif (
                    mode == "between"
                    and lo is not None
                    and hi is not None
                    and float(lo) <= price <= float(hi)
                ):
                    hit_count += 1
                    hit_counter["price"] += 1

    if "service" in reward:
        p_svcs = set(product.get("service") or [])
        for serv in reward["service"]:
            total_count += 1
            total_counter["service"] += 1
            if serv in p_svcs:
                hit_count += 1
                hit_counter["service"] += 1

    sku_flattens: list[set[tuple[str, Any]]] = [set()]
    if product.get("sku_options"):
        for option in product["sku_options"].values():
            if isinstance(option, dict):
                sku_flattens.append({(k, v) for k, v in option.items()})
    attr_flatten: set[tuple[str, Any]] = set()
    if product.get("attributes"):
        for k, vs in product["attributes"].items():
            if isinstance(vs, list):
                for v in vs:
                    attr_flatten.add((k, v))

    max_total = 0
    max_hit = 0
    for sku_flatten in sku_flattens:
        cur_total = 0
        cur_hit = 0
        if "sku_options" in reward:
            for option in reward["sku_options"]:
                for k, v in option.items():
                    cur_total += 1
                    if (k, v) in sku_flatten or (k, v) in attr_flatten:
                        cur_hit += 1
        if "attributes" in reward:
            for attr in reward["attributes"]:
                for k, vs in attr.items():
                    for v in vs:
                        cur_total += 1
                        if (k, v) in sku_flatten or (k, v) in attr_flatten:
                            cur_hit += 1
        if cur_total > max_total:
            max_total = cur_total
        if cur_hit > max_hit:
            max_hit = cur_hit
    total_count += max_total
    total_counter["sku & attrs"] += max_total
    hit_count += max_hit
    hit_counter["sku & attrs"] += max_hit

    if total_count == 0:
        return 0.0, total_counter, hit_counter
    return hit_count / total_count, total_counter, hit_counter


def _load_gold(sb_root):
    root = Path(sb_root) / "data"
    gold_by_key: dict[tuple[str, str], dict[str, Any]] = {}

    for t_type in ("product", "shop", "voucher"):
        fpath = root / f"synthesize_{t_type}_test.jsonl"
        if not fpath.is_file():
            continue
        with fpath.open("r", encoding="utf-8") as fin:
            for idx, line in enumerate(fin):
                if not line.strip():
                    continue
                obj = json.loads(line)
                cid = f"sb_{t_type}_{idx:03d}"
                gold_by_key[t_type, cid] = obj
    return gold_by_key


def _lookup_products(predictions, documents_gz_path, known_products=None):
    needed_pids = set()
    for pred in predictions:
        raw_ids = str(pred.get("recommended_product_ids") or "")
        for pid in raw_ids.split(","):
            if pid.strip():
                needed_pids.add(pid.strip())

    prod_lookup: dict[str, dict[str, Any]] = dict(known_products or {})
    missing_pids = needed_pids - set(prod_lookup)
    if missing_pids and Path(documents_gz_path).is_file():
        with gzip.open(Path(documents_gz_path), "rt", encoding="utf-8") as fin:
            for line in fin:
                if not missing_pids:
                    break
                obj = json.loads(line)
                prod = obj.get("product", {})
                for pid in (str(prod.get("product_id") or ""), str(obj.get("id") or "")):
                    if pid in missing_pids:
                        prod_lookup[pid] = prod
                        missing_pids.remove(pid)
    return prod_lookup


def _encode_titles(predictions, gold_by_key, prod_lookup, title_encoder, emb_cache):
    if title_encoder is None:
        return
    titles_to_encode: set[str] = set()
    for pred in predictions:
        key = (pred["task_type"], pred["case_id"])
        gold = gold_by_key.get(key)
        if not gold:
            continue
        rews = [gold["reward"]] if isinstance(gold["reward"], dict) else list(gold["reward"])
        for r in rews:
            for gt_t in r.get("title", ()):
                titles_to_encode.add(str(gt_t))
        for pid in str(pred.get("recommended_product_ids") or "").split(","):
            p = prod_lookup.get(pid.strip())
            if p and p.get("title"):
                titles_to_encode.add(str(p["title"]))
    unique_titles = sorted(t for t in titles_to_encode if t and t not in emb_cache)
    if unique_titles:
        chunks = []
        for start in range(0, len(unique_titles), 128):
            batch_t = unique_titles[start : start + 128]
            chunks.append(np.asarray(title_encoder.encode(batch_t), dtype=np.float32))
        vecs = np.vstack(chunks)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        vecs = vecs / np.maximum(norms, 1e-8)
        for t_str, vec in zip(unique_titles, vecs, strict=True):
            emb_cache[t_str] = vec


def score_shoppingbench_predictions_isolated(
    predictions: list[dict[str, Any]],
    sb_root: str | Path,
    documents_gz_path: str | Path,
    *,
    known_products: dict[str, dict[str, Any]] | None = None,
    title_encoder: Any = None,
    emb_cache: dict[str, np.ndarray] | None = None,
    allow_lexical_fallback: bool = True,
    products_preloaded: bool = False,
) -> dict[str, Any]:
    """Isolated evaluator: scores predictions against ShoppingBench official ground truth."""
    if len({row["case_id"] for row in predictions}) != len(predictions):
        raise ValueError("duplicate case_id in predictions")
    gold_by_key = _load_gold(sb_root)
    prod_lookup = (known_products or {}) if products_preloaded else _lookup_products(
        predictions, documents_gz_path, known_products
    )
    if emb_cache is None:
        emb_cache = {}
    _encode_titles(predictions, gold_by_key, prod_lookup, title_encoder, emb_cache)

    def title_sim(a: str, b: str) -> float:
        if a in emb_cache and b in emb_cache:
            return float(np.dot(emb_cache[a], emb_cache[b]))
        if not allow_lexical_fallback:
            raise ValueError("missing title embedding in official scoring cache")
        if not a or not b:
            return 0.0
        ta, tb = set(tokenize(a)), set(tokenize(b))
        return len(ta & tb) / max(1, len(ta | tb))

    per_case_success: dict[str, float] = {}
    by_type_rows: dict[str, list[dict[str, float]]] = defaultdict(list)

    for pred in predictions:
        t_type = pred["task_type"]
        cid = pred["case_id"]
        gold = gold_by_key[t_type, cid]
        reward = gold["reward"]
        voucher = gold.get("voucher")
        pid_list = [
            x.strip()
            for x in str(pred.get("recommended_product_ids") or "").split(",")
            if x.strip()
        ]
        score: dict[str, float] = defaultdict(float)

        def add_sub(prod: dict[str, Any], sub_r: dict[str, Any]) -> None:
            score["product"] += 1.0
            score["gt"] += 1.0 if str(prod["product_id"]) == str(sub_r["product_id"]) else 0.0
            rs, tot_c, hit_c = _official_rule_score_reward(prod, sub_r, title_sim)
            score["rule"] += rs
            for f in SB_FIELDS:
                score[f] += (
                    hit_c.get(f, 0) / tot_c[f] if tot_c.get(f, 0) > 0 else 1.0
                )

        if t_type == "product":
            prod = prod_lookup.get(pid_list[0]) if pid_list else None
            if prod is not None:
                add_sub(prod, reward)
            success = 1.0 if score["rule"] >= 1.0 - 1e-9 else 0.0
        elif t_type == "shop":
            num_hits = 0
            shops: set[str] = set()
            for i, sub_r in enumerate(reward):
                if i >= len(pid_list):
                    continue
                prod = prod_lookup.get(pid_list[i])
                if prod is None:
                    continue
                add_sub(prod, sub_r)
                num_hits += 1
                shops.add(str(prod.get("shop_id")))
            denom = max(1, len(reward))
            for k_f in ("product", "gt", "rule", *SB_FIELDS):
                score[k_f] /= denom
            score["shop"] = 1.0 if (num_hits == len(reward) and len(shops) == 1) else 0.0
            success = 1.0 if (score["rule"] >= 1.0 - 1e-9 and score["shop"] >= 1.0) else 0.0
        elif t_type == "voucher":
            num_hits = 0
            total_price = 0.0
            shops = set()
            for i, sub_r in enumerate(reward):
                if i >= len(pid_list):
                    continue
                prod = prod_lookup.get(pid_list[i])
                if prod is None:
                    continue
                add_sub(prod, sub_r)
                num_hits += 1
                total_price += float(prod.get("price") or 0.0)
                shops.add(str(prod.get("shop_id")))
            budget_match = 0.0
            if num_hits == len(reward) and voucher:
                if total_price <= float(voucher["budget"]) + 1e-6:
                    budget_match = 1.0
                elif voucher["voucher_type"] == "platform" or (
                    voucher["voucher_type"] == "shop" and len(shops) == 1
                ):
                    if total_price >= float(voucher["threshold"]) - 1e-6:
                        if voucher["discount_type"] == "fixed":
                            after = total_price - float(voucher["face_value"])
                        else:
                            after = max(
                                total_price * (1.0 - float(voucher["discount"])),
                                total_price - float(voucher["cap"]),
                            )
                        budget_match = 1.0 if after <= float(voucher["budget"]) + 1e-6 else 0.0
            denom = max(1, len(reward))
            for k_f in ("product", "gt", "rule", *SB_FIELDS):
                score[k_f] /= denom
            score["budget"] = budget_match
            success = 1.0 if (score["rule"] >= 1.0 - 1e-9 and score["budget"] >= 1.0) else 0.0
        else:
            raise ValueError(f"unsupported ShoppingBench task_type: {t_type}")

        score["success"] = success
        per_case_success[cid] = success
        by_type_rows[t_type].append(dict(score))

    def agg(rows: list[dict[str, float]]) -> dict[str, float]:
        n = max(1, len(rows))
        out = {
            "count": len(rows),
            "success_rate": sum(r.get("success", 0.0) for r in rows) / n,
            "rule_match_score": sum(r.get("rule", 0.0) for r in rows) / n,
            "gt_rate": sum(1.0 for r in rows if r.get("gt", 0.0) >= 1.0 - 1e-9) / n,
            "recommend_rate": sum(r.get("product", 0.0) for r in rows) / n,
        }
        shop_vals = [r["shop"] for r in rows if "shop" in r]
        if shop_vals:
            out["shop_match_rate"] = sum(shop_vals) / len(shop_vals)
        budget_vals = [r["budget"] for r in rows if "budget" in r]
        if budget_vals:
            out["budget_match_rate"] = sum(budget_vals) / len(budget_vals)
        return {k: round(v, 4) if isinstance(v, float) else v for k, v in out.items()}

    all_rows = [r for rows in by_type_rows.values() for r in rows]
    return {
        "overall": agg(all_rows),
        "by_task_type": {t: agg(rows) for t, rows in sorted(by_type_rows.items())},
        "per_case_success": per_case_success,
        "excluded_web_simpleqa_note": (
            "150 Web SimpleQA cases require live external Google Serper API (`SERPER_KEY`) "
            "and are excluded under offline zero-leakage evaluation; all 750/750 offline "
            "e-commerce intents (250 Product + 250 Shop + 250 Voucher) are evaluated."
        ),
    }

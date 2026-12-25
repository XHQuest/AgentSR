"""Official ESCI candidate ranking and single-shot constrained catalog search."""

import time
from itertools import zip_longest
from typing import Any, Literal

import bm25s
import numpy as np
import polars as pl

from ..data.cleaners import GAINS
from ..data.task_generator import base_task_id
from ..environment.bundle_solver import eligible, solve_exact_bundle
from ..environment.reward import composite_reward
from ..evaluation.metrics import exact_at_k, mrr_at_k, ndcg_at_k
from ..harness.sensors import DeterministicHarness
from ..retrieval import rrf_fusion
from ..retrieval.catalog import tokenize
from ..retrieval.dense_index import TASK, DenseCatalogIndex, encode_texts, item_text
from ..retrieval.services import CatalogServices
from ..schemas import AgentState, ShoppingTask

FEATURES = [
    "bm25_score",
    "dense_cosine",
    "rrf_score",
    "exact_title_overlap",
    "brand_in_query",
    "title_len",
    "desc_len",
    "query_len",
]


def _us(df):
    if "product_locale" in df.columns:
        return df.filter(pl.col("product_locale") == "us")
    return df


def evaluate_esci_ranking(df: pl.DataFrame, score_col: str, k: int = 10) -> dict[str, float]:
    rows = _us(df).sort(["query_id", score_col], descending=[False, True], maintain_order=True)
    if "gain" not in rows.columns:
        rows = rows.with_columns(pl.col("esci_label").replace_strict(GAINS).alias("gain"))
    groups = rows.group_by("query_id", maintain_order=True).agg("gain")
    totals = np.zeros(5)
    for gains in groups["gain"].to_list():
        exact = [g == 1 for g in gains]
        totals += (
            ndcg_at_k(gains, gains, k),
            mrr_at_k(exact, k),
            exact_at_k(gains, 1),
            exact_at_k(gains, 5),
            sum(exact[:50]) / max(1, sum(exact)),
        )
    names = [f"NDCG@{k}", f"MRR@{k}", "Exact@1", "Exact@5", "Recall@50"]
    return dict(zip(names, (totals / max(1, len(groups))).tolist()))


def train_lgbm_esci_ranker(train_df: pl.DataFrame, feature_cols: list[str], seed: int = 42) -> Any:
    if "split" not in train_df.columns or not train_df["split"].eq("train").fill_null(False).all():
        raise ValueError("LambdaRank requires exclusively train rows")
    from lightgbm import LGBMRanker

    rows = _us(train_df).sort("query_id", maintain_order=True)
    labels = rows["esci_label"].replace_strict({"I": 0, "C": 1, "S": 2, "E": 3})
    group = rows.group_by("query_id", maintain_order=True).len()["len"].to_list()
    ranker = LGBMRanker(
        objective="lambdarank",
        ndcg_eval_at=[10],
        random_state=seed,
        label_gain=[0, 1, 10, 100],
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
    )
    return ranker.fit(
        rows.select(feature_cols).to_numpy(), labels.to_numpy(), group=group, eval_at=[10]
    )


def _text_features(query, title, brand, desc):
    words = set(tokenize(query))
    return (
        len(words.intersection(tokenize(title))) / max(1, len(words)),
        int(bool(brand) and brand.casefold() in query.casefold()),
        len(title),
        len(desc),
        len(query),
    )


def esci_features(rows, encoder, reranker=None):
    """Score complete, consecutive query groups. BM25 statistics are candidate-list local."""
    rows = rows.sort(["query_id", "product_id"])
    groups = rows.group_by("query_id", maintain_order=True).agg(pl.first("query"), pl.len())
    queries = encode_texts(encoder, groups["query"].to_list(), task_description=TASK)
    texts = []
    features = []
    pairs = []
    fields = ["query", "product_title", "product_brand", "product_description"]
    for q, title, brand, desc in rows.select(fields).fill_null("").iter_rows():
        text = f"{title} {brand} {desc}".strip()
        texts.append(text)
        if reranker is not None:
            pairs.append((q, text))
        features.append(_text_features(q, title, brand, desc))
    docs = encode_texts(encoder, texts, 256)
    result = np.empty((len(rows), len(FEATURES)))
    result[:, 3:] = features
    start = 0
    for vector, (_, query, size) in zip(queries, groups.iter_rows()):
        end = start + size
        index = bm25s.BM25()
        index.index([tokenize(t) or [""] for t in texts[start:end]], show_progress=False)
        bm = index.get_scores(tokenize(query))
        cosine = docs[start:end] @ vector
        fusion = rrf_fusion([np.argsort(-v, kind="stable").tolist() for v in (bm, cosine)])
        result[start:end, 0] = bm
        result[start:end, 1] = cosine
        result[start:end, 2] = [fusion[i] for i in range(size)]
        start = end
    frame = rows.select("query_id", "product_id", "split", "esci_label", "gain").hstack(
        pl.DataFrame(result, schema=FEATURES, orient="row")
    )
    if reranker is not None:
        frame = frame.with_columns(pl.Series("reranker", reranker.score_pairs(pairs)))
    return frame


class FastPathPipeline:
    def __init__(
        self,
        catalog_index,
        dense_index=None,
        query_encoder=None,
        reranker=None,
        *,
        env_version: Literal["v1", "v2"] = "v1",
        services: CatalogServices | None = None,
    ):
        self.env_version = env_version
        self.services = services
        self.catalog = catalog_index
        self.dense = dense_index
        self.encoder = query_encoder
        self.reranker = reranker

    def run(self, task):
        lexical = self.catalog.search(task.query, top_k=50)
        rankings = [list(lexical)]
        dense_scores = {}
        if self.dense is not None:
            query = encode_texts(self.encoder, [task.query], task_description=TASK)
            ids, values = self.dense.search(query)
            rankings.append(ids[0])
            dense_scores = dict(zip(ids[0], values[0]))
        fusion = rrf_fusion(rankings)
        ranked = list(fusion)
        items = self.catalog.items
        if self.reranker is not None and ranked:
            if hasattr(self.reranker, "score_pairs"):
                scores = self.reranker.score_pairs([(task.query, item_text(items[i])) for i in ranked])
            else:
                features = []
                for i in ranked:
                    item = items[i]
                    text = _text_features(task.query, item.title, item.brand, item.description)
                    features.append([lexical.get(i, 0), dense_scores.get(i, 0), fusion[i], *text])
                scores = self.reranker.predict(np.asarray(features))
            ranked = [i for i, _ in sorted(zip(ranked, scores, strict=True), key=lambda pair: -pair[1])]
        h = task.hard_constraints
        candidates = [items[i] for i in ranked]
        utilities = {i: 1 / r for r, i in enumerate(ranked, 1)}
        if self.services and self.dense is None and self.reranker is None:
            utilities = {i: self.services.trusted_item_utility(items[i], task, {}) for i in ranked}
            ranked.sort(key=lambda i: -utilities[i])
        solution = solve_exact_bundle(candidates, h, utilities)
        return _verified_state(self.catalog, task, ranked, solution, self.env_version)


def _verified_state(catalog, task, ranked, solution, version="v2"):
    ids = {sku: f"C{n:02d}" if version == "v2" else sku for n, sku in enumerate(ranked, 1)}
    selected = [ids[k] for k in solution.selected_sku_ids]
    h = task.hard_constraints
    state = AgentState(
        request_id=task.request_id,
        query=task.query,
        request_timestamp=task.request_timestamp,
        hard_constraints=h,
        catalog_version=catalog.catalog_version,
        index_version=catalog.index_version,
        candidate_pool={ids[k]: catalog.items[k].model_dump() for k in ranked},
        sku_to_local_id=ids,
        selected_local_ids=selected,
        applied_coupon_id=solution.applied_coupon_id,
        terminated=True,
        termination_reason="submit" if selected else "abstain",
        abstained=not selected,
    )
    verifier = DeterministicHarness(h)
    raw = list(ids.values())[: h.target_slate_size]
    raw_bad = bool(raw) and not verifier.verify_slate(state, raw).valid
    post_bad = (
        bool(selected) and not verifier.verify_slate(state, selected, solution.applied_coupon_id).valid
    )
    return state, raw_bad, post_bad


class StructuredFastPathPipeline:
    def __init__(self, catalog_index=None, services: CatalogServices | None = None):
        if isinstance(catalog_index, CatalogServices):
            services = catalog_index
        self.services = services or CatalogServices(catalog_index)
        self.catalog = self.services.catalog

    def run(self, task):
        h = task.hard_constraints
        hits = self.catalog.search(task.query, top_k=40)
        ceiling = h.max_budget_cents
        if ceiling is not None:
            ceiling += max((c.discount_cents for c in h.coupons), default=0)
        groups = []
        for cat in dict.fromkeys(h.required_categories or (None,)):
            # Hard attributes can be disjunctive and numeric, so leave their typed
            # comparisons to eligible() except for singleton string brands.
            brands = h.required_attributes.get("brand", ())
            attrs = {"brand": brands[0]} if len(brands) == 1 else {}
            group = self.services.structured_filter(task.query, cat, ceiling, attrs, 12, h)
            # Keep the price witnesses when three categories compete for
            # space, reserving a few positions for the global lexical ranking.
            keys = list(group)
            if len(set(h.required_categories)) >= 3 and len(keys) > 9:
                cheapest = sorted(keys, key=lambda k: self.catalog._prices_by_sku[k])[:4]
                keys = list(dict.fromkeys(cheapest + keys))[:9]
            groups.append(keys)
        items = self.catalog.items
        pool = {}
        for batch in zip_longest(*groups):
            for sku in batch:
                if sku is not None and len(pool) < 32:
                    pool[sku] = items[sku]
        for sku in hits:
            if len(pool) >= 32:
                break
            if eligible(items[sku], h):
                pool[sku] = items[sku]
        scores = {sku: self.services.trusted_item_utility(item, task, {}) for sku, item in pool.items()}
        ranked = sorted(pool, key=lambda k: (-scores[k], k))
        solution = solve_exact_bundle(list(pool.values()), h, item_scores=scores, time_limit_s=0.05)
        return _verified_state(self.catalog, task, ranked, solution)


def evaluate_fast_path_track_c(
    tasks: list[ShoppingTask],
    catalog_index: Any,
    dense_index: DenseCatalogIndex | None = None,
    query_encoder: Any = None,
    reranker: Any = None,
    mode: Literal["f0_neural", "f1_structured"] = "f0_neural",
    services: CatalogServices | None = None,
) -> dict[str, Any]:
    services = services or CatalogServices(catalog_index, dense_index, query_encoder, reranker)
    pipeline = (
        StructuredFastPathPipeline(services)
        if mode == "f1_structured"
        else FastPathPipeline(
            catalog_index,
            services.dense_index,
            services.query_encoder,
            services.reranker,
            env_version="v2",
            services=services,
        )
    )
    levels = {f"L{i}": [] for i in range(1, 6)}
    all_rows, scores = [], {}
    for task in tasks:
        start = time.perf_counter_ns()
        state, raw, post = pipeline.run(task)
        elapsed = (time.perf_counter_ns() - start) / 1e6
        impossible = state.abstained and services.is_globally_infeasible(task.hard_constraints)
        reward = composite_reward(state, task, services.items_map, is_infeasible=impossible)
        success = reward > 0 if state.abstained else not post and reward >= 1.2 - 1e-12
        scores[task.request_id] = float(success)
        row = (success, raw, post, elapsed)
        levels.setdefault(task.request_id.split(":")[0], []).append(row)
        all_rows.append(row)

    def summarize(rows):
        values = np.asarray(rows or [(0, 0, 0, 0)], dtype=float)
        success, raw, post = values[:, :3].mean(axis=0).tolist()
        latency = np.percentile(values[:, 3], [50, 95, 99]).tolist()
        return {
            "count": len(rows),
            "verified_success_rate": success,
            "pre_solver_violation_rate": raw,
            "raw_violation_rate": raw if mode == "f0_neural" else post,
            "post_verifier_violation_rate": post,
            "latency_ms": dict(zip(["p50", "p95", "p99"], latency)),
        }

    return {
        "mode": mode,
        "overall": summarize(all_rows),
        "per_task_scores": scores,
        "base_task_ids": {t.request_id: base_task_id(t) for t in tasks},
        "by_level": {k: summarize(v) for k, v in levels.items()},
    }

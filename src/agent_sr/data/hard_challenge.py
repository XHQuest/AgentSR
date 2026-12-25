"""Construct witnessed challenge tasks and paired, train-only demonstrations."""

import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations, islice
from typing import Any

import numpy as np

from ..agents.inner_loop import InnerLoopRunner, call
from ..environment.bundle_solver import solve_exact_bundle
from ..environment.reward import compute_quality_components
from ..environment.shopping_env import ShoppingEnv
from ..harness.guides import ROLE_TOOLS
from ..harness.sensors import DeterministicHarness
from ..retrieval.catalog import tokenize
from ..retrieval.services import CatalogServices
from ..schemas import AgentState, CouponRule, HardConstraints, ShoppingTask
from ..training.sft_dataset import format_episode_messages, observation_message
from .task_generator import base_task_id

REQUESTS = (
    "Can you pair {}?",
    "I'd like {} together.",
    "What about {}?",
    "I'm shopping for {}.",
    "Could we bundle {}?",
    "My wishlist includes {}.",
    "Please price {} together.",
    "Any deals on {}?",
)


_STOP = {
    "with",
    "from",
    "this",
    "that",
    "your",
    "have",
    "will",
    "into",
    "over",
    "only",
    "also",
    "made",
    "more",
    "than",
    "each",
    "other",
    "includes",
    "included",
    "compatible",
    "replacement",
    "original",
    "genuine",
    "pack",
    "piece",
    "pieces",
    "black",
    "white",
    "inch",
    "inches",
    "size",
    "series",
    "model",
    "fits",
}


def product_clauses(query: str) -> list[str]:
    """Read quoted shopping-list entries from public text, preserving slot order."""
    return re.findall(r"“([^”]+)”", query)


def _description(item, blocked):
    brand = set(tokenize(item.brand))
    return list(
        dict.fromkeys(
            w
            for w in tokenize(item.title)
            if len(w) >= 4 and w.isalpha() and w not in blocked and w not in brand and w not in _STOP
        )
    )


def _description_pools(services, rows, brands, rng):
    """Index repeated product descriptions and find affordable long-tail variants."""
    floor = {c: np.percentile([i.price_cents for i in group], 20) for c, group in rows.items()}
    category_words = {w for cat in rows for w in tokenize(cat)}
    category_words.update(
        b.casefold() for counts in brands.values() for b, n in counts.items() if n >= 30
    )
    # Mine a price-sensitive variant from families sharing a description.
    families = {}
    for cat, group in rows.items():
        postings = defaultdict(list)
        for item in sorted(group, key=lambda i: i.price_cents):
            terms = _description(item, category_words)
            for words in combinations(terms[:6], 3):
                postings[words].append(item)
        families[cat] = [
            (items[0], words)
            for words, items in postings.items()
            if len(items) >= 8
            and items[0].price_cents > floor[cat]
            and items[2].price_cents > 1.3 * items[0].price_cents
        ]
        if not families[cat]:
            # For small catalogs there may be no repeated three-word families.
            candidates = [
                (item, tuple(_description(item, category_words)[:4]))
                for item in group
                if item.price_cents > floor[cat]
            ]
            families[cat] = [pair for pair in candidates if len(pair[1]) >= 3]
            if not families[cat] and len(group) < 1000:
                # Legacy fixtures have uniformly two-word titles.
                families[cat] = [pair for pair in candidates if len(pair[1]) == 2]
    contested = {}
    for cat, entries in families.items():
        offers = []
        rng.shuffle(entries)
        for i, words in entries:
            if len(rows[cat]) < 1000:
                break
            hits = services.structured_filter(" ".join(words), cat, 2.25 * i.price_cents, {}, 30)
            if i.sku_id not in list(hits)[:20]:
                offers.append((i, words))
            if len(offers) >= 200:
                break
        contested[cat] = offers or entries

    anchors = {}
    for cat, group in rows.items():
        choices = []
        for item in rng.sample(group, min(900, len(group))):
            if item.price_cents <= floor[cat] or not item.brand:
                continue
            words = _description(item, category_words)
            if len(words) >= 3:
                choices.append((item, tuple(words[:4])))
        anchors[cat] = choices or families[cat]
    return anchors, contested


def generate_hard_challenge_slice(
    services: CatalogServices,
    forbidden_base_ids: set[str],
    n_l3: int = 100,
    n_l4: int = 120,
    n_l5: int = 80,
    seed: int = 2026,
) -> list[ShoppingTask]:
    rng = random.Random(seed)
    rows, brands, minima = defaultdict(list), defaultdict(Counter), {}
    for i in services.items_map.values():
        if i.availability:
            rows[i.category].append(i)
            brands[i.category][i.brand] += 1
            key = (i.category, i.brand)
            if key not in minima or minima[key].price_cents > i.price_cents:
                minima[key] = i
    common = {cat: [b for b, _ in counts.most_common() if b] for cat, counts in brands.items()}
    if min(n_l3, n_l4, n_l5) < 0 or (len(rows) < 2 and n_l3 + n_l4 + n_l5):
        raise ValueError("need nonnegative counts and at least two available categories")
    descriptive_cats = []
    if n_l3 or n_l4:
        anchors, contested = _description_pools(services, rows, brands, rng)
        descriptive_cats = [cat for cat in rows if anchors[cat] and contested[cat]]
        if len(descriptive_cats) < 2:
            raise ValueError("insufficient categories with descriptive titles above the price floor")

    # Mine near misses offline. On large categories, first reject obvious
    # coupon matches in the separate clause results, then check the joint
    # query. Reserve the final 5% of the sampling budget for less contested
    # requests if the catalog runs out of difficult offers. Witness validation
    # is mandatory in both cases. Never use evaluated policy scores here.
    @lru_cache(8000)
    def price_order(cat, clause):
        return [
            services.items_map[k].price_cents
            for k in services.catalog.search(clause, 1000)
            if services.items_map[k].category == cat
        ]

    def sticker_prices(cat, clause, price):
        ranked = price_order(cat, clause)
        prices = set(islice((p for p in ranked if p <= price), 6))
        prices.update(services.items_map[k].price_cents for k in services.catalog.by_category[cat][:4])
        return prices

    appearances = Counter()
    tasks, used = [], set(forbidden_base_ids)
    for level, count in [(3, n_l3), (4, n_l4), (5, n_l5)]:
        made = 0
        for attempt in range(max(500, count * 4000)):
            if made == count:
                break
            size = 3 if level == 3 and len(descriptive_cats) >= 3 and rng.random() < 0.95 else 2
            cats = rng.sample(list(rows) if level == 5 else descriptive_cats, size)
            options = {}
            # Draw independent category examples for the negative constraints.
            # Keep the same seeded sampling stream across levels.
            sampled = [rng.choice(rows[c]) for c in cats]
            if level != 5:
                entries = [rng.choice(anchors[cats[0]])] + [rng.choice(contested[c]) for c in cats[1:]]
                target = [entry[0] for entry in entries]
                if len(rows[cats[-1]]) > 1000 and appearances[entries[-1][1]] >= 15:
                    continue
                if not target[0].brand or max(i.price_cents for i in target) > 1.6 * min(
                    i.price_cents for i in target
                ):
                    continue
                blocked = {w for i in target for w in tokenize(i.brand)}
                if any(blocked.intersection(words) for _, words in entries):
                    continue
                clauses = [" ".join(words) for _, words in entries]
                clauses[0] = f"{target[0].brand} {clauses[0]}"
            if level == 5:
                # Constraints apply globally. Recompute each category minimum over
                # the union of allowed brands, including cross-category matches.
                allowed = tuple(sorted({i.brand for i in sampled}))
                options["required_attributes"] = {"brand": allowed}
                target = [
                    min(
                        (minima[c, b] for b in allowed if (c, b) in minima), key=lambda i: i.price_cents
                    )
                    for c in cats
                ]
            if len({i.parent_asin for i in target}) != size:
                continue
            total = sum(i.price_cents for i in target)
            if total <= 0:
                continue
            budget = total + rng.randint(0, total // 50)
            if level == 4:
                other = next(
                    (b for c in cats for b in common[c] if b not in {i.brand for i in target}), None
                )
                if not other or total < 10:
                    continue
                options["excluded_attributes"] = {"brand": (other,)}
                # The preferred brand must require the coupon, even when
                # paired with the least expensive alternative in slot two.
                discount = total * 3 // 4
                cheapest_brand = services.catalog.by_cat_brand[cats[0], target[0].brand.casefold()][0]
                if (
                    len(rows[cats[0]]) > 1000
                    and services.items_map[cheapest_brand].price_cents
                    + services.catalog.min_price_by_category[cats[1]]
                    <= total - discount
                ):
                    continue
                if len(rows[cats[0]]) > 1000 and attempt < count * 3800:
                    left, right = [
                        sticker_prices(i.category, part, total) for i, part in zip(target, clauses)
                    ]
                    if any(95 * total // 100 <= a + b <= total for a in left for b in right):
                        continue
                options["coupons"] = (
                    CouponRule(
                        coupon_id="SAVE",
                        min_spend_cents=95 * total // 100,
                        discount_cents=discount,
                    ),
                )
                budget = total - discount
            if level == 5:
                coupon = made % 2 == 1
                if total < 510:
                    continue
                high = 110 if coupon else 115
                budget = rng.randint(max(500, (100 * total + high - 1) // high), 100 * total // 102)
                if budget <= max(i.price_cents for i in target):
                    continue
                if coupon:
                    # The full basket would qualify. Even after discount, spending
                    # the threshold on A plus B's minimum exceeds the budget.
                    threshold = total
                    options["coupons"] = (
                        CouponRule(
                            coupon_id="SAVE",
                            min_spend_cents=threshold,
                            discount_cents=total - budget,
                            applicable_categories=[cats[0]],
                        ),
                    )
            h = HardConstraints(
                required_categories=tuple(cats),
                target_slate_size=size,
                max_budget_cents=budget,
                **options,
            )
            prefs = {"brand": target[0].brand}
            signature = json.dumps([h.model_dump(), prefs], sort_keys=True)
            digest = hashlib.sha256(signature.encode()).hexdigest()[:20]
            base = f"L{level}-Hard:{digest}"
            if base in used or f"L{level}:{digest}" in used:
                continue
            if level == 5:
                subject = " and ".join(f"{i.brand} {i.category}".strip() for i in target)
            else:
                subject = ", ".join(f"“{part}”" for part in clauses)
            query = REQUESTS[made % len(REQUESTS)].format(subject)
            if level == 4:
                query += " Apply SAVE."
                if len(rows[cats[0]]) > 1000 and attempt < count * 3800:
                    # Mine a coupon conflict among the raw lexical head and
                    # cheap alternatives, independent of the evaluated solver.
                    prices = []
                    for c in cats:
                        hits = services.structured_filter(query, c, total, {}, 18, h)
                        prices.append({services.items_map[k].price_cents for k in hits})
                    left, right = prices
                    if any(95 * total // 100 <= a + b <= total for a in left for b in right):
                        continue

            task = ShoppingTask(
                request_id=base + ":0",
                query=query,
                request_timestamp=1,
                hard_constraints=h,
                soft_preferences=prefs,
            )
            if level == 5:
                if not services.is_globally_infeasible(h):
                    continue
            else:
                sol = solve_exact_bundle(target, h)
                if not sol.feasible or (level == 4 and sol.applied_coupon_id != "SAVE"):
                    continue
                if compute_quality_components(target, task)[0] < 0.30:
                    continue
            if level != 5:
                appearances[entries[-1][1]] += 1
            used.add(base)
            tasks.append(task)
            made += 1
        if made != count:
            raise ValueError(
                f"catalog cannot supply {count} distinct certified L{level}-Hard tasks (got {made})"
            )
    return tasks


class EnvV2ExpertPolicy:
    def __init__(self, services, task):
        self.services, self.task = services, task
        h = task.hard_constraints
        self.plan = []
        slots = min((task.max_steps - 1) // 2, task.max_tool_calls)
        cats = list(dict.fromkeys(h.required_categories)) or [None]
        brand = task.soft_preferences.get("brand", "")
        ceiling = h.max_budget_cents
        if ceiling is not None:
            ceiling += max((c.discount_cents for c in h.coupons), default=0)
        clauses = product_clauses(task.query)
        for n, cat in enumerate(cats[: max(1, slots - 2)]):
            if len(clauses) == len(cats):
                query = clauses[n]
            else:
                query = f"{brand if n == 0 else ''} {cat}".strip() if cat else task.query
            dense = n == 0 and not clauses and not task.query.startswith("Find ")
            self.plan.append(call("dense_search" if dense else "lexical_search", query=query, top_k=20))
        self.plan.append(call("filter_catalog", category=cats[-1], max_price_cents=ceiling, top_k=20))
        self.plan.append(call("solve_bundle"))
        if slots >= len(self.plan) + 2:
            self.plan.append(call("rank_candidates"))
        if len(self.plan) < slots:
            self.plan.append(call("verify_slate"))

    def act(self, state):
        ids = state.selected_local_ids
        n = state.tool_calls_used
        if (
            state.active_role == "planner"
            and n
            and self.plan[n - 1].tool == "solve_bundle"
            and state.last_observation.get("feasible") is False
            and not ids
        ):
            return call("stop", abstain=True)
        if n >= len(self.plan):
            return call("stop", local_ids=ids, coupon_id=state.applied_coupon_id)
        action = self.plan[n]
        if state.active_role == "planner":
            return call(
                "delegate", role="ranking" if action.tool in ROLE_TOOLS["ranking"] else "retrieval"
            )
        if action.tool == "rank_candidates":
            view = observation_message(
                {}, state.model_dump(), len(state.candidate_pool), "multi_agent", "v2"
            )
            visible = [row["id"] for row in json.loads(view["content"])["items"]]

            def utility(key):
                item = self.services.items_map[state.candidate_pool[key]["sku_id"]]
                return self.services.trusted_item_utility(item, self.task, state.retrieval_scores[key])

            return call("rank_candidates", local_ids=sorted(visible, key=utility, reverse=True))
        if action.tool == "verify_slate":
            return call("verify_slate", local_ids=ids, coupon_id=state.applied_coupon_id)
        return action


def synthesize_v2_compat_sft_records(
    services: CatalogServices, train_tasks: list[ShoppingTask], n_tasks: int = 640, seed: int = 42
) -> dict[str, list[dict[str, Any]]]:
    if n_tasks < 0:
        raise ValueError("expected a nonnegative task count")
    for task in train_tasks:
        if (
            any(task.soft_preferences.get(k, "train") != "train" for k in ("split", "_split"))
            or (
                "-Hard:" in task.request_id
                and "train"
                not in (task.soft_preferences.get("split"), task.soft_preferences.get("_split"))
            )
            or any(part in {"val", "test", "test_hard"} for part in task.request_id.split(":"))
        ):
            raise AssertionError("compatibility training requires train tasks only")
    tasks = list(train_tasks)
    random.Random(seed).shuffle(tasks)
    env = ShoppingEnv(services.catalog, services=services, env_version="v2")
    runner = InnerLoopRunner(env)
    result = {"multi_agent": [], "single_agent": []}
    for task in tasks:
        if len(result["multi_agent"]) >= n_tasks:
            break
        trace = runner.run(task, EnvV2ExpertPolicy(services, task), seed)
        state = trace.final_state
        if trace.raw_reward <= 0 or any(step.observation.get("violations") for step in trace.steps):
            continue
        if state.abstained:
            if not services.is_globally_infeasible(task.hard_constraints):
                continue
        else:
            items = [
                services.items_map[state.candidate_pool[k]["sku_id"]] for k in state.selected_local_ids
            ]
            if compute_quality_components(items, task)[0] < 0.25:
                continue
        payload = trace.model_dump(mode="json")
        for mode, records in result.items():
            turns = [{"role": "user", "content": task.public_task_json()}]
            for action in trace.actions:
                if mode == "single_agent" and action.tool == "delegate":
                    continue
                turns.extend(
                    [
                        {"role": "assistant", "content": action.model_dump_json(exclude={"tokens"})},
                        {"role": "tool", "content": ""},
                    ]
                )
            record = {
                "mode": mode,
                "request_id": task.request_id,
                "base_task_id": base_task_id(task),
                "messages": turns,
                "trace": payload,
            }
            record["messages"] = format_episode_messages(record, obs_version="v2")[1:]
            records.append(record)
    return result


def evaluate_clause_retrieval(tasks, services):
    """Budget-aware diagnostic using only public clauses and catalog evidence.

    Search the preferred brand first, then redistribute the remaining spend
    across the other slots. Keep at most 48 offers for a joint relevance solve.
    """
    scores = {}
    qualities = []
    for task in tasks:
        h = task.hard_constraints
        clauses = product_clauses(task.query)
        if not clauses or len(clauses) != len(h.required_categories):
            continue
        pool = {}
        coupon = next((c for c in h.coupons if not c.applicable_categories), None)
        remaining = h.max_budget_cents + (coupon.discount_cents if coupon else 0)
        minimum = coupon.min_spend_cents if coupon else 0
        for n, (text, cat) in enumerate(zip(clauses, h.required_categories, strict=True)):
            slots = len(clauses) - n
            # Allow some price variation around an equal share for each slot.
            ceiling = remaining if n == 0 or slots == 1 else round(remaining * 1.25 / slots)
            attrs = {"brand": task.soft_preferences["brand"]} if not n else {}
            hits = services.structured_filter(
                text,
                cat,
                ceiling,
                attrs,
                48 // len(clauses),
                h,
                min_price_cents=max(0, minimum) if slots == 1 else 0,
            )
            if not hits:
                break
            offers = [services.items_map[k] for k in hits]
            pool.update({i.sku_id: i for i in offers})
            terms = set(tokenize(text))
            anchor = max(
                offers,
                key=lambda i: (
                    len(terms.intersection(tokenize(i.brand + " " + i.title))),
                    -i.price_cents,
                ),
            )
            remaining -= anchor.price_cents
            minimum -= anchor.price_cents
        solution = solve_exact_bundle(
            list(pool.values()),
            h,
            {k: services.trusted_item_utility(i, task, {}) for k, i in pool.items()},
            time_limit_s=0.1,
        )
        selected = [pool[k] for k in solution.selected_sku_ids]
        ids = {i.sku_id: f"C{n:02d}" for n, i in enumerate(selected, 1)}
        state = AgentState(
            request_id=task.request_id,
            request_timestamp=task.request_timestamp,
            query=task.query,
            hard_constraints=h,
            catalog_version=services.catalog.catalog_version,
            sku_to_local_id=ids,
            candidate_pool={ids[i.sku_id]: i.model_dump() for i in selected},
        )
        valid = (
            solution.feasible
            and DeterministicHarness(h)
            .verify_slate(state, list(ids.values()), solution.applied_coupon_id)
            .valid
        )
        q = compute_quality_components(selected, task)[0] if valid else 0.0
        qualities.append(q)
        scores[task.request_id] = float(solution.feasible and q >= 0.2 - 1e-12)
    return {
        "count": len(scores),
        "verified_success_rate": sum(scores.values()) / max(1, len(scores)),
        "quality_at_least_030": sum(q >= 0.30 - 1e-12 for q in qualities) / max(1, len(scores)),
        "per_task_scores": scores,
    }

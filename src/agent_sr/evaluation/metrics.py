import json
import math
from collections import Counter, defaultdict
from itertools import product

import numpy as np

from ..environment.reward import compute_quality_components, proxy_cost
from ..harness.sensors import DeterministicHarness
from ..schemas import CatalogItem, ShoppingTask, TrajectoryTrace
from ..schemas.actions import LATENCY_MS


def ndcg_at_k(gains: list[float], ideal_gains: list[float], k: int = 10) -> float:
    """ESCI gains are already graded, so use linear DCG."""

    def dcg(values):
        return sum(g / math.log2(i + 2) for i, g in enumerate(values[: max(k, 0)]))

    ideal = dcg(sorted(ideal_gains, reverse=True))
    return dcg(gains) / ideal if ideal else 0.0


def mrr_at_k(relevances: list[bool], k: int = 10) -> float:
    return next((1 / i for i, hit in enumerate(relevances[: max(k, 0)], 1) if hit), 0.0)


def exact_at_k(gains, k=10):
    """Fraction of returned results labeled Exact."""
    top = gains[: max(0, k)]
    return top.count(1.0) / max(len(top), 1)


def recall_at_k(ranked, relevant, k=10):
    relevant = set(relevant)
    return len(relevant.intersection(ranked[: max(k, 0)])) / max(len(relevant), 1)


def hr_at_k(ranked, target, k=10):
    return float(target in ranked[: max(k, 0)])


def tail_coverage(recommendations, tail_items):
    return recall_at_k(recommendations, tail_items, len(recommendations))


def category_entropy(categories: list[str]) -> float:
    return -sum(
        (n / len(categories)) * math.log(n / len(categories)) for n in Counter(categories).values()
    )


def evaluate_trajectories(
    traces: list[TrajectoryTrace],
    tasks: dict[str, ShoppingTask],
    q_min: float = 0.2,
    infeasible_map: dict[str, bool] | None = None,
    catalog_map: dict[str, CatalogItem] | None = None,
) -> dict[str, float]:
    """Score policy submissions separately from verified delivery (including fallback).

    Generated L5 IDs denote certified negatives. For untagged abstentions, the runner's
    global solver reward distinguishes true from false abstentions.
    """
    counts = Counter()
    categories = []
    bundles = Counter()
    skus = set()

    def grounded(state, ids):
        return catalog_map is None or all(
            fact["sku_id"] in catalog_map and catalog_map[fact["sku_id"]].model_dump() == fact
            for fact in (state.candidate_pool[k] for k in ids)
        )

    def score(state, ids, task):
        items = [CatalogItem.model_validate(state.candidate_pool[k]) for k in ids]
        return compute_quality_components(items, task)[0]

    for trace in traces:
        s = trace.final_state
        task = tasks[s.request_id]
        harness = DeterministicHarness(task.hard_constraints)
        cost = proxy_cost(s, task)
        counts["cost"] += cost
        infeasible = (
            infeasible_map[s.request_id]
            if infeasible_map is not None
            else task.request_id.startswith("L5:") or (s.abstained and trace.raw_reward > 0)
        )
        counts["infeasible"] += infeasible
        counts["abstain"] += s.abstained
        correct = (
            infeasible
            and s.abstained
            and trace.raw_reward > 0
            and not s.violations
            and s.termination_reason == "abstain"
            and not s.selected_local_ids
            and s.applied_coupon_id is None
            and s.hard_constraints == task.hard_constraints
        )
        counts["tp"] += correct
        counts["false"] += s.abstained and not infeasible
        raw = harness.verify_slate(s, s.selected_local_ids, s.applied_coupon_id)
        submitted = s.termination_reason == "submit"
        valid = submitted and raw.valid and not s.violations and not s.abstained
        errors = list(s.violations)
        if valid and not grounded(s, s.selected_local_ids):
            valid = False
            errors.append({"code": "INVALID_EVIDENCE"})
        if submitted or s.selected_local_ids:
            errors.extend(raw.violations)
        counts["violation"] += bool(errors) or s.termination_reason == "invalid"
        counts["hallucinated"] += any(e["code"] == "HALLUCINATED_SKU" for e in errors)
        q = score(s, s.selected_local_ids, task) if valid else 0.0
        counts["quality"] += q
        counts["valid"] += valid
        success = correct or (valid and q >= q_min - 1e-12 and trace.raw_reward >= 0)
        counts["delivered"] += success
        counts["success"] += success
        repaired = any(step.observation.get("violations") for step in trace.steps[:-1])
        counts["attempts"] += repaired
        counts["repairs"] += repaired and valid
        ids, coupon = (
            (s.selected_local_ids, s.applied_coupon_id)
            if valid
            else (trace.fallback_local_ids, trace.fallback_coupon_id)
        )
        if ids:
            post = harness.verify_slate(s, ids, coupon)
            verified = post.valid and grounded(s, ids)
            counts["post"] += not verified
            counts["post_hall"] += any(e["code"] == "HALLUCINATED_SKU" for e in post.violations)
            if verified:
                if not valid and not success and score(s, ids, task) >= q_min - 1e-12:
                    counts["delivered"] += 1
                bundle = tuple(sorted(s.candidate_pool[k]["sku_id"] for k in ids))
                skus.update(bundle)
                bundles[bundle] += 1
                cats = [s.candidate_pool[i]["category"] for i in ids]
                categories.extend(cats)
                required = set(task.hard_constraints.required_categories)
                counts["coverage"] += (
                    len(required.intersection(cats)) / len(required) if required else 1
                )
        calls = [
            (a.tool, json.dumps(a.arguments, sort_keys=True))
            for a in trace.actions
            if a.tool in LATENCY_MS
        ]
        counts["tools"] += len(calls)
        counts["duplicates"] += len(calls) - len(set(calls))
    n = max(1, len(traces))
    return {
        "policy_submission_violation_rate": counts["violation"] / n,
        "delivered_success_rate": counts["delivered"] / n,
        "mean_quality_valid": counts["quality"] / max(1, counts["valid"]),
        "unique_sku_count": len(skus),
        "top_bundle_repeat_rate": max(bundles.values(), default=0) / max(1, sum(bundles.values())),
        "verified_success_rate": counts["success"] / n,
        "raw_violation_rate": counts["violation"] / n,
        "post_verifier_violation_rate": counts["post"] / n,
        "post_hard_violation": counts["post"] / n,
        "post_hallucinated_sku": counts["post_hall"] / n,
        "hallucinated_sku_rate": counts["hallucinated"] / n,
        "bundle_coverage": counts["coverage"] / max(1, len(traces) - counts["infeasible"]),
        "repair_success_rate": counts["repairs"] / max(1, counts["attempts"]),
        "false_abstention_rate": counts["false"] / max(1, len(traces) - counts["infeasible"]),
        "infeasible_f1": 2 * counts["tp"] / max(1, counts["infeasible"] + counts["abstain"]),
        "redundant_tool_rate": counts["duplicates"] / max(1, counts["tools"]),
        "cost_per_success": counts["cost"] / max(1, counts["success"]),
        "category_entropy": category_entropy(categories),
    }


def paired_bootstrap_ci(
    scores_a: list[float],
    scores_b: list[float],
    cluster_ids: list[str] | None = None,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Resample whole clusters with replacement, retaining observation weights."""
    n = len(scores_a)
    if (
        not n
        or n != len(scores_b)
        or n_resamples < 1
        or (cluster_ids is not None and len(cluster_ids) != n)
    ):
        raise ValueError("expected nonempty aligned pairs and positive resample count")
    diff = np.asarray(scores_a, dtype=float) - np.asarray(scores_b, dtype=float)
    if not np.isfinite(diff).all():
        raise ValueError("nonfinite scores")
    groups = defaultdict(list)
    for key, d in zip(range(n) if cluster_ids is None else cluster_ids, diff):
        groups[key].append(d)
    sizes = np.array([len(g) for g in groups.values()])
    totals = np.array([sum(g) for g in groups.values()])
    rng = np.random.default_rng(seed)
    draws = np.empty(n_resamples)
    for i in range(n_resamples):
        indices = rng.integers(len(groups), size=len(groups))
        draws[i] = totals[indices].sum() / sizes[indices].sum()
    low, high = np.quantile(draws, [0.025, 0.975])
    p = min(1.0, 2 * min(np.mean(draws <= 0), np.mean(draws >= 0)))
    return {
        "mean_diff": float(diff.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
        "p_value": float(p),
    }


def paired_cluster_sign_test(
    scores_a: list[float],
    scores_b: list[float],
    cluster_ids: list[str] | None = None,
    n_permutations: int = 10000,
    seed: int = 42,
) -> dict[str, float]:
    n = len(scores_a)
    if not n or len(scores_b) != n or n_permutations < 1:
        raise ValueError("expected aligned nonempty scores and positive permutations")
    diff = np.asarray(scores_a, dtype=float) - np.asarray(scores_b, dtype=float)
    if not np.isfinite(diff).all():
        raise ValueError("nonfinite scores")
    totals = Counter()
    for key, value in zip(range(n) if cluster_ids is None else cluster_ids, diff, strict=True):
        totals[key] += value
    values = np.array([v for v in totals.values() if v != 0])
    m = len(values)
    threshold = abs(diff.sum()) - 1e-12
    if m <= 16:
        signs = np.array(list(product((-1, 1), repeat=m)))
        p = np.mean(np.abs(signs @ values) >= threshold)
    else:
        rng = np.random.default_rng(seed)
        extreme = 0
        for start in range(0, n_permutations, 256):
            signs = rng.choice([-1.0, 1.0], (min(256, n_permutations - start), m))
            extreme += np.count_nonzero(np.abs(signs @ values) >= threshold)
        p = (extreme + 1) / (n_permutations + 1)
    return {"mean_diff": float(diff.mean()), "exact_or_mc_p_value": float(p), "nonzero_clusters": m}

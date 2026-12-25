"""Learned pre-execution Cost-Aware Router and Fast-Slow shortlist distillation (F2)."""

from __future__ import annotations

import math
import re
import time
from statistics import quantiles
from typing import Any

import numpy as np

try:
    import lightgbm as lgb
except ImportError:
    lgb = None  # type: ignore[assignment]


class _RidgeFallback:
    """Lightweight L2-regularized linear fallback when LightGBM is absent on macOS dev hosts."""

    def __init__(self, l2: float = 1e-2) -> None:
        self.l2 = l2
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.w_: np.ndarray | None = None
        self.b_: float = 0.0
        self.feature_importances_: np.ndarray = np.zeros(0)

    def _norm(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean_) / self.std_

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs) -> "_RidgeFallback":
        Xf = np.asarray(X, dtype=np.float64)
        yf = np.asarray(y, dtype=np.float64)
        self.mean_ = Xf.mean(axis=0)
        self.std_ = np.maximum(Xf.std(axis=0), 1e-6)
        Z = self._norm(Xf)
        self.b_ = float(yf.mean())
        yc = yf - self.b_
        reg = self.l2 * len(Xf) * np.eye(Z.shape[1])
        self.w_ = np.linalg.solve(Z.T @ Z + reg, Z.T @ yc)
        self.feature_importances_ = np.abs(self.w_)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Z = self._norm(np.asarray(X, dtype=np.float64))
        return Z @ self.w_ + self.b_

from ..data.task_generator import base_task_id
from ..environment.bundle_solver import eligible, solve_exact_bundle
from ..environment.reward import compute_quality_components, proxy_cost
from ..evaluation.metrics import evaluate_trajectories, paired_bootstrap_ci, paired_cluster_sign_test
from ..harness.sensors import DeterministicHarness
from ..ranking.fast_path import StructuredFastPathPipeline
from ..retrieval import CatalogIndex
from ..retrieval.catalog import document, tokenize
from ..retrieval.services import CatalogServices
from ..schemas import AgentState, CatalogItem, ShoppingTask, TrajectoryTrace
from ..schemas.state import public_soft_preferences

_MULTI_HOP_MARKERS = re.compile(
    r"\b(and|plus|with|also|both|bundle|together|pair|set|first|second|another)\b|;",
    re.IGNORECASE,
)
_CLAUSE_SPLIT_RE = re.compile(
    r"(?:;\s*|\.\s+|\s+\b(?:and also|plus|paired with|along with|together with|and a|and an)\b\s+)",
    re.IGNORECASE,
)


def split_query_clauses(query: str) -> list[str]:
    quoted = re.findall(r'["“]([^"“”]{8,})["”]', query)
    if quoted:
        return [item.strip() for item in quoted]
    query = re.split(r"\bApply\s+SAVE", query, flags=re.I)[0]
    parts = [p.strip(" ,.;:") for p in _CLAUSE_SPLIT_RE.split(query) if len(p.strip(" ,.;:")) >= 6]
    return parts if parts else [query.strip()]

ROUTER_FEATURE_NAMES = (
    "query_char_len",
    "query_token_count",
    "clause_count",
    "multihop_marker_count",
    "numeric_token_count",
    "target_slate_size",
    "required_cat_count",
    "cat_size_mismatch",
    "has_coupons",
    "coupon_count",
    "max_discount_ratio",
    "min_spend_to_budget_ratio",
    "required_attr_count",
    "excluded_attr_count",
    "soft_pref_count",
    "history_len",
    "cat_min_sum_to_budget_ratio",
    "budget_headroom_ratio",
    "bm25_top1_mean",
    "bm25_top5_mean",
    "bm25_top1_min_across_cats",
)


def extract_router_features(task: ShoppingTask, services: CatalogServices) -> np.ndarray:
    """Strictly pre-execution features (<0.3 ms) using only public task & lexical metadata."""
    q = task.query
    q_tokens = tokenize(q)
    clauses = split_query_clauses(q)
    markers = len(_MULTI_HOP_MARKERS.findall(q))
    num_toks = sum(any(ch.isdigit() for ch in tok) for tok in q_tokens)

    h = task.hard_constraints
    req_cats = list(h.required_categories)
    budget = float(h.max_budget_cents or 100_000)
    coupons = list(h.coupons)
    max_disc = max((c.discount_cents for c in coupons), default=0)
    min_spend = min((c.min_spend_cents for c in coupons), default=0)

    req_attr_cnt = sum(len(v) for v in h.required_attributes.values())
    exc_attr_cnt = sum(len(v) for v in h.excluded_attributes.values())
    prefs = public_soft_preferences(task.soft_preferences)

    min_cat_sum = sum(
        services.catalog.min_price_by_category.get(c, 50_000) for c in set(req_cats)
    )
    if len(set(req_cats)) < h.target_slate_size and req_cats:
        extra_cat = min(
            (services.catalog.min_price_by_category.get(c, 50_000) for c in req_cats),
            default=0,
        )
        min_cat_sum += extra_cat * (h.target_slate_size - len(set(req_cats)))

    scores = services.catalog.score_array(q)
    cat_top1s: list[float] = []
    cat_top5s: list[float] = []
    probe_cats = sorted(set(req_cats)) or [None]
    for cat in probe_cats:
        pos = services._positions.get(cat)
        if pos is None or not len(pos):
            cat_top1s.append(0.0)
            cat_top5s.append(0.0)
            continue
        top_pos = services.catalog.top_positions(scores, pos, 5)
        vals = [float(scores[p]) for p in top_pos]
        cat_top1s.append(vals[0] if vals else 0.0)
        cat_top5s.append(sum(vals) / max(1, len(vals)))

    feats = [
        float(len(q)),
        float(len(q_tokens)),
        float(len(clauses)),
        float(markers),
        float(num_toks),
        float(h.target_slate_size),
        float(len(set(req_cats))),
        float(abs(h.target_slate_size - len(set(req_cats)))),
        float(bool(coupons)),
        float(len(coupons)),
        float(max_disc) / max(1.0, budget),
        float(min_spend) / max(1.0, budget),
        float(req_attr_cnt),
        float(exc_attr_cnt),
        float(len(prefs)),
        float(len(task.user_history_summary)),
        float(min_cat_sum) / max(1.0, budget),
        float(budget + max_disc - min_cat_sum) / max(1.0, budget),
        float(sum(cat_top1s) / max(1, len(cat_top1s))),
        float(sum(cat_top5s) / max(1, len(cat_top5s))),
        float(min(cat_top1s) if cat_top1s else 0.0),
    ]
    return np.asarray(feats, dtype=np.float32)


def heuristic_rule_score(task: ShoppingTask, services: CatalogServices) -> float:
    """Interpretable baseline rule score prioritizing coupon/multi-clause/tight-budget tasks."""
    feats = extract_router_features(task, services)
    idx = {name: i for i, name in enumerate(ROUTER_FEATURE_NAMES)}
    score = 0.0
    if feats[idx["has_coupons"]] > 0:
        score += 2.0 * feats[idx["max_discount_ratio"]] + 1.0
    if feats[idx["clause_count"]] >= 2 or feats[idx["multihop_marker_count"]] >= 2:
        score += 1.2 + 0.2 * feats[idx["clause_count"]]
    if feats[idx["cat_min_sum_to_budget_ratio"]] > 0.85:
        score += 1.5
    if feats[idx["bm25_top1_min_across_cats"]] < 3.5:
        score += 0.8
    if feats[idx["required_cat_count"]] >= 2:
        score += 0.6
    return float(score)


class CostAwareRouter:
    """CPU LightGBM predictor of net Slow-over-Fast utility gain Delta_U = (S_slow - S_fast) - lambda * cost."""

    def __init__(self, cost_penalty: float = 0.04, seed: int = 42) -> None:
        self.cost_penalty = cost_penalty
        self.seed = seed
        self.gain_model: Any = None
        self.win_model = self.loss_model = self.cost_model = None
        self.positive_threshold_ = 0.0
        self.backend_name: str = "lightgbm" if lgb is not None else "ridge_fallback"

    def fit(
        self,
        tasks: list[ShoppingTask],
        services: CatalogServices,
        fast_scores: dict[str, float],
        slow_scores: dict[str, float],
        slow_costs: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        if not tasks:
            raise ValueError("router training requires non-empty tasks")
        X = np.vstack([extract_router_features(t, services) for t in tasks])
        gains = []
        wins, losses, costs = [], [], []
        for t in tasks:
            k = t.request_id
            sf = float(fast_scores[k])
            ss = float(slow_scores[k])
            cost = float((slow_costs or {}).get(k, 0.25))
            gains.append((ss - sf) - self.cost_penalty * cost)
            costs.append(cost)
            losses.append(int(sf > ss + 1e-9))
            wins.append(1 if ss > sf + 1e-9 else 0)
        y_gain = np.asarray(gains, dtype=np.float32)
        y_win = np.asarray(wins, dtype=np.int32)
        y_loss = np.asarray(losses, dtype=np.int32)
        y_cost = np.asarray(costs)
        self.positive_threshold_ = 0.0
        self.win_model = self.loss_model = self.cost_model = None
        if lgb is None:
            self.gain_model = _RidgeFallback().fit(X, y_gain)
        else:
            params = dict(
                n_estimators=120, learning_rate=0.05, num_leaves=15,
                min_child_samples=max(5, min(20, len(tasks) // 20)),
                random_state=self.seed, verbose=-1, n_jobs=1,
            )
            self.gain_model = lgb.LGBMRegressor(**params).fit(X, y_gain)
            if np.unique(y_win).size == 2 and np.unique(y_loss).size == 2:
                from sklearn.calibration import CalibratedClassifierCV
                from sklearn.dummy import DummyClassifier

                def calibrated(y):
                    folds = min(3, int(np.bincount(y).min()))
                    # A singleton minority cannot support stratified calibration.
                    if folds < 2:
                        return DummyClassifier(strategy="prior").fit(X, y)
                    return CalibratedClassifierCV(
                        lgb.LGBMClassifier(**params), cv=folds, ensemble=False
                    ).fit(X, y)

                self.win_model = calibrated(y_win)
                self.loss_model = calibrated(y_loss)
                self.cost_model = lgb.LGBMRegressor(**params).fit(X, y_cost)

        importances = dict(
            zip(
                ROUTER_FEATURE_NAMES,
                [float(v) for v in self.gain_model.feature_importances_],
                strict=True,
            )
        )
        return {
            "backend": self.backend_name,
            "train_count": len(tasks),
            "positive_slow_win_rate": float(y_win.mean()),
            "mean_net_gain": float(y_gain.mean()),
            "top_features": sorted(importances.items(), key=lambda p: -p[1])[:8],
        }

    def predict_net_gain(self, X: np.ndarray) -> np.ndarray:
        gain = np.asarray(self.gain_model.predict(X), dtype=np.float64)
        if self.win_model is None:
            return gain
        win = self.win_model.predict_proba(X)[:, 1]
        loss = self.loss_model.predict_proba(X)[:, 1]
        return 0.5 * gain + 0.5 * (win - loss - self.cost_penalty * self.cost_model.predict(X))

    def calibrate_threshold(
        self,
        hold_tasks: list[ShoppingTask],
        services: CatalogServices,
        fast_scores: dict[str, float],
        slow_scores: dict[str, float],
        slow_costs: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        if not hold_tasks:
            raise ValueError("threshold calibration requires held-out tasks")
        pred, _ = self.score_tasks(hold_tasks, services)
        costs = slow_costs or {}
        utility = np.array([
            slow_scores[k] - fast_scores[k] - self.cost_penalty * costs.get(k, 0.25)
            for k in (task.request_id for task in hold_tasks)
        ])
        # Include both extreme policies and prefer zero on ties.
        candidates = [0.0, *np.unique(pred)[::-1], np.nextafter(pred.min(), -np.inf)]

        def realized(tau):
            return float(utility[pred > tau].sum())

        self.positive_threshold_ = float(max(candidates, key=realized))
        return {
            "positive_threshold": self.positive_threshold_,
            "holdout_count": len(hold_tasks),
            "realized_net_utility": realized(self.positive_threshold_),
        }

    def score_tasks(
        self, tasks: list[ShoppingTask], services: CatalogServices
    ) -> tuple[np.ndarray, float]:
        if self.gain_model is None:
            raise RuntimeError("CostAwareRouter has not been fitted")
        t0 = time.perf_counter()
        X = np.vstack([extract_router_features(t, services) for t in tasks])
        combined = self.predict_net_gain(X)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return combined, elapsed_ms / max(1, len(tasks))


def _p99(values: list[float]) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return float(values[0])
    return float(quantiles(values, n=100, method="inclusive")[98])


def _p50(values: list[float]) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return float(values[0])
    return float(quantiles(values, n=100, method="inclusive")[49])


def evaluate_routing_pareto(
    tasks: list[ShoppingTask],
    services: CatalogServices,
    router: CostAwareRouter,
    fast_eval: dict[str, Any],
    slow_eval: dict[str, Any],
    *,
    target_slow_rate: float = 0.25,
    fast_item_latencies_ms: dict[str, float] | None = None,
    slow_item_latencies_ms: dict[str, float] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare all 6 mandatory routing policies at matched Slow-path call budgets."""
    keys = [t.request_id for t in tasks]
    f_scores = fast_eval["per_task_scores"]
    s_scores = slow_eval["per_task_scores"]
    costs = slow_eval.get("per_task_costs") or slow_eval.get("slow_costs") or {}
    slow_metrics = slow_eval.get("overall", {})
    default_cost = 0.25
    cost_source = "default_0.25"
    if "cost_per_success" in slow_metrics and "verified_success_rate" in slow_metrics:
        default_cost = slow_metrics["cost_per_success"] * max(
            slow_metrics["verified_success_rate"], 1 / max(1, len(keys))
        )
        cost_source = "split_mean"
    clusters = [base_task_id(t) for t in tasks]

    default_fast_ms = float(
        fast_eval.get("overall", {}).get("latency_ms", {}).get("p50", 6.0)
    )
    default_slow_ms = float(
        slow_eval.get("overall", {}).get("avg_tool_calls", 3.0) * 420.0
    )
    f_lat = {k: float((fast_item_latencies_ms or {}).get(k, default_fast_ms)) for k in keys}
    s_lat = {k: float((slow_item_latencies_ms or {}).get(k, default_slow_ms)) for k in keys}

    learned_scores, router_overhead_ms = router.score_tasks(tasks, services)
    rule_scores = np.asarray([heuristic_rule_score(t, services) for t in tasks], dtype=np.float64)
    rng = np.random.default_rng(seed)
    rand_scores = rng.random(len(tasks))

    def select_top_fraction(score_vec: np.ndarray, rate: float) -> set[str]:
        k_slow = int(round(len(tasks) * max(0.0, min(1.0, rate))))
        if k_slow <= 0:
            return set()
        if k_slow >= len(tasks):
            return set(keys)
        order = np.argsort(-score_vec, kind="mergesort")
        return {keys[i] for i in order[:k_slow]}

    def summarize_policy(name: str, slow_set: set[str], overhead_ms: float = 0.0) -> tuple[dict[str, Any], list[float]]:
        delivered: list[float] = []
        first_screen_ms: list[float] = []
        blocking_e2e_ms: list[float] = []
        for k in keys:
            use_slow = k in slow_set
            delivered.append(float(s_scores[k] if use_slow else f_scores[k]))
            # The asynchronous first screen always uses Fast, including routed requests.
            first_screen_ms.append(f_lat[k] + overhead_ms)
            blocking_e2e_ms.append((s_lat[k] if use_slow else f_lat[k]) + overhead_ms)
        sr = sum(delivered) / max(1, len(delivered))
        slow_rate = len(slow_set) / max(1, len(keys))
        return (
            {
                "policy": name,
                "latency_source": "measured_per_task" if fast_item_latencies_ms and slow_item_latencies_ms else "offline_analytic_estimate",
                "modeled_first_screen_p99_ms": round(_p99(first_screen_ms), 2),
                "modeled_blocking_e2e_p99_ms": round(_p99(blocking_e2e_ms), 2),
                "rescued_failures": sum(s_scores[k] > f_scores[k] for k in slow_set),
                "harmed_successes": sum(s_scores[k] < f_scores[k] for k in slow_set),
                "cost_source": "per_task" if costs else cost_source,
                "realized_net_utility": math.fsum(
                    s_scores[k] - f_scores[k] - router.cost_penalty * costs.get(k, default_cost)
                    for k in slow_set
                ),
                "verified_success_rate": sr,
                "slow_route_rate": slow_rate,
                "router_overhead_ms": round(overhead_ms, 3),
                "first_screen_p50_ms": round(_p50(first_screen_ms), 2),
                "first_screen_p99_ms": round(_p99(first_screen_ms), 2),
                "blocking_e2e_p50_ms": round(_p50(blocking_e2e_ms), 2),
                "blocking_e2e_p99_ms": round(_p99(blocking_e2e_ms), 2),
                "mean_e2e_ms": round(sum(blocking_e2e_ms) / max(1, len(blocking_e2e_ms)), 2),
            },
            delivered,
        )

    oracle_set = {k for k in keys if s_scores[k] > f_scores[k] + 1e-9}
    positive_gain_set = {keys[i] for i, sc in enumerate(learned_scores) if float(sc) > router.positive_threshold_}
    learned_set = select_top_fraction(learned_scores, target_slow_rate)
    rule_set = select_top_fraction(rule_scores, target_slow_rate)
    rand_set = select_top_fraction(rand_scores, target_slow_rate)

    policies_raw = [
        ("Always_Fast", set(), 0.0),
        ("Learned_Positive_NetGain", positive_gain_set, router_overhead_ms),
        ("Random_Router", rand_set, 0.01),
        ("Rule_Router", rule_set, 0.15),
        ("Learned_Cost_Aware_Router", learned_set, router_overhead_ms),
        ("Always_Slow", set(keys), 0.0),
        ("Oracle_Upper_Bound", oracle_set, 0.0),
    ]
    table = []
    vecs: dict[str, list[float]] = {}
    for name, s_set, ov in policies_raw:
        row, vec = summarize_policy(name, s_set, ov)
        table.append(row)
        vecs[name] = vec

    # Sweep Pareto curve across Slow budgets 0%..100%.
    pareto_curve = []
    for rate in (0.0, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.70, 1.0):
        row, _ = summarize_policy(
            f"Learned@{int(rate*100)}%",
            select_top_fraction(learned_scores, rate),
            router_overhead_ms,
        )
        pareto_curve.append(row)

    comparisons = {}
    for rhs in ("Random_Router", "Rule_Router", "Always_Fast", "Always_Slow"):
        comparisons[f"Learned_vs_{rhs}"] = {
            "bootstrap_10k": paired_bootstrap_ci(
                vecs["Learned_Cost_Aware_Router"],
                vecs[rhs],
                clusters,
                n_resamples=10000,
                seed=seed,
            ),
            "cluster_sign_10k": paired_cluster_sign_test(
                vecs["Learned_Cost_Aware_Router"],
                vecs[rhs],
                clusters,
                n_permutations=10000,
                seed=seed,
            ),
        }

    return {
        "target_slow_rate": target_slow_rate,
        "policies": table,
        "pareto_curve": pareto_curve,
        "comparisons": comparisons,
    }


def _candidate_distill_features(
    item: CatalogItem,
    task: ShoppingTask,
    clauses: list[str],
    base_utility: float,
    min_cat_price: int,
) -> list[float]:
    doc_terms = set(document(item))
    q_terms = set(tokenize(task.query))
    q_overlap = len(q_terms & doc_terms) / max(1, len(q_terms))
    clause_overlaps = [
        len(set(tokenize(cl)) & doc_terms) / max(1, len(tokenize(cl))) for cl in clauses
    ] or [q_overlap]
    max_clause_ov = max(clause_overlaps)
    min_clause_ov = min(clause_overlaps)

    h = task.hard_constraints
    budget = float(h.max_budget_cents or 100_000)
    max_min_spend = max((c.min_spend_cents for c in h.coupons), default=0)
    prefs = public_soft_preferences(task.soft_preferences)
    attrs = {**item.attributes, "brand": item.brand}
    pref_match = sum(attrs.get(k) == v for k, v in prefs.items()) / max(1, len(prefs)) if prefs else 0.0
    brand_in_q = float(bool(item.brand) and item.brand.casefold() in task.query.casefold())
    is_elig = float(eligible(item, h))
    in_req_cat = float(
        not h.required_categories or item.category in h.required_categories
    )

    return [
        float(base_utility),
        float(q_overlap),
        float(max_clause_ov),
        float(min_clause_ov),
        float(pref_match),
        brand_in_q,
        is_elig,
        in_req_cat,
        float(item.price_cents) / max(1.0, budget),
        float(item.price_cents) / max(1.0, float(min_cat_price)),
        float(item.price_cents) / max(1.0, float(max_min_spend)) if max_min_spend > 0 else 0.0,
        float(len(h.coupons) > 0),
        float(item.popularity),
        float(item.attributes.get("average_rating", 4.5)) / 5.0,
    ]


class FastSlowDistilledPipeline:
    """Fast-Path student (F2): distills A0 Slow-Path winning bundle choices into CPU LightGBM LambdaRank."""

    def __init__(
        self,
        catalog: CatalogIndex,
        services: CatalogServices | None = None,
        *,
        seed: int = 42,
    ) -> None:
        self.catalog = catalog
        self.services = services or CatalogServices(catalog)
        self.base_pipeline = StructuredFastPathPipeline(catalog, self.services)
        self.seed = seed
        self.ranker: Any = None
        self.backend_name: str = "lightgbm_lambdarank" if lgb is not None else "ridge_fallback"

    def _recall_candidates(self, task: ShoppingTask) -> tuple[list[CatalogItem], dict[str, float]]:
        h = task.hard_constraints
        clauses = split_query_clauses(task.query)
        cats = list(dict.fromkeys(h.required_categories)) or [None]
        budget = h.max_budget_cents
        max_disc = max((c.discount_cents for c in h.coupons), default=0)
        ceiling = None if budget is None else budget + max_disc

        pool: dict[str, dict[str, float]] = {}
        # Combine full-query recall AND clause-aware lexical/structured recall on CPU (<3ms)!
        queries = list(dict.fromkeys([task.query, *clauses]))
        for q_text in queries:
            for cat in cats:
                hits = self.services.structured_filter(
                    q_text,
                    cat,
                    ceiling,
                    {},
                    top_k=14,
                    hard_constraints=h,
                )
                for sku, sc in hits.items():
                    entry = pool.setdefault(sku, {})
                    entry["filter_catalog"] = max(entry.get("filter_catalog", 0.0), float(sc))
            lex_hits = self.catalog.search(q_text, top_k=14)
            for sku, sc in lex_hits.items():
                if not h.required_categories or self.catalog.items[sku].category in h.required_categories:
                    entry = pool.setdefault(sku, {})
                    entry["lexical_search"] = max(entry.get("lexical_search", 0.0), float(sc) / 20.0)

        # Ensure coupon-threshold price witnesses if coupons exist.
        if h.coupons and budget is not None:
            min_spend = min(c.min_spend_cents for c in h.coupons)
            per_item_floor = max(0, min_spend // max(1, h.target_slate_size) - 500)
            for cat in cats:
                hits = self.services.structured_filter(
                    task.query,
                    cat,
                    ceiling,
                    {},
                    top_k=8,
                    hard_constraints=h,
                    min_price_cents=per_item_floor,
                )
                for sku, sc in hits.items():
                    entry = pool.setdefault(sku, {})
                    entry["filter_catalog"] = max(entry.get("filter_catalog", 0.0), float(sc))

        items = [self.catalog.items[sku] for sku in pool if sku in self.catalog.items]
        base_utils = {
            item.sku_id: self.services.trusted_item_utility(item, task, pool[item.sku_id])
            for item in items
        }
        return items, base_utils

    def fit_from_teacher(
        self,
        train_tasks: list[ShoppingTask],
        teacher_selected_skus: dict[str, list[str]],
    ) -> dict[str, Any]:
        X_rows: list[list[float]] = []
        y_rows: list[int] = []
        groups: list[int] = []
        recalled = total = 0

        for task in train_tasks:
            gold_skus = set(teacher_selected_skus.get(task.request_id, ()))
            if not gold_skus:
                continue
            cands, base_utils = self._recall_candidates(task)
            cand_map = {i.sku_id: i for i in cands}
            total += len(gold_skus)
            gold_skus.intersection_update(cand_map)
            recalled += len(gold_skus)
            if not gold_skus:
                continue
            if len(cand_map) < 3:
                continue
            # Guarantee teacher positive SKUs come first so [:40] never truncates teacher positives!
            ordered_pairs = [
                *((sku, cand_map[sku]) for sku in sorted(gold_skus) if sku in cand_map),
                *((sku, item) for sku, item in cand_map.items() if sku not in gold_skus),
            ]
            clauses = split_query_clauses(task.query)
            group_x = []
            group_y = []
            for sku, item in ordered_pairs[:40]:
                min_p = self.catalog.min_price_by_category.get(item.category, item.price_cents)
                feats = _candidate_distill_features(
                    item, task, clauses, base_utils.get(sku, 0.0), min_p
                )
                if sku in gold_skus:
                    label = 2
                elif eligible(item, task.hard_constraints):
                    label = 1
                else:
                    label = 0
                group_x.append(feats)
                group_y.append(label)
            if len(set(group_y)) < 2:
                continue
            X_rows.extend(group_x)
            y_rows.extend(group_y)
            groups.append(len(group_x))

        if not groups:
            raise ValueError("no valid teacher ranking groups for F2 distillation")

        X_arr = np.asarray(X_rows, dtype=np.float32)
        y_arr = np.asarray(y_rows, dtype=np.int32)
        if lgb is not None:
            self.ranker = lgb.LGBMRanker(
                objective="lambdarank", n_jobs=1,
                n_estimators=100,
                learning_rate=0.06,
                num_leaves=15,
                min_child_samples=max(5, min(20, len(X_rows) // 30)),
                random_state=self.seed,
                verbose=-1,
            )
            self.ranker.fit(X_arr, y_arr, group=groups)
        else:
            self.ranker = _RidgeFallback().fit(X_arr, y_arr)
        return {
            "backend": self.backend_name,
            "recall_teacher_coverage": recalled / total,
            "distill_query_groups": len(groups),
            "distill_candidate_rows": len(X_rows),
        }

    def _rank(self, task, items, base_utils):
        if not items:
            return [], {}
        if self.ranker is None:
            return items, base_utils
        clauses = split_query_clauses(task.query)
        X = np.asarray(
            [
                _candidate_distill_features(
                    item,
                    task,
                    clauses,
                    base_utils[item.sku_id],
                    self.catalog.min_price_by_category.get(item.category, item.price_cents),
                )
                for item in items
            ],
            dtype=np.float32,
        )
        preds = self.ranker.predict(X)
        # Shift predictions positive and blend with trusted lexical/attribute utility for CP-SAT stability.
        p_min, p_max = float(preds.min()), float(preds.max())
        span = max(1e-6, p_max - p_min)
        scores = {
            item.sku_id: 0.55 * ((float(p) - p_min) / span) + 0.45 * base_utils[item.sku_id]
            for item, p in zip(items, preds, strict=True)
        }
        return items, scores

    def score_candidates(self, task: ShoppingTask) -> tuple[list[CatalogItem], dict[str, float]]:
        return self._rank(task, *self._recall_candidates(task))

    def _serve(self, task: ShoppingTask):
        items, base_utils = self._recall_candidates(task)
        _, scores = self._rank(task, items, base_utils)
        ranked = sorted(items, key=lambda i: (-scores[i.sku_id], i.sku_id))
        witnesses = set()
        for cat in set(task.hard_constraints.required_categories):
            candidates = [i for i in ranked if i.category == cat and eligible(i, task.hard_constraints)]
            witnesses.update(i.sku_id for i in sorted(candidates, key=lambda i: i.price_cents)[:2])
        keep = set(witnesses)
        for item in ranked:
            if len(keep) >= 36:
                break
            keep.add(item.sku_id)
        ordered = [i for i in ranked if i.sku_id in keep]
        sol = solve_exact_bundle(
            ordered, task.hard_constraints, item_scores=scores, time_limit_s=0.04
        )
        pool = {f"C{idx + 1:02d}": item.model_dump() for idx, item in enumerate(ordered)}
        sku_to_lid = {v["sku_id"]: k for k, v in pool.items()}

        abstained = not sol.feasible
        sel_lids = [sku_to_lid[s] for s in sol.selected_sku_ids if s in sku_to_lid] if sol.feasible else []
        state = AgentState(
            **task.model_dump(include=set(AgentState.model_fields)),
            candidate_pool=pool,
            sku_to_local_id=sku_to_lid,
            selected_local_ids=sel_lids,
            applied_coupon_id=sol.applied_coupon_id if sol.feasible else None,
            abstained=abstained,
            terminated=True,
            termination_reason="abstain" if abstained else "submit",
            catalog_version=self.catalog.catalog_version,
            index_version=self.catalog.index_version,
        )
        harness = DeterministicHarness(task.hard_constraints, env_version="v2")
        if not abstained:
            chk = harness.verify_slate(state, sel_lids, state.applied_coupon_id)
            if not chk.valid:
                state.selected_local_ids = []
                state.applied_coupon_id = None
                state.abstained = True
                state.termination_reason = "abstain"

        return state, ordered, base_utils

    def serve_one(self, task: ShoppingTask) -> dict[str, Any]:
        state, _, _ = self._serve(task)
        return {
            "selected_sku_ids": [state.candidate_pool[k]["sku_id"] for k in state.selected_local_ids],
            "abstained": state.abstained,
            "applied_coupon_id": state.applied_coupon_id,
        }

    def evaluate(
        self,
        tasks: list[ShoppingTask],
        *,
        teacher_selected_skus: dict[str, list[str]] | None = None,
        retention_k: int = 10,
    ) -> dict[str, Any]:
        traces: list[TrajectoryTrace] = []
        latencies_ms: list[float] = []
        per_task_lat: dict[str, float] = {}
        infeasible_map: dict[str, bool] = {}
        retentions: list[float] = []
        f1_retentions: list[float] = []
        same_pool_retentions = []

        for task in tasks:
            t0 = time.perf_counter()
            state, ordered, base_utils = self._serve(task)
            abstained = state.abstained
            pool = state.candidate_pool
            elapsed = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed)
            per_task_lat[task.request_id] = elapsed

            is_inf = (
                False
                if not abstained
                else self.services.is_globally_infeasible(task.hard_constraints)
            )
            infeasible_map[task.request_id] = is_inf
            if abstained:
                raw_rew = 0.2 if is_inf else -0.3
            else:
                chosen = [CatalogItem.model_validate(pool[k]) for k in state.selected_local_ids]
                q_val, _ = compute_quality_components(chosen, task)
                raw_rew = 1.0 + q_val - 0.15 * proxy_cost(state, task)

            traces.append(
                TrajectoryTrace(
                    task=task,
                    seed=42,
                    initial_state=state,
                    actions=[],
                    steps=[],
                    final_state=state,
                    raw_reward=raw_rew,
                )
            )

            if teacher_selected_skus and task.request_id in teacher_selected_skus:
                gold = set(teacher_selected_skus[task.request_id])
                if gold:
                    top_f2 = {i.sku_id for i in ordered[:retention_k]}
                    retentions.append(len(gold & top_f2) / len(gold))
                    base_sorted = sorted(base_utils, key=lambda k: (-base_utils[k], k))
                    same_pool_retentions.append(len(gold.intersection(base_sorted[:retention_k])) / len(gold))
                    f1_state, _, _ = self.base_pipeline.run(task)
                    f1_order = list(f1_state.sku_to_local_id)
                    f1_retentions.append(len(gold.intersection(f1_order[:retention_k])) / len(gold))

        by_id = {t.request_id: t for t in tasks}
        overall = evaluate_trajectories(
            traces, by_id, infeasible_map=infeasible_map, catalog_map=self.catalog.items
        )
        overall["latency_ms"] = {
            "p50": round(_p50(latencies_ms), 2),
            "p95": round(
                float(quantiles(latencies_ms, n=100, method="inclusive")[94])
                if len(latencies_ms) > 1
                else (latencies_ms[0] if latencies_ms else 0.0),
                2,
            ),
            "p99": round(_p99(latencies_ms), 2),
            "mean": round(sum(latencies_ms) / max(1, len(latencies_ms)), 2),
        }
        if retentions:
            overall["topk_teacher_retention"] = round(sum(retentions) / len(retentions), 4)
            overall["f2_same_pool_base_topk_retention"] = round(float(np.mean(same_pool_retentions)), 4)
            overall["f1_base_topk_retention"] = round(sum(f1_retentions) / len(f1_retentions), 4)

        per_scores = {
            t.task.request_id: evaluate_trajectories(
                [t],
                {t.task.request_id: t.task},
                infeasible_map={t.task.request_id: infeasible_map[t.task.request_id]},
                catalog_map=self.catalog.items,
            )["verified_success_rate"]
            for t in traces
        }
        return {
            "mode": "f2_distilled",
            "overall": overall,
            "per_task_scores": per_scores,
            "per_task_latency_ms": per_task_lat,
            "base_task_ids": {t.request_id: base_task_id(t) for t in tasks},
        }


def cross_fit_f2_scores(
    train_tasks: list[ShoppingTask],
    teacher_selected_skus: dict[str, list[str]],
    catalog: CatalogIndex,
    services: CatalogServices,
    n_folds: int = 3,
    seed: int = 42,
) -> dict[str, float]:
    """Predict each base-task group using only teachers from other folds."""
    groups = sorted({base_task_id(t) for t in train_tasks})
    if min(n_folds, len(groups)) < 2:
        raise ValueError("cross-fitting requires at least two folds and base tasks")
    np.random.default_rng(seed).shuffle(groups)
    folds = {group: i % n_folds for i, group in enumerate(groups)}
    scores = {}
    for fold in sorted(set(folds.values())):
        fit, held = [], []
        for task in train_tasks:
            (held if folds[base_task_id(task)] == fold else fit).append(task)
        student = FastSlowDistilledPipeline(catalog, services, seed=seed)
        labels = {t.request_id: teacher_selected_skus.get(t.request_id, []) for t in fit}
        student.fit_from_teacher(fit, labels)
        scores.update(student.evaluate(held)["per_task_scores"])
    return scores

from itertools import combinations
from statistics import fmean
from typing import Literal

from ..retrieval.catalog import document, tokenize
from ..schemas import AgentState, CatalogItem, ShoppingTask
from ..schemas.state import public_soft_preferences
from .bundle_solver import globally_infeasible

WEIGHTS = {"rel": 0.45, "personal": 0.25, "soft": 0.20, "dn": 0.10}


def diversity(items):
    pairs = [a.category != b.category or a.brand != b.brand for a, b in combinations(items, 2)]
    return fmean(pairs) if pairs else 0.0


def quality(rel=None, personal=None, soft=None, dn=None, tau_rel=0.25, weights=WEIGHTS):
    values = {"rel": rel, "personal": personal, "soft": soft, "dn": dn}
    if dn is not None and (rel is None or rel < tau_rel):
        values["dn"] = 0.0
    observed = {k: min(1.0, max(0.0, v)) for k, v in values.items() if v is not None}
    return sum(weights[k] * v for k, v in observed.items()) / max(
        1e-8, sum(weights[k] for k in observed)
    )


def proxy_cost(state: AgentState, task: ShoppingTask):
    return (
        0.4 * state.tool_calls_used / max(task.max_tool_calls, 1e-8)
        + 0.3 * state.tokens_used / max(task.max_total_tokens, 1e-8)
        + 0.3 * state.proxy_latency_ms / max(task.deadline_ms, 1e-8)
    )


def composite_reward(
    state: AgentState,
    task: ShoppingTask,
    catalog: list[CatalogItem] | dict[str, CatalogItem],
    components: dict[str, float | None] | None = None,
    *,
    is_infeasible: bool | None = None,
    reward_mode: Literal["v1_corrected", "v2_rl"] = "v1_corrected",
    q_min: float = 0.2,
) -> float:
    from ..harness.sensors import DeterministicHarness

    facts = catalog if isinstance(catalog, dict) else {i.sku_id: i for i in catalog}
    cost = proxy_cost(state, task)
    if state.hard_constraints != task.hard_constraints:
        return -0.5 - 0.1 * cost
    if (
        state.abstained
        and state.termination_reason == "abstain"
        and not state.selected_local_ids
        and state.applied_coupon_id is None
        and not state.violations
    ):
        if is_infeasible is None:
            is_infeasible = globally_infeasible(list(facts.values()), task.hard_constraints)
        return (0.2 if is_infeasible else -0.3) - 0.1 * cost
    if state.termination_reason != "submit" or state.abstained:
        return -1.0 - 0.1 * cost
    check = DeterministicHarness(task.hard_constraints).verify_slate(
        state, state.selected_local_ids, state.applied_coupon_id
    )
    codes = {v["code"] for v in check.violations + state.violations}
    if codes & {"INVALID_FORMAT", "HALLUCINATED_SKU", "INVALID_EVIDENCE"}:
        return -1.0 - 0.1 * cost
    if codes:
        return -0.5 - 0.1 * cost
    items = []
    for key in state.selected_local_ids:
        fact = state.candidate_pool[key]
        item = facts.get(fact["sku_id"])
        if item is None or item.model_dump() != fact:
            return -1.0 - 0.1 * cost
        items.append(item)
    q = quality(**components) if components is not None else compute_quality_components(items, task)[0]
    bonus = 0.25 if reward_mode == "v2_rl" and q >= q_min - 1e-12 else 0.0
    return 1.0 + q + bonus - 0.15 * cost


def compute_quality_components(
    items: list[CatalogItem], task: ShoppingTask
) -> tuple[float, dict[str, float | None]]:

    def overlap(text):
        tokens = set(tokenize(text))
        return fmean(len(tokens.intersection(document(i))) / max(1, len(tokens)) for i in items)

    prefs = public_soft_preferences(task.soft_preferences)
    components = {
        "rel": overlap(task.query),
        "personal": overlap(" ".join(task.user_history_summary)) if task.user_history_summary else None,
        "soft": fmean(
            i.attributes.get(k, getattr(i, k, None)) == v for i in items for k, v in prefs.items()
        )
        if prefs
        else None,
        "dn": diversity(items),
    }
    return quality(**components), components

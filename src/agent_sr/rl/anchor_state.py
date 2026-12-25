import hashlib
import json
from collections import defaultdict
from statistics import fmean, pstdev
from typing import Any

from ..schemas import AgentState
from .rank_grpo_math import discounted_returns


def compute_canonical_anchor_hash(state: AgentState) -> str:
    constraints = state.hard_constraints.model_dump(mode="json")
    constraints["required_categories"].sort()
    for key in ("excluded_attributes", "required_attributes"):
        for values in constraints[key].values():
            values.sort()
    constraints["coupons"].sort(key=lambda c: c["coupon_id"])
    for coupon in constraints["coupons"]:
        coupon["applicable_categories"].sort()
    payload = dict(
        candidates=sorted({v["sku_id"] for v in state.candidate_pool.values()}),
        constraints=constraints,
        role=state.active_role,
        budget=state.remaining_calls // 2,
        completed=sorted(set(state.completed_subtasks)),
    )
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def compute_decision_anchor_hash(state: AgentState) -> str:
    """Request-scoped decision-state anchor hash aligned with compact observations."""
    required = set(state.hard_constraints.required_categories)
    covered = sorted(required & {v["category"] for v in state.candidate_pool.values()})
    payload = dict(
        request_id=state.request_id,
        role=state.active_role,
        covered_required=covered,
        pool_bucket=min(len(state.candidate_pool) // 5, 6),
        has_selection=bool(state.selected_local_ids),
        violations=sorted({v["code"] for v in state.violations}),
        completed=sorted(set(state.completed_subtasks)),
        budget=state.remaining_calls // 2,
    )
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def standardized(values, *, sd_floor: float = 0.0):
    if len(values) < 2 or (std := pstdev(values)) < 1e-6:
        return None
    mean = fmean(values)
    denom = max(std, sd_floor) + 1e-8
    return [(v - mean) / denom for v in values]


def compute_gigpo_advantages(
    trajectory_returns: list[float],
    step_records: list[list[dict[str, Any]]],
    alpha: float = 0.5,
    gamma: float = 1.0,
    *,
    normalize_combined: bool = False,
    clip_range: float = 5.0,
    sd_floor: float = 0.0,
    require_cross_trajectory: bool = False,
) -> tuple[list[list[float]], dict[str, float]]:
    """Records contain anchor_hash and reward, or an explicit return_to_go."""
    if len(trajectory_returns) != len(step_records):
        raise ValueError("one return per trajectory required")
    base = standardized(trajectory_returns, sd_floor=sd_floor) or [0.0] * len(step_records)
    result = [
        [a if rec.get("trainable", True) or not require_cross_trajectory else 0.0 for rec in row]
        for a, row in zip(base, step_records, strict=False)
    ]
    groups = defaultdict(list)
    for i, row in enumerate(step_records):
        gains = discounted_returns([s.get("reward", 0.0) for s in row], gamma)
        for t, record in enumerate(row):
            if require_cross_trajectory and not record.get("trainable", True):
                continue
            key = (
                (record["anchor_hash"], record.get("turn_idx", t))
                if require_cross_trajectory
                else record["anchor_hash"]
            )
            groups[key].append((i, t, record.get("return_to_go", gains[t])))
    covered = 0
    for entries in groups.values():
        if require_cross_trajectory and len({i for i, _, _ in entries}) < 2:
            continue
        step = standardized([g for _, _, g in entries], sd_floor=sd_floor)
        if step is not None:
            covered += len(entries)
            for (i, t, _), a in zip(entries, step, strict=False):
                result[i][t] += alpha * a
    if normalize_combined:
        flat = [
            v
            for row, rec_row in zip(result, step_records, strict=False)
            for v, rec in zip(row, rec_row, strict=False)
            if not require_cross_trajectory or rec.get("trainable", True)
        ]
        if len(flat) >= 2 and (std := pstdev(flat)) >= 1e-6:
            mean = fmean(flat)
            # Keep at least 1.0 floor when sd_floor > 0 so tiny attenuated cost advantages are NOT re-inflated to unit variance!
            comb_denom = (max(std, 1.0) if sd_floor > 0 else std) + 1e-8
            result = [
                [
                    max(-clip_range, min(clip_range, (v - mean) / comb_denom))
                    if (not require_cross_trajectory or rec.get("trainable", True))
                    else 0.0
                    for v, rec in zip(row, rec_row, strict=False)
                ]
                for row, rec_row in zip(result, step_records, strict=False)
            ]
        else:
            result = [[max(-clip_range, min(clip_range, v)) for v in row] for row in result]
    active_steps = sum(
        1
        for row in step_records
        for rec in row
        if not require_cross_trajectory or rec.get("trainable", True)
    )
    total_steps = max(1, active_steps)
    nonzero = sum(abs(v) > 1e-7 for row in result for v in row)
    return result, {
        "anchor_coverage": covered / total_steps,
        "nonzero_step_fraction": nonzero / total_steps,
    }

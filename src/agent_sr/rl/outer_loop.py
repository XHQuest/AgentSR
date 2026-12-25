"""Outer-loop F01-F10 failure taxonomy mining and zero-leakage replay curriculum."""

from __future__ import annotations

import random
from collections import Counter
from statistics import pstdev
from typing import Any

from ..data.task_generator import base_task_id
from ..environment.reward import compute_quality_components
from ..harness.sensors import DeterministicHarness
from ..retrieval.services import CatalogServices
from ..schemas import CatalogItem, ShoppingTask, TrajectoryTrace

FAILURE_TAXONOMY_CODES = (
    "F01_FORMAT_OR_SCHEMA",
    "F02_WRONG_ROLE_ROUTING",
    "F03_HALLUCINATED_SKU",
    "F04_MISSING_REQUIRED_CATEGORY",
    "F05_BUDGET_OR_COUPON_VIOLATION",
    "F06_ATTRIBUTE_OR_DUPLICATE_VIOLATION",
    "F07_FALSE_ABSTENTION",
    "F08_MISSED_INFEASIBLE_ABSTENTION",
    "F09_BUDGET_OR_STALL_EXHAUSTION",
    "F10_LOW_QUALITY_VALID_SLATE",
)


def assert_zero_eval_overlap(
    train_tasks: list[ShoppingTask], held_out_tasks: list[ShoppingTask]
) -> None:
    """Hard zero-leakage guard: train and eval base_task_ids must be strictly disjoint."""
    train_bases = {base_task_id(t) for t in train_tasks}
    held_bases = {base_task_id(t) for t in held_out_tasks}
    overlap = train_bases & held_bases
    if overlap:
        sample = sorted(overlap)[:5]
        raise ValueError(f"train/eval base_task_id leakage detected ({len(overlap)}): {sample}")


def task_level(task: ShoppingTask) -> str:
    prefix = task.request_id.split(":", 1)[0]
    for lvl in ("L1", "L2", "L3", "L4", "L5"):
        if prefix.startswith(lvl):
            return lvl
    return "OTHER"


def classify_trajectory_failure(
    trace: TrajectoryTrace,
    task: ShoppingTask,
    services: CatalogServices,
    *,
    raw_errors: dict[str, int] | None = None,
    q_min: float = 0.2,
) -> str | None:
    """Deterministically assign None (if verified success) or an F01-F10 failure code."""
    s = trace.final_state
    errors = raw_errors or {}
    infeasible = services.is_globally_infeasible(task.hard_constraints)
    harness = DeterministicHarness(task.hard_constraints, env_version="v2")

    if infeasible:
        correct_abstain = (
            s.abstained
            and trace.raw_reward > 0
            and not s.violations
            and s.termination_reason == "abstain"
            and not s.selected_local_ids
            and s.applied_coupon_id is None
            and s.hard_constraints == task.hard_constraints
        )
        if correct_abstain:
            return None
        if errors.get("invalid_json", 0) > 0 or errors.get("bad_tool_args", 0) > 0:
            return "F01_FORMAT_OR_SCHEMA"
        if errors.get("wrong_role", 0) > 0:
            return "F02_WRONG_ROLE_ROUTING"
        return "F08_MISSED_INFEASIBLE_ABSTENTION"

    if s.abstained:
        return "F07_FALSE_ABSTENTION"

    check = harness.verify_slate(s, s.selected_local_ids, s.applied_coupon_id)
    submitted = s.termination_reason == "submit"
    all_violations = list(s.violations) + (list(check.violations) if submitted or s.selected_local_ids else [])
    codes = {v["code"] for v in all_violations}

    if submitted and check.valid and not s.violations:
        items = [CatalogItem.model_validate(s.candidate_pool[k]) for k in s.selected_local_ids]
        q, _ = compute_quality_components(items, task)
        if q >= q_min - 1e-12 and trace.raw_reward >= 0:
            return None
        return "F10_LOW_QUALITY_VALID_SLATE"

    if errors.get("invalid_json", 0) > 0 or errors.get("bad_tool_args", 0) > 0 or "INVALID_FORMAT" in codes:
        return "F01_FORMAT_OR_SCHEMA"
    if errors.get("wrong_role", 0) > 0 or "WRONG_ROLE" in codes:
        return "F02_WRONG_ROLE_ROUTING"
    if "HALLUCINATED_SKU" in codes:
        return "F03_HALLUCINATED_SKU"

    required_cats = set(task.hard_constraints.required_categories)
    pool_cats = {v["category"] for v in s.candidate_pool.values()}
    if required_cats - pool_cats or "MISSING_CATEGORY" in codes:
        return "F04_MISSING_REQUIRED_CATEGORY"
    if codes & {"OVER_BUDGET", "INVALID_COUPON", "INELIGIBLE_COUPON"}:
        return "F05_BUDGET_OR_COUPON_VIOLATION"
    if codes & {
        "INELIGIBLE_ITEM",
        "MISSING_REQUIRED_ATTR",
        "EXCLUDED_ATTR_PRESENT",
        "DUPLICATE_SKU",
        "DUPLICATE_VARIANT",
        "DUPLICATE_ITEM",
        "WRONG_SIZE",
        "WRONG_SLATE_SIZE",
    }:
        return "F06_ATTRIBUTE_OR_DUPLICATE_VIOLATION"
    if s.termination_reason in ("budget", "stall"):
        return "F09_BUDGET_OR_STALL_EXHAUSTION"
    return "F01_FORMAT_OR_SCHEMA"


class StratifiedTaskSampler:
    """Difficulty-tilted training task sampler (default: 45% L3, 40% L4, 15% L1/L2/L5)."""

    def __init__(
        self,
        tasks: list[ShoppingTask],
        *,
        level_weights: dict[str, float] | None = None,
        seed: int = 42,
    ) -> None:
        if not tasks:
            raise ValueError("StratifiedTaskSampler requires non-empty tasks")
        self.rng = random.Random(seed)
        self.all_tasks = list(tasks)
        self.buckets: dict[str, list[ShoppingTask]] = {}
        for task in tasks:
            lvl = task_level(task)
            group = "OTHER" if lvl in ("L1", "L2", "L5", "OTHER") else lvl
            self.buckets.setdefault(group, []).append(task)
        for group in self.buckets.values():
            self.rng.shuffle(group)
        raw_weights = level_weights or {"L3": 0.45, "L4": 0.40, "OTHER": 0.15}
        active = {k: v for k, v in raw_weights.items() if self.buckets.get(k) and v > 0}
        if not active:
            active = {k: 1.0 for k in self.buckets}
        total = sum(active.values())
        self.weights = {k: v / total for k, v in active.items()}
        self._cursors = {k: 0 for k in self.buckets}

    def _draw_from_bucket(self, key: str) -> ShoppingTask:
        bucket = self.buckets[key]
        idx = self._cursors[key]
        if idx >= len(bucket):
            self.rng.shuffle(bucket)
            idx = 0
        self._cursors[key] = idx + 1
        return bucket[idx]

    def sample_batch(self, n: int) -> list[ShoppingTask]:
        if n <= 0:
            raise ValueError("batch size must be positive")
        keys = list(self.weights.keys())
        probs = [self.weights[k] for k in keys]
        batch: list[ShoppingTask] = []
        seen_ids: set[str] = set()
        attempts = 0
        while len(batch) < n and attempts < n * 10:
            attempts += 1
            chosen_key = self.rng.choices(keys, weights=probs, k=1)[0]
            cand = self._draw_from_bucket(chosen_key)
            if cand.request_id not in seen_ids or len(self.all_tasks) < n:
                seen_ids.add(cand.request_id)
                batch.append(cand)
        while len(batch) < n:
            batch.append(self.rng.choice(self.all_tasks))
        return batch


class OuterLoopCurriculumSampler:
    """40% regular / 30% mined_failed / 20% high_variance / 10% regression_guard replay mix."""

    def __init__(
        self,
        regular_tasks: list[ShoppingTask],
        failed_tasks: list[ShoppingTask],
        high_var_tasks: list[ShoppingTask],
        regression_guard_tasks: list[ShoppingTask],
        *,
        mix_ratios: tuple[float, float, float, float] = (0.40, 0.30, 0.20, 0.10),
        seed: int = 42,
    ) -> None:
        if not regular_tasks:
            raise ValueError("regular_tasks must be non-empty")
        self.rng = random.Random(seed)
        self.regular_sampler = StratifiedTaskSampler(regular_tasks, seed=seed)
        self.pools: dict[str, list[ShoppingTask]] = {
            "failed": list(failed_tasks) or list(regular_tasks),
            "high_var": list(high_var_tasks) or list(failed_tasks) or list(regular_tasks),
            "guard": list(regression_guard_tasks) or list(regular_tasks),
        }
        for pool in self.pools.values():
            self.rng.shuffle(pool)
        self.mix_ratios = mix_ratios
        self._cursors = {k: 0 for k in self.pools}
        self._base_draw_counts: Counter[str] = Counter()
        self.max_repeats_per_base_task = 4

    def _draw_pool(self, name: str) -> ShoppingTask:
        pool = self.pools[name]
        for _ in range(min(len(pool), 12)):
            idx = self._cursors[name]
            if idx >= len(pool):
                self.rng.shuffle(pool)
                idx = 0
            self._cursors[name] = idx + 1
            cand = pool[idx]
            bid = base_task_id(cand)
            if self._base_draw_counts[bid] < self.max_repeats_per_base_task:
                return cand
        # If small pool (e.g. high_var) saturated its per-base-task cap, spill cleanly to failed/regular!
        fallback_name = "failed" if name == "high_var" and len(self.pools["failed"]) > len(pool) else None
        if fallback_name is not None:
            return self._draw_pool(fallback_name)
        return self.regular_sampler.sample_batch(1)[0]

    def _stochastic_round(self, val: float) -> int:
        lo = int(val)
        return lo + (1 if self.rng.random() < (val - lo) else 0)

    def sample_batch(self, n: int) -> list[ShoppingTask]:
        _, r_fail, r_var, r_guard = self.mix_ratios
        n_fail = self._stochastic_round(n * r_fail)
        n_var = self._stochastic_round(n * r_var)
        n_guard = self._stochastic_round(n * r_guard)
        while n_fail + n_var + n_guard > n:
            if n_fail >= n_var and n_fail > 0:
                n_fail -= 1
            elif n_var > 0:
                n_var -= 1
            else:
                n_guard -= 1
        batch: list[ShoppingTask] = []
        seen: set[str] = set()

        def add_unique(cand: ShoppingTask) -> bool:
            if cand.request_id in seen:
                return False
            seen.add(cand.request_id)
            self._base_draw_counts[base_task_id(cand)] += 1
            batch.append(cand)
            return True

        for _ in range(n_fail * 3):
            if len([x for x in batch]) >= n_fail:
                break
            add_unique(self._draw_pool("failed"))
        target_after_var = len(batch) + n_var
        for _ in range(n_var * 3):
            if len(batch) >= target_after_var:
                break
            add_unique(self._draw_pool("high_var"))
        target_after_guard = len(batch) + n_guard
        for _ in range(max(1, n_guard * 3)):
            if len(batch) >= target_after_guard:
                break
            add_unique(self._draw_pool("guard"))
        for cand in self.regular_sampler.sample_batch(max(1, n - len(batch) + 4)):
            if len(batch) >= n:
                break
            add_unique(cand)
        while len(batch) < n:
            batch.append(self.regular_sampler.sample_batch(1)[0])
        self.rng.shuffle(batch)
        return batch


def summarize_train_mining(
    tasks: list[ShoppingTask],
    traces: list[TrajectoryTrace],
    stochastic_returns: dict[str, list[float]],
    services: CatalogServices,
    *,
    raw_errors_by_id: dict[str, dict[str, int]] | None = None,
    variance_std_threshold: float = 0.12,
) -> dict[str, Any]:
    """Classify failures into F01-F10 and partition train tasks for Outer-Loop Round 2."""
    by_id = {t.request_id: t for t in tasks}
    taxonomy = Counter()
    failed_ids: list[str] = []
    passing_ids: list[str] = []
    failure_by_task: dict[str, str] = {}

    for trace in traces:
        req_id = trace.task.request_id
        task = by_id[req_id]
        errs = (raw_errors_by_id or {}).get(req_id)
        code = classify_trajectory_failure(trace, task, services, raw_errors=errs)
        if code is None:
            passing_ids.append(req_id)
        else:
            taxonomy[code] += 1
            failed_ids.append(req_id)
            failure_by_task[req_id] = code

    high_var_ids: list[str] = []
    stds: dict[str, float] = {}
    for req_id, rets in stochastic_returns.items():
        if len(rets) >= 2:
            sd = float(pstdev(rets))
            stds[req_id] = sd
            if sd >= variance_std_threshold:
                high_var_ids.append(req_id)

    total = max(1, len(traces))
    return {
        "evaluated_train_tasks": len(traces),
        "train_pass_count": len(passing_ids),
        "train_fail_count": len(failed_ids),
        "train_pass_rate": len(passing_ids) / total,
        "high_variance_count": len(high_var_ids),
        "taxonomy_counts": {code: taxonomy.get(code, 0) for code in FAILURE_TAXONOMY_CODES},
        "failed_task_ids": failed_ids,
        "high_variance_task_ids": high_var_ids,
        "passing_guard_task_ids": passing_ids,
        "failure_by_task": failure_by_task,
        "reward_std_by_task": stds,
    }

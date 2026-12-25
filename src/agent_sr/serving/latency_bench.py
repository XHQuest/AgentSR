"""5-Dimensional End-to-End Serving Latency & Concurrency Benchmark.

Measures:
  1. Fast Path E2E (P50 / P95 / P99) across concurrency C in {1, 4, 8, 16}
  2. Slow Path TTFT (Time-To-First-Token, P50 / P95 / P99) across C in {1, 4, 8, 16}
  3. Slow Path TPOT (Time-Per-Output-Token, P50 / P95 / P99) across C in {1, 4, 8, 16}
  4. Slow Path E2E across C in {1, 4, 8, 16} x Tool Budget B_tool in {1, 2, 4, 6}
  5. Routed Two-Tier First-Screen & Full-Delivery P99 across C in {1, 4, 8, 16}
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from statistics import fmean, quantiles
from typing import Any, Callable

from ..evaluation.metrics import evaluate_trajectories
from ..retrieval.services import CatalogServices
from ..schemas import ShoppingTask
from ..training.hf_eval import _Episode, extract_dense_queries
from ..training.sft_dataset import generation_prompt
from .router_and_distill import CostAwareRouter, FastSlowDistilledPipeline


def _dist_stats(values_ms: list[float]) -> dict[str, float]:
    if not values_ms:
        return {"p50": 0.0, "p95": 0.0, "p99": 0.0, "mean": 0.0, "count": 0}
    if len(values_ms) == 1:
        v = round(float(values_ms[0]), 2)
        return {"p50": v, "p95": v, "p99": v, "mean": v, "count": 1}
    qs = quantiles(values_ms, n=100, method="inclusive")
    return {
        "p50": round(float(qs[49]), 2),
        "p95": round(float(qs[94]), 2),
        "p99": round(float(qs[98]), 2),
        "mean": round(float(fmean(values_ms)), 2),
        "count": len(values_ms),
    }


def _fast_latencies(tasks, pipeline, concurrency):
    def run_one(task, submitted):
        pipeline.serve_one(task)
        return (time.perf_counter() - submitted) * 1000.0

    latencies = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        for start in range(0, len(tasks), concurrency):
            futures = [
                pool.submit(run_one, task, time.perf_counter())
                for task in tasks[start : start + concurrency]
            ]
            latencies.extend(f.result() for f in futures)
    return latencies


def benchmark_fast_path_concurrency(
    tasks: list[ShoppingTask],
    pipeline: FastSlowDistilledPipeline,
    concurrencies: tuple[int, ...] = (1, 4, 8, 16),
) -> dict[str, Any]:
    """Measure real multi-threaded Fast Path E2E latency across concurrency levels."""

    for task in tasks[:4]:
        pipeline.serve_one(task)

    results: dict[str, Any] = {}
    for c in concurrencies:
        t_wall0 = time.perf_counter()
        lats = _fast_latencies(tasks, pipeline, c)
        wall_s = max(1e-6, time.perf_counter() - t_wall0)
        stats = _dist_stats(lats)
        stats["qps"] = round(len(tasks) / wall_s, 2)
        stats["slo_150ms_pass"] = stats["p99"] <= 150.0
        results[f"c{c}"] = stats
    return results


def benchmark_ttft_and_tpot(
    tasks: list[ShoppingTask],
    generate_full_fn: Callable[[list[str]], list[tuple[str, int]]],
    generate_1tok_fn: Callable[[list[str]], list[tuple[str, int]]],
    concurrencies: tuple[int, ...] = (1, 4, 8, 16),
    mode: str = "multi_agent",
) -> dict[str, Any]:
    """Measure Slow-Path TTFT (1-token prefill+first decode) and TPOT across concurrency waves."""
    from ..training.sft_dataset import initial_messages

    prompts = [generation_prompt(initial_messages(t, mode, "v2_lite")) for t in tasks]
    if prompts:
        generate_1tok_fn(prompts[:1])
        generate_full_fn(prompts[:1])

    report: dict[str, Any] = {
        "measurement_method": "paired_1tok_prefill_and_full_decode_batches",
        "sample_count": len(tasks),
    }
    for c in concurrencies:
        ttfts: list[float] = []
        tpots: list[float] = []
        for start in range(0, len(prompts), c):
            batch_p = prompts[start : start + c]
            t0 = time.perf_counter()
            generate_1tok_fn(batch_p)
            ttft_ms = (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            outs = generate_full_fn(batch_p)
            full_ms = (time.perf_counter() - t1) * 1000.0

            decode_ms = max(0.0, full_ms - ttft_ms)
            mean_gen_tokens = fmean(n for _, n in outs)
            ttfts.append(ttft_ms)
            tpots.append(decode_ms / max(1, mean_gen_tokens - 1))
        report[f"c{c}"] = {
            "sample_count": len(ttfts),
            "ttft_ms": _dist_stats(ttfts),
            "tpot_ms": _dist_stats(tpots),
        }
    return report


def benchmark_slow_e2e_grid(
    tasks: list[ShoppingTask],
    services: CatalogServices,
    generate_fn: Callable[[list[str]], list[tuple[str, int]]],
    *,
    concurrencies: tuple[int, ...] = (1, 4, 8, 16),
    tool_budgets: tuple[int, ...] = (1, 2, 4, 6),
    mode: str = "multi_agent",
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, float]]:
    """Measure Slow Path E2E wall-clock latency & verified success across C x B_tool grid."""
    grid: dict[str, Any] = {}
    c1_b6_per_task_ms: dict[str, float] = {}

    for b_tool in tool_budgets:
        budget_tasks = [
            t.model_copy(
                update={
                    "max_tool_calls": b_tool,
                    "max_steps": max(4, b_tool * 3 + 2),
                }
            )
            for t in tasks
        ]
        by_id = {t.request_id: t for t in budget_tasks}

        for c in concurrencies:
            e2e_lats: list[float] = []
            traces = []
            infeasible_map: dict[str, bool] = {}
            t_total0 = time.perf_counter()

            for start in range(0, len(budget_tasks), c):
                wave = budget_tasks[start : start + c]
                w0 = time.perf_counter()
                eps = [
                    _Episode(
                        t,
                        services.catalog,
                        mode,
                        seed,
                        services,
                        "v2",
                        "v2_lite",
                        False,
                    )
                    for t in wave
                ]
                finish_ms: dict[str, float] = {}
                active = eps
                while active:
                    outs = generate_fn([generation_prompt(e.messages) for e in active])
                    services.prewarm_queries(extract_dense_queries(outs))
                    for ep, out in zip(active, outs, strict=True):
                        ep.advance(out)
                        if ep.env.state.terminated:
                            finish_ms[ep.env.task.request_id] = (time.perf_counter() - w0) * 1000.0
                    active = [e for e in active if not e.env.state.terminated]

                for ep in eps:
                    tr = ep.finish()
                    traces.append(tr)
                    req_id = tr.task.request_id
                    lat = finish_ms.get(req_id, (time.perf_counter() - w0) * 1000.0)
                    e2e_lats.append(lat)
                    if c == 1 and b_tool == max(tool_budgets):
                        c1_b6_per_task_ms[req_id] = lat
                    infeasible_map[req_id] = (
                        False
                        if tr.final_state.termination_reason == "submit" and tr.raw_reward > 0
                        else services.is_globally_infeasible(tr.task.hard_constraints)
                    )

            wall_s = max(1e-6, time.perf_counter() - t_total0)
            eval_m = evaluate_trajectories(
                traces, by_id, infeasible_map=infeasible_map, catalog_map=services.catalog.items
            )
            stats = _dist_stats(e2e_lats)
            stats.update(
                verified_success_rate=round(eval_m["verified_success_rate"], 4),
                avg_tool_calls=round(
                    sum(tr.final_state.tool_calls_used for tr in traces) / max(1, len(traces)), 2
                ),
                qps=round(len(budget_tasks) / wall_s, 2),
            )
            grid[f"c{c}_b{b_tool}"] = stats

    return grid, c1_b6_per_task_ms


def benchmark_routed_two_tier(
    tasks: list[ShoppingTask],
    services: CatalogServices,
    router: CostAwareRouter,
    fast_pipeline: FastSlowDistilledPipeline,
    generate_fn: Callable[[list[str]], list[tuple[str, int]]],
    fast_eval: dict[str, Any],
    slow_eval: dict[str, Any],
    *,
    target_slow_rate: float = 0.25,
    concurrencies: tuple[int, ...] = (1, 4, 8, 16),
    mode: str = "multi_agent",
    seed: int = 42,
) -> dict[str, Any]:
    """Measure 100% real wall-clock routed Two-Tier First-Screen P99 & Concurrent Full-Delivery P99."""
    scores, router_lats = [], []
    for task in tasks:
        start = time.perf_counter()
        prediction, _ = router.score_tasks([task], services)
        router_lats.append((time.perf_counter() - start) * 1000.0)
        scores.append(prediction[0])
    k_slow = int(round(len(tasks) * target_slow_rate))
    order = sorted(range(len(tasks)), key=lambda i: -float(scores[i]))
    slow_ids = {tasks[i].request_id for i in order[:k_slow]}
    slow_tasks = [t for t in tasks if t.request_id in slow_ids]

    delivered = [
        float(
            slow_eval["per_task_scores"][t.request_id]
            if t.request_id in slow_ids
            else fast_eval["per_task_scores"][t.request_id]
        )
        for t in tasks
    ]
    sr = sum(delivered) / max(1, len(delivered))

    out: dict[str, Any] = {}
    for c in concurrencies:
        fast_lats = _fast_latencies(tasks, fast_pipeline, c)
        first = _dist_stats([r + f for r, f in zip(router_lats, fast_lats, strict=True)])
        first_screen_p99 = first["p99"]
        first_screen_p50 = first["p50"]

        # Measure real wall-clock completion times for the routed Slow subset at concurrency C!
        measured_slow_ms: dict[str, float] = {}
        for start in range(0, len(slow_tasks), c):
            wave = slow_tasks[start : start + c]
            w0 = time.perf_counter()
            eps = [
                _Episode(t, services.catalog, mode, seed, services, "v2", "v2_lite", False)
                for t in wave
            ]
            active = eps
            while active:
                outs = generate_fn([generation_prompt(e.messages) for e in active])
                services.prewarm_queries(extract_dense_queries(outs))
                for ep, gen_out in zip(active, outs, strict=True):
                    ep.advance(gen_out)
                    if ep.env.state.terminated:
                        measured_slow_ms[ep.env.task.request_id] = (
                            time.perf_counter() - w0
                        ) * 1000.0
                active = [e for e in active if not e.env.state.terminated]

        blocking = [
            r + (measured_slow_ms[t.request_id] if t.request_id in slow_ids else f)
            for t, r, f in zip(tasks, router_lats, fast_lats, strict=True)
        ]
        b_stats = _dist_stats(blocking)
        out[f"c{c}"] = {
            "first_screen_p50_ms": first_screen_p50,
            "first_screen_p99_ms": first_screen_p99,
            "first_screen_slo_150ms_pass": first_screen_p99 <= 150.0,
            "blocking_e2e_p50_ms": b_stats["p50"],
            "blocking_e2e_p99_ms": b_stats["p99"],
            "verified_success_rate": round(sr, 4),
            "slow_route_rate": round(len(slow_ids) / max(1, len(tasks)), 4),
            "router_overhead_ms": round(fmean(router_lats), 3) if router_lats else 0.0,
        }
    return out

"""Phase 5 serving: Cost-Aware Router, Fast-Slow Distillation, 5-Dim Latency & ShoppingBench."""

from .latency_bench import (
    benchmark_fast_path_concurrency,
    benchmark_routed_two_tier,
    benchmark_slow_e2e_grid,
    benchmark_ttft_and_tpot,
)
from .router_and_distill import (
    ROUTER_FEATURE_NAMES,
    CostAwareRouter,
    FastSlowDistilledPipeline,
    evaluate_routing_pareto,
    extract_router_features,
    heuristic_rule_score,
)
from .shoppingbench_eval import (
    PublicShoppingBenchCase,
    build_zero_leakage_working_corpus,
    load_public_shoppingbench_cases,
    parse_public_query_constraints,
    run_zero_leakage_policy_predictions,
    score_shoppingbench_predictions_isolated,
)

__all__ = [
    "ROUTER_FEATURE_NAMES",
    "CostAwareRouter",
    "FastSlowDistilledPipeline",
    "PublicShoppingBenchCase",
    "benchmark_fast_path_concurrency",
    "benchmark_routed_two_tier",
    "benchmark_slow_e2e_grid",
    "benchmark_ttft_and_tpot",
    "build_zero_leakage_working_corpus",
    "evaluate_routing_pareto",
    "extract_router_features",
    "heuristic_rule_score",
    "load_public_shoppingbench_cases",
    "parse_public_query_constraints",
    "run_zero_leakage_policy_predictions",
    "score_shoppingbench_predictions_isolated",
]

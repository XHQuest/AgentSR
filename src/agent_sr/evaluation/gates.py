import math

from pydantic import BaseModel, ConfigDict


class RegressionGateConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    max_ndcg_drop_pct: float = 0.5
    max_entropy_drop_pct: float = 5.0
    require_fast_p99: bool = False
    max_fast_p99_ms: float = 150.0


def run_regression_gates(
    report: dict[str, float], baseline: dict[str, float], config: RegressionGateConfig | None = None
) -> tuple[bool, list[str]]:
    config = config or RegressionGateConfig()
    failures = []
    for key, expected in {
        "post_hallucinated_sku": 0,
        "post_hard_violation": 0,
        "replay_pass_rate": 1,
        "leakage_count": 0,
    }.items():
        if report.get(key) != expected:
            failures.append(f"{key} must equal {expected}")
    for metric, keys, limit in [
        ("ndcg", ("ndcg_at_10", "ndcg@10", "ndcg"), config.max_ndcg_drop_pct),
        ("entropy", ("category_entropy", "entropy"), config.max_entropy_drop_pct),
    ]:
        name = metric + "_drop_pct"
        drops = [report[name]] if name in report else []
        for key in keys:
            if key in baseline and key in report:
                ref, current = baseline[key], report[key]
                if not math.isfinite(ref) or not math.isfinite(current) or min(ref, current) < 0:
                    failures.append(f"invalid {key}")
                else:
                    drops.append(100 * (ref - current) / ref if ref else 0)
        if not drops or any(not math.isfinite(d) or d > limit + 1e-10 for d in drops):
            failures.append(f"{name} missing or exceeds {limit}")
    latency = report.get("fast_p99_ms")
    if config.require_fast_p99 and (
        not isinstance(latency, (int, float)) or not math.isfinite(latency)
    ):
        failures.append("fast_p99_ms required and must be within limit")
    elif "fast_p99_ms" in report and not (
        isinstance(latency, (int, float)) and 0 <= latency <= config.max_fast_p99_ms
    ):
        failures.append("fast_p99_ms outside limit")
    return not failures, failures

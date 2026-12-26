import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from bench_online_async import run_benchmark


def test_online_benchmark(tmp_path):
    summary = asyncio.run(run_benchmark(
        data_dir=ROOT / "artifacts/phase0_demo", transport="asgi",
        n_requests=24, concurrencies=(1, 4), output_dir=tmp_path,
    ))
    assert summary["reliability"] == {
        "clarify_and_resume_ok": True,
        "optimistic_conflict_409_ok": True,
        "idempotent_replay_ok": True,
        "zero_leak_health_ok": True,
    }
    for c in (1, 4):
        wave = summary["waves"][f"c{c}"]
        assert wave["error_rate"] == 0.0
        assert wave["first_screen_ms"]["p99"] <= wave["final_delivery_ms"]["p99"] + 5.0
        assert wave["qps"] > 0
        assert wave["active_slow_tasks_after"] == 0
    assert json.loads((tmp_path / "online_bench_summary.json").read_text()) == summary
    report = (tmp_path / "online_bench_report.md").read_text()
    assert "transport = asgi" in report and summary["policy_backend"] in report
    assert "| 1 |" in report and "| 4 |" in report

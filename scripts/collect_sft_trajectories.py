"""Collect matched verified training records using a mock or compatible chat model."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_sr.agents.inner_loop import InnerLoopRunner, RuleMockPolicy
from agent_sr.data.sft_sampler import OpenAIAPIPolicy, SFTSampler
from agent_sr.environment.shopping_env import ShoppingEnv
from agent_sr.retrieval import CatalogIndex
from agent_sr.schemas import CatalogItem, ShoppingTask


def collect(items, tasks, output, mode="both", model=None, seed=42, api=False,
            effort="none", concurrency=1, resume=False, target_kept=None, max_tasks=None,
            compact_trace=None):
    tasks = tasks[:max_tasks]
    if compact_trace is None:
        compact_trace = len(items) > 1000
    env = ShoppingEnv(CatalogIndex(items, catalog_version=items[0].snapshot_version))
    sampler = SFTSampler(env, InnerLoopRunner(env))
    modes = ["multi_agent", "single_agent"] if mode == "both" else [mode]
    files = []
    stats = {}
    for name in modes:
        policy = OpenAIAPIPolicy(model, name == "single_agent", effort=effort) if api else RuleMockPolicy()
        path = (output / ".unmatched" if mode == "both" else output) / f"sft_{name}.jsonl"
        stats[name] = sampler.collect(
            tasks, policy, path, name, seed, concurrency, resume, target_kept,
            compact_trace=compact_trace,
        )
        if api:
            stats[name]["usage"] = policy.usage
            if policy.deepseek:
                stats[name]["cost"] = dict(off_peak=policy.estimate_cost(), peak=policy.estimate_cost(True),
                                           usd_to_rmb=7.2)
        files.append(path)
    if len(files) == 2:
        def ids(path):
            with path.open() as stream:
                return {json.loads(line)["request_id"] for line in stream}
        common = ids(files[0]) & ids(files[1])
        for path in files:
            temporary = path.with_suffix(".matched")
            with path.open() as stream, temporary.open("w") as out:
                for line in stream:
                    if json.loads(line)["request_id"] in common:
                        out.write(line)
            temporary.replace(output / path.name)
        stats["matched"] = len(common)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=["both", "multi_agent", "single_agent"], default="both")
    parser.add_argument("--policy", choices=["mock", "api"], default="mock")
    parser.add_argument("--model")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--effort", choices=["none", "low", "high"], default="none")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--target-kept", type=int)
    parser.add_argument("--max-tasks", type=int)
    args = parser.parse_args()
    if any("eval_external" in p.resolve().parts for p in (args.tasks, args.catalog)):
        parser.error("external evaluation inputs cannot be sampled")
    with args.catalog.open(encoding="utf-8", newline="\n") as f:
        items = [CatalogItem.model_validate_json(line) for line in f if line.strip()]
    with args.tasks.open(encoding="utf-8", newline="\n") as f:
        tasks = [ShoppingTask.model_validate_json(line) for line in f if line.strip()]
    print(json.dumps(collect(items, tasks, args.output_dir, args.mode, args.model,
                             args.seed, args.policy == "api", args.effort, args.concurrency,
                             args.resume, args.target_kept, args.max_tasks)))


if __name__ == "__main__":
    main()

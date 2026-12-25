"""Build a synthetic CPU-only catalog, certified tasks and paired SFT records."""
import argparse
import json
from pathlib import Path

from collect_sft_trajectories import collect
from agent_sr.data.task_generator import TaskGenerator, base_task_id
from agent_sr.environment.shopping_env import ShoppingEnv
from agent_sr.evaluation.metrics import evaluate_trajectories
from agent_sr.harness.replay import replay_environment
from agent_sr.schemas import CatalogItem, TrajectoryTrace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/phase0_demo"))
    parser.add_argument("--n-tasks", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    root = args.output_dir
    if "eval_external" in root.resolve().parts:
        parser.error("reserved evaluation directory")
    root.mkdir(parents=True, exist_ok=True)
    items = []
    for category in ("keyboard", "mouse", "headset", "webcam", "monitor"):
        for brand in ("Echo", "Nova"):
            for index, price in enumerate((1000, 1030, 1080, 1400)):
                sku = f"{brand}-{category}-{index}"
                items.append(CatalogItem(
                    sku_id=sku, parent_asin=sku, title=f"{brand} {category} M{index}",
                    category=category, brand=brand, price_cents=price,
                    attributes={"model": f"M{index}", "color": ("red", "blue")[index % 2]},
                    evidence_id=sku, snapshot_version="v1",
                ))
    generator = TaskGenerator(items, args.seed)
    splits = generator.generate_dataset(args.n_tasks)
    for name, rows in {"catalog": items, **splits}.items():
        (root / f"{name}.jsonl").write_text("".join(r.model_dump_json() + "\n" for r in rows))
    (root / "hard_negatives.json").write_text(json.dumps(generator.hard_negatives, indent=2))
    # Keep labels and negative mining metadata outside the policy-visible task.
    with (root / "manifest.jsonl").open("w") as stream:
        for split, rows in splits.items():
            for task in rows:
                base = base_task_id(task)
                stream.write(json.dumps(dict(
                    request_id=task.request_id, base_task_id=base, level=base.split(":")[0],
                    split=split, target_sku_ids=generator.targets[base],
                )) + "\n")
    report = dict(splits={k: len(v) for k, v in splits.items()},
                  sampling=collect(items, splits["train"], root, seed=args.seed))
    env = ShoppingEnv(items)
    tasks = {t.request_id: t for t in splits["train"]}
    for mode in ("multi_agent", "single_agent"):
        with (root / f"sft_{mode}.jsonl").open() as stream:
            traces = [TrajectoryTrace.model_validate(json.loads(line)["trace"]) for line in stream]
        metrics = evaluate_trajectories(traces, tasks)
        metrics["replay_pass_rate"] = sum(replay_environment(t, env).matched for t in traces) / max(1, len(traces))
        report[mode] = metrics
    result = json.dumps(report, indent=2)
    (root / "report.json").write_text(result)
    print(result)


if __name__ == "__main__":
    main()

"""Train matched Qwen3 adapters and evaluate them on Track C."""
import argparse
import gc
import json
import logging
import sys
from functools import lru_cache
from itertools import islice
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent_sr.retrieval import CatalogIndex
from agent_sr.schemas import CatalogItem, ShoppingTask
from agent_sr.training import (SFTConfig, build_sft_example, compare_policies,
                               evaluate_hf_policy_batched, split_by_base_task, train_lora_sft)
from agent_sr.training.sft_dataset import restore_counts

STAGES = ("train_s1", "train_s2", "eval_s1", "eval_s2", "compare")
MODES = {"s1": "multi_agent", "s2": "single_agent"}


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default="Qwen/Qwen3-4B")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--sft-dir", type=Path, default=ROOT / "data/sft/teacher_6k")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts/phase2")
    parser.add_argument("--stages", default="all", help="all or comma-separated " + ",".join(STAGES))
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--eval-batch-size", type=int, default=24)
    parser.add_argument("--max-eval-tasks", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    args.stages = set(STAGES) if args.stages == "all" else set(args.stages.split(","))
    if args.stages - set(STAGES):
        parser.error("unknown stage")
    return args


@lru_cache(maxsize=1)
def load_catalog(folder):
    reviews = folder / "track_b_reviews"
    if (reviews / "summary.json").exists():
        version = json.loads((reviews / "summary.json").read_text())["version"]
        if (reviews / "bm25s" / version).is_dir():
            return CatalogIndex.load(reviews / "bm25s" / version)
    path = reviews / "catalog_real.jsonl" if reviews.exists() else folder / "catalog.jsonl"
    with path.open() as stream:
        return CatalogIndex([CatalogItem.model_validate_json(line) for line in stream if line.strip()])


def train(args, mode, adapter):
    from transformers import AutoTokenizer

    config = SFTConfig(**{key: vars(args)[key] for key in SFTConfig.model_fields if key in vars(args)})
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    with (args.sft_dir / f"sft_{mode}.jsonl").open() as stream:
        records = [json.loads(line) for line in stream if line.strip()]
    train_rows, val_rows = split_by_base_task(records, seed=args.seed)

    def encode(row):
        if row["mode"] != mode:
            raise ValueError("wrong demonstration mode")
        steps = row["trace"]["steps"]
        if sum("items" in s["observation"] and not s["state"]["candidate_pool"]
               for s in steps) >= 2:
            restore_counts(row, load_catalog(args.data_dir))
        return build_sft_example(row, tokenizer, config.max_length)

    train_data, val_data = list(map(encode, train_rows)), list(map(encode, val_rows))
    del records, train_rows, val_rows, tokenizer
    return train_lora_sft(train_data, val_data, args.model_path, adapter, config)


def evaluate(args, mode, adapter):
    path = args.data_dir / "track_c_tasks/test.jsonl"
    if not path.exists():
        path = args.data_dir / "test.jsonl"
    with path.open() as stream:
        tasks = [ShoppingTask.model_validate_json(line) for line in
                 islice((line for line in stream if line.strip()), args.max_eval_tasks)]
    return evaluate_hf_policy_batched(tasks, load_catalog(args.data_dir), mode,
                                      args.model_path, adapter, args.eval_batch_size, seed=args.seed)


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def report(folder):
    summary = {}
    lines = ["# Phase 2 · Track C", ""]
    for name in MODES:
        metrics = folder / name / "train_metrics.json"
        if metrics.exists():
            train_stats = json.loads(metrics.read_text())
            summary["train_" + name] = train_stats
            lines.extend([f"## {name.upper()} training", "",
                          f"Validation loss {train_stats['val_loss']:.5f}, "
                          f"token accuracy {train_stats['val_token_accuracy']:.2%}", ""])
        path = folder / f"eval_{name}.json"
        if path.exists():
            data = json.loads(path.read_text())
            summary["eval_" + name] = {k: data[k] for k in ("overall", "by_level")}
            groups = {"Overall": data["overall"], **data["by_level"]}
            lines.extend([f"## {name.upper()} · {MODES[name]}", "",
                          "| Metric | " + " | ".join(groups) + " |",
                          "|---|" + "---:|" * len(groups)])
            for key in data["overall"]:
                values = [g[key] for g in groups.values()]
                if key == "raw_action_errors":
                    for error in values[0]:
                        lines.append(f"| {error} | " + " | ".join(str(v[error]) for v in values) + " |")
                else:
                    lines.append(f"| {key} | " + " | ".join(f"{v:.5g}" for v in values) + " |")
            lines.append("")
    if (folder / "compare.json").exists():
        ci = json.loads((folder / "compare.json").read_text())
        summary["compare"] = ci
        lines.append(f"S1 − S2 verified success {ci['mean_diff']:+.2%} "
                     f"(paired 95% CI [{ci['ci_low']:+.2%}, {ci['ci_high']:+.2%}], "
                     f"p = {ci['p_value']:.4g})")
    save(folder / "phase2_summary.json", summary)
    (folder / "phase2_report.md").write_text("\n".join(lines) + "\n")


def main(argv=None):
    args = parse_args(argv)
    folder = args.output_dir
    folder.mkdir(parents=True, exist_ok=True)
    for stage in STAGES:
        if stage not in args.stages:
            continue
        path = folder / f"{stage}.json"
        if stage == "compare":
            inputs = [folder / f"eval_{name}.json" for name in MODES]
            if args.force or not path.exists() or any(p.stat().st_mtime_ns > path.stat().st_mtime_ns
                                                      for p in inputs):
                save(path, compare_policies(*(json.loads(p.read_text()) for p in inputs), seed=args.seed))
        else:
            operation, name = stage.split("_")
            adapter = folder / name
            ready = (adapter / "adapter_config.json").exists() and any(
                (adapter / f"adapter_model.{ext}").exists() for ext in ("bin", "safetensors"))
            if operation == "train":
                if args.force or not ready:
                    train(args, MODES[name], adapter)
            elif args.force or not path.exists():
                if not ready:
                    raise FileNotFoundError(f"missing adapter {adapter}")
                save(path, evaluate(args, MODES[name], adapter))
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        report(folder)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()

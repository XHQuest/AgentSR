"""Build and compare Phase 2.5 policies. Run shared stages once and policy stages per GPU."""

import argparse
import gc
import json
import os
import sys
from functools import cached_property
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_phase2_sft import load_catalog

from agent_sr.data.hard_challenge import (
    evaluate_clause_retrieval,
    generate_hard_challenge_slice,
    synthesize_v2_compat_sft_records,
)
from agent_sr.data.task_generator import base_task_id
from agent_sr.evaluation.gates import RegressionGateConfig, run_regression_gates
from agent_sr.evaluation.metrics import paired_cluster_sign_test
from agent_sr.ranking.fast_path import evaluate_fast_path_track_c
from agent_sr.retrieval.dense_index import MODEL, DenseCatalogIndex, QwenEncoder
from agent_sr.retrieval.services import CatalogServices
from agent_sr.schemas import ShoppingTask
from agent_sr.training import (
    BatchedHFPolicy,
    BatchedVLLMPolicy,
    SFTConfig,
    compare_policies,
    evaluate_hf_policy_batched,
    split_by_base_task,
    train_lora_sft,
)
from agent_sr.training.sft_dataset import build_compat_windows

STAGES = (
    "build_hard",
    "eval_fast",
    "eval_frozen",
    "build_compat_data",
    "train_compat",
    "eval_compat",
    "replay_audit",
    "report",
)
SPLITS = ("val", "test", "test_hard")
MODES = {"multi_agent": ("s1", "a2_s1_v2"), "single_agent": ("s2", "s2_v2")}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default="Qwen/Qwen3-4B")
    parser.add_argument("--embedding-model", default=MODEL)
    dense = parser.add_mutually_exclusive_group()
    dense.add_argument("--use-faiss", dest="use_faiss", action="store_true", default=None)
    dense.add_argument("--no-faiss", dest="use_faiss", action="store_false")
    for flag, path in [
        ("data", "data/processed"),
        ("phase1", "artifacts/phase1"),
        ("phase2", "artifacts/phase2"),
        ("output", "artifacts/phase25"),
    ]:
        parser.add_argument(f"--{flag}-dir", type=Path, default=ROOT / path)
    parser.add_argument("--stages", default="all", help="all or comma-separated " + ",".join(STAGES))
    parser.add_argument("--only-mode", choices=["both", *MODES], default="both")
    parser.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
    parser.add_argument("--compat-lr", type=float, default=3e-5)
    for name, default in [
        ("compat-steps", 45),
        ("batch-size", 2),
        ("grad-accum", 8),
        ("eval-batch-size", 64),
        ("max-eval-tasks", 1000),
        ("seed", 42),
    ]:
        parser.add_argument("--" + name, type=int, default=default)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    if args.use_faiss is None:
        args.use_faiss = (args.phase1_dir / "faiss/meta.json").is_file()
    args.stages = set(STAGES if args.stages == "all" else args.stages.split(","))
    if args.stages - set(STAGES):
        parser.error("unknown stage")
    for protected in (
        args.phase1_dir,
        args.phase2_dir,
        ROOT / "artifacts/phase1",
        ROOT / "artifacts/phase2",
    ):
        if args.output_dir.resolve().is_relative_to(protected.resolve()):
            parser.error("Phase 1 and 2 artifacts are read-only")
    return args


def write(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("w") as stream:
        for line in lines:
            stream.write(line + "\n")
    tmp.replace(path)


def save(path, data):
    write(path, [json.dumps(data, allow_nan=False, indent=2)])


def read(path):
    return json.loads(path.read_text())


class Runner:
    def __init__(self, args):
        self.args = args
        self.out = args.output_dir
        self.tasks_dir = args.data_dir / "track_c_tasks"
        self.modes = list(MODES) if args.only_mode == "both" else [args.only_mode]

    @cached_property
    def services(self):
        catalog = load_catalog(self.args.data_dir)
        if not self.args.use_faiss:
            return CatalogServices(catalog)
        index = DenseCatalogIndex.load(self.args.phase1_dir / "faiss")
        return CatalogServices(catalog, index, QwenEncoder(self.args.embedding_model))

    def tasks(self, split, limit=None):
        with (self.tasks_dir / f"{split}.jsonl").open() as stream:
            tasks = [ShoppingTask.model_validate_json(line) for line in stream if line.strip()]
        return tasks[:limit]

    def needed(self, path):
        return self.args.force or not path.exists()

    def build_hard(self):
        path = self.tasks_dir / "test_hard.jsonl"
        if self.needed(path):
            forbidden = {
                base_task_id(t) for split in ("train", "val", "test") for t in self.tasks(split)
            }
            hard = generate_hard_challenge_slice(self.services, forbidden, seed=self.args.seed)
            write(path, (t.model_dump_json() for t in hard))

    def eval_fast(self):
        for split in SPLITS:
            for name, mode in (("f0", "f0_neural"), ("f1", "f1_structured")):
                path = self.out / f"{name}_{split}.json"
                if self.needed(path):
                    result = evaluate_fast_path_track_c(
                        self.tasks(split, self.args.max_eval_tasks),
                        self.services.catalog,
                        services=self.services,
                        mode=mode,
                    )
                    if name == "f0" and self.services.dense_index is None:
                        result["mode"] = "f0_lexical_utility"
                    save(path, result)

        path = self.out / "clause_test_hard.json"
        if self.needed(path):
            save(
                path,
                evaluate_clause_retrieval(
                    self.tasks("test_hard", self.args.max_eval_tasks), self.services
                ),
            )

    def build_compat_data(self):
        if not any(self.needed(self.out / f"compat_{mode}.jsonl") for mode in self.modes):
            return
        train = self.tasks("train")
        held = {
            base_task_id(t)
            for split in SPLITS
            if (self.tasks_dir / f"{split}.jsonl").exists()
            for t in self.tasks(split)
        }
        if any(base_task_id(t) in held for t in train):
            raise ValueError("training and evaluation base IDs overlap")
        records = synthesize_v2_compat_sft_records(self.services, train, seed=self.args.seed)
        for mode in self.modes:
            write(
                self.out / f"compat_{mode}.jsonl",
                (json.dumps(r, allow_nan=False) for r in records[mode]),
            )

    def train_compat(self):
        from transformers import AutoTokenizer

        a = self.args
        for mode in self.modes:
            source, target = MODES[mode]
            adapter = self.out / target
            if not self.needed(adapter / "train_metrics.json"):
                continue
            tokenizer = AutoTokenizer.from_pretrained(a.model_path)
            config = SFTConfig(
                batch_size=a.batch_size,
                grad_accum=a.grad_accum,
                seed=a.seed,
                lr=a.compat_lr,
                max_length=3072,
            )
            with (self.out / f"compat_{mode}.jsonl").open() as stream:
                rows = []
                for line in stream:
                    row = json.loads(line)
                    if row["mode"] != mode:
                        raise ValueError("wrong compatibility mode")
                    for example in build_compat_windows(row, tokenizer, config.max_length):
                        rows.append({"base_task_id": row["base_task_id"], "example": example})
            train, val = split_by_base_task(rows, seed=a.seed)
            train_lora_sft(
                [r["example"] for r in train],
                [r["example"] for r in val],
                a.model_path,
                adapter,
                config,
                adapter_dir=a.phase2_dir / source,
                max_steps=a.compat_steps,
            )
            release_memory()

    def evaluate(self, frozen):
        a = self.args
        for mode in self.modes:
            source, target = MODES[mode]
            name = source + "_frozen" if frozen else target
            adapter = a.phase2_dir / source if frozen else self.out / target
            policy = None
            for split in SPLITS:
                path = self.out / f"{name}_{split}.json"
                if not self.needed(path):
                    continue
                if policy is None:
                    cls = BatchedVLLMPolicy if a.backend == "vllm" else BatchedHFPolicy
                    policy = cls(a.model_path, adapter)
                result = evaluate_hf_policy_batched(
                    self.tasks(split, a.max_eval_tasks),
                    self.services.catalog,
                    mode,
                    seed=a.seed,
                    generate_fn=policy,
                    batch_size=a.eval_batch_size,
                    backend=a.backend,
                    services=self.services,
                    env_version="v2",
                    obs_version="v1" if frozen else "v2",
                    retain_full_traces=50,
                )
                result.update(env_version="v2", obs_version="v1" if frozen else "v2")
                save(path, result)
            del policy
            release_memory()

    def eval_frozen(self):
        self.evaluate(True)

    def eval_compat(self):
        self.evaluate(False)

    def replay_audit(self):
        # Both replay engines run while full states are resident in evaluate().
        for mode in self.modes:
            source, target = MODES[mode]
            audit = {}
            for name in (source + "_frozen", target):
                for split in SPLITS:
                    key = f"{name}_{split}"
                    metrics = read(self.out / f"{key}.json")["overall"]
                    if (
                        metrics["replay_checked"] != min(50, metrics["count"])
                        or metrics["replay_pass_rate"] != 1.0
                    ):
                        raise RuntimeError(f"double replay failed for {key}")
                    audit[key] = {k: metrics[k] for k in ("replay_checked", "replay_pass_rate")}
            save(self.out / f"replay_audit_{mode}.json", audit)

    def report(self):
        summary = {}
        lines = [
            "# Phase 2.5 rebaseline",
            "",
            "Track A is frozen. Its Phase 1 NDCG is carried forward.",
            "",
        ]
        track_a = self.args.phase1_dir / "track_a.json"
        ndcg = read(track_a)["LightGBM"]["NDCG@10"] if track_a.exists() else None
        for split in SPLITS:
            results = {}
            lines.extend(
                [
                    f"## {split}",
                    "",
                    "| Policy | Verified success | Violations after verification |",
                    "|---|---:|---:|",
                ]
            )
            for name in ("s1_frozen", "s2_frozen", "a2_s1_v2", "s2_v2", "f0", "f1"):
                path = self.out / f"{name}_{split}.json"
                if not path.exists():
                    continue
                results[name] = read(path)
                m = results[name]["overall"]
                lines.append(
                    f"| {name} | {m['verified_success_rate']:.2%} | {m['post_verifier_violation_rate']:.2%} |"
                )
            lines.append("")
            if "f1" in results:
                latency = results["f1"]["overall"]["latency_ms"]
                lines.append(
                    f"F1 latency was {latency['p50']:.1f} ms at p50 and {latency['p99']:.1f} ms at p99."
                )
            clause_path = self.out / "clause_test_hard.json"
            diagnostic = None
            if split == "test_hard" and clause_path.exists():
                diagnostic = read(clause_path)
                if diagnostic["count"]:
                    lines.append(
                        f"Clause retrieval verified {diagnostic['verified_success_rate']:.2%} "
                        f"of {diagnostic['count']} feasible descriptive requests."
                    )
            for name, result in results.items():
                metrics = result["overall"]
                if "replay_checked" in metrics:
                    lines.append(
                        f"- {name} double replay passed on {metrics['replay_pass_rate']:.1%} "
                        f"of {metrics['replay_checked']} traces."
                    )
            comparisons, gates = {}, {}
            for mode in self.modes:
                source, target = MODES[mode]
                frozen = source + "_frozen"
                if target not in results or frozen not in results:
                    raise ValueError(f"missing {target} or {frozen} evaluation for {split}")
                metrics = dict(results[target]["overall"])
                baseline = dict(results[frozen]["overall"])
                if ndcg is not None:
                    metrics["ndcg_at_10"] = baseline["ndcg_at_10"] = ndcg
                if "f1" in results:
                    metrics["fast_p99_ms"] = results["f1"]["overall"]["latency_ms"]["p99"]
                passed, failures = run_regression_gates(
                    metrics, baseline, RegressionGateConfig(require_fast_p99=True)
                )
                gates[target] = {"passed": passed, "failures": failures}
                lines.append(
                    f"- {target} regression gates "
                    + ("passed" if passed else "failed. " + ", ".join(failures))
                )
            if "a2_s1_v2" in results:
                a = results["a2_s1_v2"]
                keys = sorted(a["per_task_scores"])
                for name in ("s1_frozen", "s2_v2", "f1"):
                    if name not in results:
                        if self.args.only_mode == "both":
                            raise ValueError(f"missing {name} for comparison")
                        continue
                    b = results[name]
                    ci = compare_policies(a, b, self.args.seed)
                    sign = paired_cluster_sign_test(
                        *[[r["per_task_scores"][k] for k in keys] for r in (a, b)],
                        [a["base_task_ids"][k] for k in keys],
                        seed=self.args.seed,
                    )
                    comparisons[name] = {"bootstrap": ci, "sign_test": sign}
                    lines.append(
                        f"- A2 vs {name} {ci['mean_diff']:+.2%} "
                        f"(95% CI {ci['ci_low']:+.2%} to {ci['ci_high']:+.2%}, "
                        f"sign test p = {sign['exact_or_mc_p_value']:.4g})"
                    )
            lines.append("")
            summary[split] = {
                "policies": {k: v["overall"] for k, v in results.items()},
                "by_level": {k: v["by_level"] for k, v in results.items()},
                "comparisons": comparisons,
                "gates": gates,
                "frozen_track_a_ndcg": ndcg,
                "clause_retrieval": diagnostic,
            }
        suffix = "" if self.args.only_mode == "both" else "_" + self.args.only_mode
        save(self.out / f"phase25_summary{suffix}.json", summary)
        write(self.out / f"phase25_report{suffix}.md", lines)


def release_memory():
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main(argv=None):
    runner = Runner(parse_args(argv))
    for stage in STAGES:
        if stage in runner.args.stages:
            getattr(runner, stage)()


if __name__ == "__main__":
    main()

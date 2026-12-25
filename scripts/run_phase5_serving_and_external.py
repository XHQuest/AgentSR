"""Execute Phase 5: Cost-Aware Router, Fast-Slow Distillation (F2), 5-Dim Latency & Zero-Leakage ShoppingBench."""

from __future__ import annotations

import argparse
import gc
import hashlib
import random
from collections import defaultdict
from itertools import zip_longest
import json
import logging
import os
import subprocess
import sys
from functools import cached_property
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_phase2_sft import load_catalog

from agent_sr.environment.reward import proxy_cost
from agent_sr.evaluation.metrics import evaluate_trajectories
from agent_sr.data.task_generator import base_task_id
from agent_sr.rl.outer_loop import task_level
from agent_sr.serving.router_and_distill import cross_fit_f2_scores
from agent_sr.ranking.fast_path import evaluate_fast_path_track_c
from agent_sr.retrieval import CatalogIndex
from agent_sr.retrieval.dense_index import MODEL, DenseCatalogIndex, QwenEncoder
from agent_sr.retrieval.services import CatalogServices
from agent_sr.rl import StratifiedTaskSampler, assert_zero_eval_overlap
from agent_sr.schemas import ShoppingTask
from agent_sr.serving import (
    CostAwareRouter,
    FastSlowDistilledPipeline,
    benchmark_fast_path_concurrency,
    benchmark_routed_two_tier,
    benchmark_slow_e2e_grid,
    benchmark_ttft_and_tpot,
    build_zero_leakage_working_corpus,
    evaluate_routing_pareto,
    run_zero_leakage_policy_predictions,
)
from agent_sr.training import (
    BatchedHFPolicy,
    BatchedVLLMPolicy,
    evaluate_hf_policy_batched,
    split_by_base_task,
)
from agent_sr.serving.shoppingbench_eval import (
    export_sanitized_public_cases,
    load_sanitized_public_cases,
)
from agent_sr.training.hf_eval import _Episode, extract_dense_queries
from agent_sr.training.sft_dataset import generation_prompt

STAGES = (
    "collect_router_train",
    "router_and_f2",
    "bench_5dim_latency",
    "prepare_shoppingbench_public",
    "shoppingbench_policy",
    "shoppingbench_score",
    "report",
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default="Qwen/Qwen3-4B")
    parser.add_argument("--embedding-model", default=MODEL)
    parser.add_argument("--a0-adapter", type=Path, default=None)
    parser.add_argument("--r0-adapter", type=Path, default=None)
    parser.add_argument("--a2-adapter", type=Path, default=None)
    for flag, rel in [
        ("data", "data/processed"),
        ("shoppingbench", "data/eval_external/shoppingbench"),
        ("phase1", "artifacts/phase1"),
        ("phase2", "artifacts/phase2"),
        ("phase25", "artifacts/phase25"),
        ("phase3", "artifacts/phase3"),
        ("phase4", "artifacts/phase4"),
        ("output", "artifacts/phase5"),
    ]:
        if flag in ("phase3", "phase4") and (ROOT / f"{rel}_v2").exists():
            rel += "_v2"
        parser.add_argument(f"--{flag}-dir", type=Path, default=ROOT / rel)
    parser.add_argument("--stages", default="all", help="all or comma-separated " + ",".join(STAGES))
    parser.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
    parser.add_argument("--vllm-mem", type=float, default=0.35)
    parser.add_argument("--router-train-tasks", type=int, default=1600)
    parser.add_argument("--target-slow-rate", type=float, default=0.25)
    parser.add_argument("--latency-tasks", type=int, default=200)
    parser.add_argument("--sb-limit-per-type", type=int, default=None)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    args.stages = [x.strip() for x in (STAGES if args.stages == "all" else args.stages.split(",")) if x.strip()]
    if set(args.stages) - set(STAGES):
        parser.error(f"unknown stages: {set(args.stages) - set(STAGES)}")
    if args.a2_adapter is None:
        args.a2_adapter = args.phase2_dir / "s1"
    if args.a0_adapter is None:
        p3_sum = args.phase3_dir / "phase3_summary.json"
        if p3_sum.is_file():
            p3_meta = json.loads(p3_sum.read_text())
            arm_name = p3_meta.get("full_system_a0_arm", p3_meta.get("promoted_a0_arm", "r4_outer_loop"))
            args.a0_adapter = args.phase2_dir / "s1" if arm_name == "a2_s1_v2_lite" else args.phase3_dir / arm_name
        else:
            args.a0_adapter = args.phase3_dir / "r4_outer_loop"
    if args.r0_adapter is None and (args.phase3_dir / "r0_vanilla_grpo").exists():
        args.r0_adapter = args.phase3_dir / "r0_vanilla_grpo"
    return args


def adapter_sha256(adapter_dir: Path) -> str:
    for filename in ("adapter_model.safetensors", "adapter_model.bin"):
        path = adapter_dir / filename
        if path.is_file():
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                while chunk := stream.read(1024 * 1024):
                    digest.update(chunk)
            return digest.hexdigest()
    raise FileNotFoundError(f"Missing adapter_model.safetensors or adapter_model.bin in {adapter_dir}")


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def release_cuda() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class Phase5Runner:
    def __init__(self, args) -> None:
        self.args = args
        self.out = args.output_dir
        self.tasks_dir = args.data_dir / "track_c_tasks"
        self._vllm: BatchedVLLMPolicy | None = None
        self._lora_id = 100

    @cached_property
    def encoder(self) -> QwenEncoder:
        return QwenEncoder(self.args.embedding_model)

    @cached_property
    def services(self) -> CatalogServices:
        catalog = load_catalog(self.args.data_dir)
        faiss_dir = self.args.phase1_dir / "faiss"
        if faiss_dir.joinpath("meta.json").is_file():
            index = DenseCatalogIndex.load(faiss_dir)
            return CatalogServices(catalog, index, self.encoder)
        return CatalogServices(catalog)

    def load_tasks(self, split: str, limit: int | None = None) -> list[ShoppingTask]:
        path = self.tasks_dir / f"{split}.jsonl"
        with path.open() as fin:
            rows = [ShoppingTask.model_validate_json(line) for line in fin if line.strip()]
        return rows[:limit] if limit is not None else rows

    def get_vllm(self, adapter_dir: Path) -> BatchedVLLMPolicy:
        if self._vllm is None:
            self._vllm = BatchedVLLMPolicy(
                self.args.model_path,
                adapter_dir,
                max_new_tokens=96,
                gpu_memory_utilization=self.args.vllm_mem,
                max_model_len=3072,
                enable_lora=True,
                max_loras=4,
            )
        self._lora_id += 1
        self._vllm.set_adapter(
            adapter_dir, lora_name=f"p5_{self._lora_id}", lora_int_id=self._lora_id
        )
        return self._vllm

    def needed(self, path: Path) -> bool:
        return self.args.force or not path.is_file()

    def stage_collect_router_train(self) -> None:
        pair_path = self.out / "router_train_pairs.json"
        if not self.needed(pair_path):
            return
        digest = adapter_sha256(self.args.a0_adapter)
        train_all = self.load_tasks("train")
        held = []
        for split in ("val", "test", "test_hard"):
            if (self.tasks_dir / f"{split}.jsonl").is_file():
                held.extend(self.load_tasks(split))
        assert_zero_eval_overlap(train_all, held)

        sampler = StratifiedTaskSampler(train_all, seed=self.args.seed)
        subset = sampler.sample_batch(min(self.args.router_train_tasks, len(train_all)))

        fast_res = evaluate_fast_path_track_c(
            subset, self.services.catalog, services=self.services, mode="f1_structured"
        )
        policy = (
            self.get_vllm(self.args.a0_adapter)
            if self.args.backend == "vllm"
            else BatchedHFPolicy(self.args.model_path, self.args.a0_adapter)
        )

        fit, hold = split_by_base_task(
            [{"request_id": t.request_id, "base_task_id": base_task_id(t)} for t in subset],
            val_fraction=0.20, seed=self.args.seed,
        )
        by_id = {t.request_id: t for t in subset}
        traces, certificates, slow_scores = [], {}, {}

        def evaluate(group):
            return evaluate_trajectories(
                group, by_id, infeasible_map=certificates, catalog_map=self.services.catalog.items
            )

        teacher_skus: dict[str, list[str]] = {}
        slow_costs: dict[str, float] = {}
        bs = self.args.eval_batch_size
        for start in range(0, len(subset), bs):
            chunk = subset[start : start + bs]
            eps = [
                _Episode(
                    t,
                    self.services.catalog,
                    "multi_agent",
                    self.args.seed,
                    self.services,
                    env_version="v2",
                    obs_version="v2_lite",
                    retain=False,
                    sensor_feedback=True,
                )
                for t in chunk
            ]
            active = eps
            while active:
                outs = policy([generation_prompt(e.messages) for e in active])
                self.services.prewarm_queries(extract_dense_queries(outs))
                for ep, out in zip(active, outs, strict=True):
                    ep.advance(out)
                active = [e for e in active if not e.env.state.terminated]
            for ep in eps:
                s = ep.env.state
                req_id = ep.env.task.request_id
                slow_costs[req_id] = round(proxy_cost(s, ep.env.task), 4)
                trace = ep.finish()
                traces.append(trace)
                certificates[req_id] = (
                    False if s.termination_reason == "submit" and trace.raw_reward > 0
                    else self.services.is_globally_infeasible(ep.env.task.hard_constraints)
                )
                slow_scores[req_id] = evaluate([trace])["verified_success_rate"]
                if s.termination_reason == "submit" and slow_scores[req_id] >= 1.0:
                    skus = [
                        s.candidate_pool[lid]["sku_id"]
                        for lid in s.selected_local_ids
                        if lid in s.candidate_pool
                    ]
                    if skus:
                        teacher_skus[req_id] = skus

        save_json(
            pair_path,
            {
                "a0_adapter_sha256": digest,
                "task_ids": [t.request_id for t in subset],
                "fit_task_ids": [r["request_id"] for r in fit],
                "hold_task_ids": [r["request_id"] for r in hold],
                "fast_scores": fast_res["per_task_scores"],
                "slow_scores": slow_scores,
                "slow_costs": slow_costs,
                "teacher_selected_skus": teacher_skus,
                "fast_train_overall": fast_res["overall"],
                "slow_train_overall": evaluate(traces),
            },
        )

    @cached_property
    def trained_tiers(self):
        pairs = read_json(self.out / "router_train_pairs.json")
        digest = adapter_sha256(self.args.a0_adapter)
        if pairs.get("a0_adapter_sha256") != digest:
            raise ValueError("A0 checkpoint mismatch. Rebuild collect_router_train with --force.")
        train = {t.request_id: t for t in self.load_tasks("train")}
        fit = [train[k] for k in pairs["fit_task_ids"]]
        hold = [train[k] for k in pairs["hold_task_ids"]]
        if {base_task_id(t) for t in fit} & {base_task_id(t) for t in hold}:
            raise ValueError("overlapping router fit and holdout groups")

        def train_router(fast_scores):
            router = CostAwareRouter(cost_penalty=0.04, seed=self.args.seed)
            inputs = self.services, fast_scores, pairs["slow_scores"], pairs["slow_costs"]
            meta = router.fit(fit, *inputs)
            meta["calibration"] = router.calibrate_threshold(hold, *inputs)
            return router, meta

        router_f1_a0, meta_f1 = train_router(pairs["fast_scores"])
        teachers = pairs["teacher_selected_skus"]
        f2 = FastSlowDistilledPipeline(self.services.catalog, self.services, seed=self.args.seed)
        meta_f2 = f2.fit_from_teacher(fit, teachers)
        scores = cross_fit_f2_scores(
            fit, teachers, self.services.catalog, self.services, n_folds=3, seed=self.args.seed
        )
        audit = f2.evaluate(hold, teacher_selected_skus=teachers)
        scores.update(audit["per_task_scores"])
        router_f2_a0, meta_router_f2 = train_router(scores)
        metadata = {
            "a0_adapter_sha256": digest,
            "router_fit": meta_f1,
            "router_f1_a0": meta_f1,
            "router_f2_a0": meta_router_f2,
            "f2_distill_fit": meta_f2,
            "f2_teacher_retention_out_of_sample": {
                "holdout_task_count": len(hold),
                "f2_top10_retention": audit["overall"].get("topk_teacher_retention"),
                "f1_base_top10_retention": audit["overall"].get("f1_base_topk_retention"),
                "f2_same_pool_base_top10_retention": audit["overall"].get("f2_same_pool_base_topk_retention"),
                "f2_p99_ms": audit["overall"]["latency_ms"]["p99"],
            },
        }
        return f2, router_f1_a0, router_f2_a0, metadata

    def stage_router_and_f2(self) -> None:
        pareto_path = self.out / "router_and_f2_eval.json"
        if not self.needed(pareto_path):
            return
        f2, router_f1_a0, router_f2_a0, metadata = self.trained_tiers
        # Match evaluation scores strictly to the exact A0 adapter directory name!
        a0_arm = self.args.a0_adapter.name
        if a0_arm == "s1":
            a0_arm = "a2_s1_v2_lite"

        split_reports: dict[str, Any] = {}
        for split in ("val", "test", "test_hard"):
            tasks = self.load_tasks(split)
            f1_path = self.args.phase25_dir / f"f1_{split}.json"
            f1_eval = (
                read_json(f1_path)
                if f1_path.is_file()
                else evaluate_fast_path_track_c(
                    tasks, self.services.catalog, services=self.services, mode="f1_structured"
                )
            )
            a0_eval_path = self.args.phase3_dir / "evals" / f"{a0_arm}_{split}.json"
            if a0_eval_path.is_file():
                a0_eval = read_json(a0_eval_path)
            else:
                pol = (
                    self.get_vllm(self.args.a0_adapter)
                    if self.args.backend == "vllm"
                    else BatchedHFPolicy(self.args.model_path, self.args.a0_adapter)
                )
                a0_eval = evaluate_hf_policy_batched(
                    tasks,
                    self.services.catalog,
                    "multi_agent",
                    seed=self.args.seed,
                    generate_fn=pol,
                    batch_size=self.args.eval_batch_size,
                    backend=self.args.backend,
                    services=self.services,
                    env_version="v2",
                    obs_version="v2_lite",
                )

            f2_eval = f2.evaluate(tasks)
            pareto_f1 = evaluate_routing_pareto(
                tasks,
                self.services,
                router_f1_a0,
                f1_eval,
                a0_eval,
                target_slow_rate=self.args.target_slow_rate,
                seed=self.args.seed,
            )
            pareto_f2 = evaluate_routing_pareto(
                tasks,
                self.services,
                router_f2_a0,
                f2_eval,
                a0_eval,
                target_slow_rate=self.args.target_slow_rate,
                fast_item_latencies_ms=f2_eval["per_task_latency_ms"],
                seed=self.args.seed,
            )
            split_reports[split] = {
                "f1_overall": f1_eval["overall"],
                "f2_overall": f2_eval["overall"],
                "a0_overall": a0_eval["overall"],
                "routing_with_f1": pareto_f1,
                "routing_with_f2": pareto_f2,
            }

            r0_path = self.args.phase3_dir / "evals" / f"r0_vanilla_grpo_{split}.json"
            if r0_path.is_file():
                r0 = read_json(r0_path)
                transfer = evaluate_routing_pareto(
                    tasks, self.services, router_f1_a0, f1_eval, r0,
                    target_slow_rate=self.args.target_slow_rate, seed=self.args.seed,
                )
                split_reports[split].update(
                    r0_overall=r0["overall"], routing_f1_with_r0=transfer,
                    oracle_f1_r0=next(row for row in transfer["policies"] if row["policy"] == "Oracle_Upper_Bound"),
                )

        # R0 transfer uses cached evaluations and does not load an R0 model.
        if self.args.r0_adapter is not None:
            metadata["r0_adapter"] = str(self.args.r0_adapter)
            if any((self.args.r0_adapter / name).is_file()
                   for name in ("adapter_model.safetensors", "adapter_model.bin")):
                metadata["r0_adapter_sha256"] = adapter_sha256(self.args.r0_adapter)
        save_json(
            pareto_path,
            {
                "a0_arm": a0_arm,
                "a0_adapter": str(self.args.a0_adapter),
                **metadata,
                "splits": split_reports,
            },
        )

    def stage_bench_5dim_latency(self) -> None:
        lat_path = self.out / "latency_5dim_benchmark.json"
        if not self.needed(lat_path):
            return
        f2, _, router, metadata = self.trained_tiers
        levels = defaultdict(list)
        for task in self.load_tasks("test"):
            levels[task_level(task)].append(task)
        rng = random.Random(self.args.seed)
        for bucket in levels.values():
            rng.shuffle(bucket)
        bench_tasks = [
            t for row in zip_longest(*levels.values()) for t in row if t is not None
        ][:self.args.latency_tasks]
        fast_conc = benchmark_fast_path_concurrency(bench_tasks, f2, concurrencies=(1, 4, 8, 16))

        if self.args.backend == "vllm":
            vllm = self.get_vllm(self.args.a0_adapter)
            gen_full = lambda prompts: vllm(prompts)
            gen_1tok = lambda prompts: vllm.sample(prompts, temperature=0.0, top_p=1.0, max_tokens=1)
        else:
            hf = BatchedHFPolicy(self.args.model_path, self.args.a0_adapter)
            hf1 = BatchedHFPolicy(self.args.model_path, self.args.a0_adapter, max_new_tokens=1)
            gen_full = lambda prompts: hf(prompts)
            gen_1tok = lambda prompts: hf1(prompts)

        ttft_tpot = benchmark_ttft_and_tpot(
            bench_tasks, gen_full, gen_1tok, concurrencies=(1, 4, 8, 16)
        )
        slow_grid, _ = benchmark_slow_e2e_grid(
            bench_tasks[: min(96, len(bench_tasks))],
            self.services,
            gen_full,
            concurrencies=(1, 4, 8, 16),
            tool_budgets=(1, 2, 4, 6),
        )

        f2_bench_eval = f2.evaluate(bench_tasks)
        slow_bench_eval = evaluate_hf_policy_batched(
            bench_tasks,
            self.services.catalog,
            "multi_agent",
            seed=self.args.seed,
            generate_fn=gen_full,
            batch_size=16,
            backend=self.args.backend,
            services=self.services,
            env_version="v2",
            obs_version="v2_lite",
        )
        routed = benchmark_routed_two_tier(
            bench_tasks,
            self.services,
            router,
            f2,
            gen_full,
            f2_bench_eval,
            slow_bench_eval,
            target_slow_rate=self.args.target_slow_rate,
            concurrencies=(1, 4, 8, 16),
            seed=self.args.seed,
        )

        save_json(
            lat_path,
            {
                "a0_adapter_sha256": metadata["a0_adapter_sha256"],
                "benchmark_task_ids": [t.request_id for t in bench_tasks],
                "benchmark_task_count": len(bench_tasks),
                "fast_path_e2e_concurrency": fast_conc,
                "slow_path_ttft_and_tpot": ttft_tpot,
                "slow_path_e2e_concurrency_x_tool_budget": slow_grid,
                "routed_two_tier_concurrency": routed,
            },
        )

    def stage_prepare_shoppingbench_public(self) -> None:
        public_jsonl = self.out / "shoppingbench" / "public_cases.jsonl"
        if self.needed(public_jsonl):
            export_sanitized_public_cases(
                self.args.shoppingbench_dir, public_jsonl, limit_per_type=self.args.sb_limit_per_type
            )
        self._public_prepared = True

    def stage_shoppingbench_policy(self) -> None:
        out = self.out / "shoppingbench"
        public_jsonl = out / "public_cases.jsonl"
        if not public_jsonl.is_file() or (self.args.force and not getattr(self, "_public_prepared", False)):
            self.stage_prepare_shoppingbench_public()
        arms = [
            ("fast_f1_ext", "fast", None),
            ("a2_sft_assisted", "a2", self.args.a2_adapter),
            ("a0_full_rl_assisted", "a0", self.args.a0_adapter),
        ]
        def write_raw(path, label, rows):
            with path.open("w", encoding="utf-8") as stream:
                for row in rows:
                    raw = dict(
                        row, arm=label.replace("_assisted", "_raw"),
                        recommended_product_ids=row["raw_recommended_product_ids"],
                    )
                    stream.write(json.dumps(raw, ensure_ascii=False) + "\n")

        pending = []
        for label, stem, adapter in arms:
            path = out / f"predictions_{stem}.jsonl"
            raw = out / f"predictions_{stem}_raw.jsonl" if adapter else None
            if not self.needed(path) and raw and self.needed(raw):
                rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
                if rows and all("raw_recommended_product_ids" in row for row in rows):
                    write_raw(raw, label, rows)
                    continue
            if self.needed(path) or (raw and self.needed(raw)):
                pending.append((label, path, raw, adapter))
        if not pending:
            return
        manifest = out / "policy_manifest.json"
        hashes = read_json(manifest) if manifest.exists() and not self.args.force else {}
        for label, _, _, adapter in pending:
            if adapter:
                hashes[label] = {"adapter": str(adapter), "sha256": adapter_sha256(adapter)}

        docs_gz = self.args.shoppingbench_dir / "resources" / "documents.jsonl.gz"
        public_cases = load_sanitized_public_cases(public_jsonl)
        cache_dir = self.out / "shoppingbench" / "working_index"
        items, _ = build_zero_leakage_working_corpus(public_cases, docs_gz, cache_dir=cache_dir, force=self.args.force)

        sb_catalog = CatalogIndex(items, catalog_version="sb-v1", index_version="sb-v1")
        dense_dir = cache_dir / "faiss"
        if not self.needed(dense_dir / "meta.json"):
            sb_dense = DenseCatalogIndex.load(dense_dir)
        else:
            sb_dense = DenseCatalogIndex.build_from_items(
                items, model_name=self.args.embedding_model, batch_size=128, encoder=self.encoder,
            )
            sb_dense.save(dense_dir)
        sb_services = CatalogServices(sb_catalog, sb_dense, self.encoder)

        for arm_name, out_file, raw_file, adapter in pending:
            if adapter is None:
                gen_fn = None
            elif self.args.backend == "vllm":
                gen_fn = self.get_vllm(adapter)
            else:
                gen_fn = BatchedHFPolicy(self.args.model_path, adapter)
            preds = run_zero_leakage_policy_predictions(
                public_cases,
                sb_services,
                arm_name,
                generate_fn=gen_fn,
                batch_size=self.args.eval_batch_size,
                seed=self.args.seed,
            )
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_text(
                "\n".join(json.dumps(row, ensure_ascii=False) for row in preds) + "\n",
                encoding="utf-8",
            )

            if raw_file:
                write_raw(raw_file, arm_name, preds)
        save_json(manifest, hashes)

    def stage_shoppingbench_score(self) -> None:
        """Run official ShoppingBench scoring in a SEPARATE subprocess via standalone module."""
        score_path = self.out / "shoppingbench" / "shoppingbench_official_scores.json"
        if not self.needed(score_path) and all(
            p.stat().st_mtime_ns <= score_path.stat().st_mtime_ns
            for p in score_path.parent.glob("predictions_*.jsonl")
        ):
            return
        expected_n = (self.args.sb_limit_per_type * 3) if self.args.sb_limit_per_type else 750
        cmd = [
            sys.executable,
            "-m",
            "agent_sr.serving.shoppingbench_scorer",
            "--out-dir",
            str(self.out / "shoppingbench"),
            "--sb-dir",
            str(self.args.shoppingbench_dir),
            "--embedding-model",
            str(self.args.embedding_model),
            "--expected-cases",
            str(expected_n),
        ]
        if self._vllm is not None:
            del self._vllm
            self._vllm = None
            release_cuda()
        env = dict(
            os.environ,
            PYTHONPATH=str(ROOT / "src"),
            TOKENIZERS_PARALLELISM="false",
            KMP_USE_SHM="0",
            OMP_NUM_THREADS="1",
        )
        subprocess.run(cmd, check=True, env=env)

    def stage_report(self) -> None:
        rf2 = read_json(self.out / "router_and_f2_eval.json")
        lat = read_json(self.out / "latency_5dim_benchmark.json")
        sb_path = self.out / "shoppingbench" / "shoppingbench_official_scores.json"
        sb = read_json(sb_path) if sb_path.is_file() else None

        summary = {
            "a0_adapter": str(self.args.a0_adapter),
            "a2_adapter": str(self.args.a2_adapter),
            "shoppingbench_adapters": read_json(sb_path.with_name("policy_manifest.json"))
            if sb_path.with_name("policy_manifest.json").is_file() else {},
            "router_and_f2": rf2,
            "latency_5dim": lat,
            "shoppingbench": sb,
        }
        save_json(self.out / "phase5_summary.json", summary)

        lines = [
            "# Phase 5 Industrial Serving, Cost-Aware Routing & Zero-Leakage ShoppingBench Report",
            "",
            "## 1. Fast-Slow Distillation (`F2`) & Cost-Aware Routing (`test` & `test_hard`)",
            "",
        ]
        for split in ("test", "test_hard"):
            sp = rf2["splits"][split]
            for tier_label, tier_key in (
                ("F1 + A0", "routing_with_f1"),
                ("F2 + A0", "routing_with_f2"),
                ("F1 + R0 transfer", "routing_f1_with_r0"),
            ):
                if tier_key not in sp:
                    continue
                lines.extend(
                    [
                        f"### {split} ({tier_label})",
                        "",
                        "Modeled First-Screen / Blocking P99 (ms)",
                        "",
                        "| Routing Policy | Verified Success | Slow Route Rate | Modeled First-Screen P99 (ms) | Modeled Blocking P99 (ms) |",
                        "|---|---:|---:|---:|---:|",
                    ]
                )
                for row in sp[tier_key]["policies"]:
                    lines.append(
                        f"| {row['policy']} | {row['verified_success_rate']:.2%} | "
                        f"{row['slow_route_rate']:.1%} | {row['modeled_first_screen_p99_ms']:.2f} | "
                        f"{row['modeled_blocking_e2e_p99_ms']:.2f} |"
                    )
                lines.append("")

        lines.extend(
            [
                f"## 2. Measured 5-Dim Real Wall-Clock Concurrency Latency (N={lat['benchmark_task_count']})",
                "",
                f"- Fast Path `F2` Concurrency `C=1` P99: `{lat['fast_path_e2e_concurrency']['c1']['p99']} ms` "
                f"(`C=16` P99: `{lat['fast_path_e2e_concurrency']['c16']['p99']} ms`)",
                f"- Slow Path `C=1` TTFT P99: `{lat['slow_path_ttft_and_tpot']['c1']['ttft_ms']['p99']} ms`, "
                f"TPOT P99: `{lat['slow_path_ttft_and_tpot']['c1']['tpot_ms']['p99']} ms`",
                f"- Slow Path C=1, tool budget 6, P99 {lat['slow_path_e2e_concurrency_x_tool_budget']['c1_b6']['p99']} ms",
                f"- Routed blocking C=1 P99 {lat['routed_two_tier_concurrency']['c1']['blocking_e2e_p99_ms']} ms",
                f"- Routed Two-Tier First-Screen `C=1` P99: `{lat['routed_two_tier_concurrency']['c1']['first_screen_p99_ms']} ms` "
                f"(`C=16` First-Screen P99: `{lat['routed_two_tier_concurrency']['c16']['first_screen_p99_ms']} ms`)",
                "",
            ]
        )
        if sb is not None:
            lines.extend(
                [
                    f"## 3. External Zero-Leakage `ShoppingBench` (`{sb['evaluated_case_count']}` Intents: Product / Shop / Voucher)",
                    "",
                    "| Policy Arm | Overall | Product | Shop | Voucher | Rule Match |",
                    "|---|---:|---:|---:|---:|---:|",
                ]
            )
            for arm in ("fast_f1_ext", "a2_sft_raw", "a0_full_rl_raw", "a2_sft_assisted", "a0_full_rl_assisted"):
                if arm not in sb["arms"]:
                    continue
                rep = sb["arms"][arm]
                ov = rep["overall"]
                bt = rep["by_task_type"]
                lines.append(
                    f"| {arm} | {ov['success_rate']:.2%} | "
                    f"{bt.get('product', {}).get('success_rate', 0.0):.2%} | "
                    f"{bt.get('shop', {}).get('success_rate', 0.0):.2%} | "
                    f"{bt.get('voucher', {}).get('success_rate', 0.0):.2%} | "
                    f"{ov['rule_match_score']:.4f} |"
                )
            lines.append("")
            lines.append(f"> {sb['note']}")
        (self.out / "phase5_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    runner = Phase5Runner(args)
    for stage in args.stages:
        logging.getLogger(__name__).info("=== Phase 5 stage: %s ===", stage)
        getattr(runner, f"stage_{stage}")()


if __name__ == "__main__":
    main()

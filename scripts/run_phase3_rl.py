"""Run Phase 2.5-Patch re-baselining, Phase 3 Agentic RL + Outer Loop, and Phase 4 System Ablations."""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import sys
import time
from collections import Counter
from functools import cached_property
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_phase2_sft import load_catalog

from agent_sr.data.task_generator import base_task_id
from agent_sr.environment.shopping_env import ShoppingEnv
from agent_sr.evaluation.gates import RegressionGateConfig, run_regression_gates
from agent_sr.evaluation.metrics import paired_bootstrap_ci, paired_cluster_sign_test
from agent_sr.retrieval.dense_index import MODEL, DenseCatalogIndex, QwenEncoder
from agent_sr.retrieval.services import CatalogServices
from agent_sr.rl import (
    NativeGRPOTrainer,
    OuterLoopCurriculumSampler,
    RLConfig,
    StratifiedTaskSampler,
    assert_zero_eval_overlap,
    summarize_train_mining,
)
from agent_sr.rl.grpo_trainer import RLRolloutEpisode
from agent_sr.schemas import ShoppingTask
from agent_sr.training import BatchedHFPolicy, BatchedVLLMPolicy, evaluate_hf_policy_batched
from agent_sr.training.hf_eval import extract_dense_queries
from agent_sr.training.sft_dataset import generation_prompt

ALL_ARMS = (
    "rebaseline_s1_v2_lite",
    "rebaseline_s2_v2_lite",
    "smoke_5step",
    "c30",
    "r0_vanilla_grpo",
    "r1_gigpo_passive",
    "r2_gigpo_branch",
    "r2_cont90",
    "r3_rank_grpo",
    "r4_outer_loop",
    "a1_single_agent_rl",
    "a3_no_sensor_rl",
    "summarize_phase3",
    "summarize_phase4",
)
SPLITS = ("val", "test", "test_hard")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default="Qwen/Qwen3-4B")
    parser.add_argument("--embedding-model", default=MODEL)
    dense = parser.add_mutually_exclusive_group()
    dense.add_argument("--use-faiss", dest="use_faiss", action="store_true", default=None)
    dense.add_argument("--no-faiss", dest="use_faiss", action="store_false")
    for flag, rel in [
        ("data", "data/processed"),
        ("phase1", "artifacts/phase1"),
        ("phase2", "artifacts/phase2"),
        ("phase25", "artifacts/phase25"),
        ("phase3", "artifacts/phase3"),
        ("phase4", "artifacts/phase4"),
    ]:
        parser.add_argument(f"--{flag}-dir", type=Path, default=ROOT / rel)
    parser.add_argument(
        "--arms",
        required=True,
        help="Comma-separated arms from: " + ",".join(ALL_ARMS),
    )
    parser.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
    parser.add_argument("--vllm-mem", type=float, default=0.28)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--kl-coef", type=float, default=0.02)
    parser.add_argument("--prompts-per-step", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--branch-k", type=int, default=2)
    parser.add_argument("--warmup-steps", type=int, default=30)
    parser.add_argument("--fork-steps", type=int, default=30)
    parser.add_argument("--ablation-steps", type=int, default=60)
    parser.add_argument("--outer-steps", type=int, default=30)
    parser.add_argument("--mining-tasks", type=int, default=600)
    parser.add_argument("--mining-var-tasks", type=int, default=200)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--max-eval-tasks", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    if args.use_faiss is None:
        args.use_faiss = (args.phase1_dir / "faiss/meta.json").is_file()
    arms = [x.strip() for x in args.arms.split(",") if x.strip()]
    unknown = set(arms) - set(ALL_ARMS)
    if not arms or unknown:
        parser.error(f"unknown arms: {sorted(unknown)}")
    args.arms = arms
    for out_dir in (args.phase3_dir, args.phase4_dir):
        for protected in (args.phase1_dir, args.phase2_dir):
            if out_dir.resolve().is_relative_to(protected.resolve()):
                parser.error("Phase 1 and Phase 2 directories are read-only")
    return args


def atomic_save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def atomic_save_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(path)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def release_cuda() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def paired_stats(res_a: dict[str, Any], res_b: dict[str, Any], seed: int = 42) -> dict[str, Any]:
    scores_a, scores_b = res_a["per_task_scores"], res_b["per_task_scores"]
    keys = sorted(scores_a)
    if set(keys) != set(scores_b) or res_a["base_task_ids"] != res_b["base_task_ids"]:
        raise ValueError("mismatched task sets for paired comparison")
    vec_a = [scores_a[k] for k in keys]
    vec_b = [scores_b[k] for k in keys]
    clusters = [res_a["base_task_ids"][k] for k in keys]
    return {
        "bootstrap_10k": paired_bootstrap_ci(
            vec_a, vec_b, clusters, n_resamples=10000, seed=seed
        ),
        "cluster_sign_10k": paired_cluster_sign_test(
            vec_a, vec_b, clusters, n_permutations=10000, seed=seed
        ),
    }


class Phase34Runner:
    def __init__(self, args) -> None:
        self.args = args
        self.tasks_dir = args.data_dir / "track_c_tasks"
        self._vllm: BatchedVLLMPolicy | None = None
        self._lora_id = 1

    @cached_property
    def services(self) -> CatalogServices:
        catalog = load_catalog(self.args.data_dir)
        if not self.args.use_faiss:
            return CatalogServices(catalog)
        index = DenseCatalogIndex.load(self.args.phase1_dir / "faiss")
        encoder = QwenEncoder(self.args.embedding_model)
        return CatalogServices(catalog, index, encoder)

    def load_tasks(self, split: str, limit: int | None = None) -> list[ShoppingTask]:
        path = self.tasks_dir / f"{split}.jsonl"
        with path.open() as stream:
            rows = [ShoppingTask.model_validate_json(line) for line in stream if line.strip()]
        return rows[:limit] if limit is not None else rows

    def verify_zero_leakage(self) -> list[ShoppingTask]:
        train = self.load_tasks("train")
        held = []
        for split in SPLITS:
            spath = self.tasks_dir / f"{split}.jsonl"
            if not spath.is_file():
                raise FileNotFoundError(f"required evaluation split missing: {spath}")
            held.extend(self.load_tasks(split))
        assert_zero_eval_overlap(train, held)
        return train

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
            adapter_dir, lora_name=f"eval_{self._lora_id}", lora_int_id=self._lora_id
        )
        return self._vllm

    def needed(self, path: Path) -> bool:
        return self.args.force or not path.is_file()

    def evaluate_checkpoint(
        self,
        name: str,
        adapter_dir: Path,
        out_dir: Path,
        mode: str,
        *,
        splits: tuple[str, ...] = SPLITS,
        obs_version: str = "v2_lite",
        sensor_feedback: bool = True,
        include_rank_tool: bool = False,
    ) -> dict[str, dict[str, Any]]:
        results: dict[str, dict[str, Any]] = {}
        policy = None
        for split in splits:
            out_path = out_dir / "evals" / f"{name}_{split}.json"
            if not self.needed(out_path):
                results[split] = read_json(out_path)
                continue
            t0 = time.perf_counter()
            if self.args.backend == "vllm":
                policy = self.get_vllm(adapter_dir)
            elif policy is None:
                policy = BatchedHFPolicy(self.args.model_path, adapter_dir)
            res = evaluate_hf_policy_batched(
                self.load_tasks(split, self.args.max_eval_tasks),
                self.services.catalog,
                mode,
                seed=self.args.seed,
                generate_fn=policy,
                batch_size=self.args.eval_batch_size,
                backend=self.args.backend,
                services=self.services,
                env_version="v2",
                obs_version=obs_version,
                retain_full_traces=50,
                sensor_feedback=sensor_feedback,
                include_rank_tool=include_rank_tool,
            )
            res.update(
                arm=name,
                adapter_dir=str(adapter_dir),
                env_version="v2",
                obs_version=obs_version,
                sensor_feedback=sensor_feedback,
                include_rank_tool=include_rank_tool,
                wall_s=round(time.perf_counter() - t0, 2),
            )
            if res["overall"].get("replay_pass_rate") != 1.0:
                raise RuntimeError(f"Double replay failed on {name}_{split}")
            atomic_save_json(out_path, res)
            results[split] = res
            logging.getLogger(__name__).info(
                "Eval %s on %s: success=%.2f%% format=%.2f%% wall=%.1fs",
                name,
                split,
                100 * res["overall"]["verified_success_rate"],
                100 * res["overall"]["format_valid_rate"],
                res["wall_s"],
            )
        if self.args.backend != "vllm":
            del policy
            release_cuda()
        return results

    def run_rl_arm(
        self,
        arm_name: str,
        init_adapter: Path,
        out_dir: Path,
        config: RLConfig,
        sampler: Any,
        *,
        eval_splits: tuple[str, ...] = SPLITS,
    ) -> dict[str, Any]:
        ckpt_dir = out_dir / arm_name
        metrics_file = ckpt_dir / "rl_metrics.json"
        if self.needed(metrics_file):
            vllm = self.get_vllm(init_adapter) if self.args.backend == "vllm" else None
            trainer = NativeGRPOTrainer(
                self.args.model_path,
                init_adapter,
                self.services.catalog,
                self.services,
                config,
                vllm_policy=vllm,
            )
            train_summary = trainer.train(sampler, ckpt_dir)
            self._lora_id = max(self._lora_id, trainer._lora_version + 1)
            del trainer
            release_cuda()
        else:
            train_summary = read_json(metrics_file)

        evals = self.evaluate_checkpoint(
            arm_name,
            ckpt_dir,
            out_dir,
            config.mode,
            splits=eval_splits,
            obs_version=config.obs_version,
            sensor_feedback=config.sensor_feedback,
            include_rank_tool=config.include_rank_tool,
        )
        return {"train": train_summary, "evals": evals}

    def _base_rl_kwargs(self) -> dict[str, Any]:
        a = self.args
        return {
            "obs_version": "v2_lite",
            "prompts_per_step": a.prompts_per_step,
            "group_size": a.group_size,
            "branch_k": a.branch_k,
            "lr": a.lr,
            "kl_coef": a.kl_coef,
            "vllm_gpu_memory_utilization": a.vllm_mem,
            "seed": a.seed,
        }

    def arm_rebaseline_s1_v2_lite(self) -> None:
        self.evaluate_checkpoint(
            "a2_s1_v2_lite",
            self.args.phase2_dir / "s1",
            self.args.phase3_dir,
            "multi_agent",
            obs_version="v2_lite",
        )

    def arm_rebaseline_s2_v2_lite(self) -> None:
        self.evaluate_checkpoint(
            "s2_v2_lite",
            self.args.phase2_dir / "s2",
            self.args.phase4_dir,
            "single_agent",
            obs_version="v2_lite",
        )

    def arm_smoke_5step(self) -> None:
        train_tasks = self.verify_zero_leakage()
        sampler = StratifiedTaskSampler(train_tasks, seed=self.args.seed)
        cfg = RLConfig(
            algorithm="gigpo_branch",
            mode="multi_agent",
            steps=5,
            start_step=0,
            **self._base_rl_kwargs(),
        )
        ckpt_dir = self.args.phase3_dir / "smoke_5step"
        if self.needed(ckpt_dir / "rl_metrics.json"):
            vllm = self.get_vllm(self.args.phase2_dir / "s1") if self.args.backend == "vllm" else None
            trainer = NativeGRPOTrainer(
                self.args.model_path,
                self.args.phase2_dir / "s1",
                self.services.catalog,
                self.services,
                cfg,
                vllm_policy=vllm,
            )
            summary = trainer.train(sampler, ckpt_dir)
            self._lora_id = max(self._lora_id, trainer._lora_version + 1)
            del trainer
            release_cuda()
            logging.getLogger(__name__).info("5-step RL smoke PASSED: %s", summary)

    def arm_c30(self) -> None:
        train_tasks = self.verify_zero_leakage()
        sampler = StratifiedTaskSampler(train_tasks, seed=self.args.seed)
        cfg = RLConfig(
            algorithm="vanilla_grpo",
            mode="multi_agent",
            steps=self.args.warmup_steps,
            start_step=0,
            **self._base_rl_kwargs(),
        )
        self.run_rl_arm(
            "c30",
            self.args.phase2_dir / "s1",
            self.args.phase3_dir,
            cfg,
            sampler,
            eval_splits=("val",),
        )

    def _fork_sampler(self) -> StratifiedTaskSampler:
        train_tasks = self.verify_zero_leakage()
        sampler = StratifiedTaskSampler(train_tasks, seed=self.args.seed)
        # Advance sampler deterministically past the 30 warmup steps so forks see fresh batches.
        for _ in range(self.args.warmup_steps):
            sampler.sample_batch(self.args.prompts_per_step)
        return sampler

    def arm_r0_vanilla_grpo(self) -> None:
        cfg = RLConfig(
            algorithm="vanilla_grpo",
            mode="multi_agent",
            steps=self.args.fork_steps,
            start_step=self.args.warmup_steps,
            **self._base_rl_kwargs(),
        )
        self.run_rl_arm(
            "r0_vanilla_grpo",
            self.args.phase3_dir / "c30",
            self.args.phase3_dir,
            cfg,
            self._fork_sampler(),
        )

    def arm_r1_gigpo_passive(self) -> None:
        cfg = RLConfig(
            algorithm="gigpo_passive",
            mode="multi_agent",
            steps=self.args.fork_steps,
            start_step=self.args.warmup_steps,
            **self._base_rl_kwargs(),
        )
        self.run_rl_arm(
            "r1_gigpo_passive",
            self.args.phase3_dir / "c30",
            self.args.phase3_dir,
            cfg,
            self._fork_sampler(),
        )

    def arm_r2_gigpo_branch(self) -> None:
        cfg = RLConfig(
            algorithm="gigpo_branch",
            mode="multi_agent",
            steps=self.args.fork_steps,
            start_step=self.args.warmup_steps,
            **self._base_rl_kwargs(),
        )
        self.run_rl_arm(
            "r2_gigpo_branch",
            self.args.phase3_dir / "c30",
            self.args.phase3_dir,
            cfg,
            self._fork_sampler(),
        )

    def arm_r2_cont90(self) -> None:
        """90-step compute-matched regular-sampler continuation control from r2_gigpo_branch."""
        train_tasks = self.verify_zero_leakage()
        sampler = StratifiedTaskSampler(train_tasks, seed=self.args.seed)
        for _ in range(self.args.warmup_steps + self.args.fork_steps):
            sampler.sample_batch(self.args.prompts_per_step)
        cfg = RLConfig(
            algorithm="gigpo_branch",
            mode="multi_agent",
            steps=self.args.outer_steps,
            start_step=self.args.warmup_steps + self.args.fork_steps,
            **dict(self._base_rl_kwargs(), lr=max(2.5e-6, self.args.lr * 0.7)),
        )
        self.run_rl_arm(
            "r2_cont90",
            self.args.phase3_dir / "r2_gigpo_branch",
            self.args.phase3_dir,
            cfg,
            sampler,
        )

    def arm_r3_rank_grpo(self) -> None:
        cfg = RLConfig(
            algorithm="rank_grpo",
            mode="multi_agent",
            include_rank_tool=False,
            steps=self.args.fork_steps,
            start_step=self.args.warmup_steps,
            **self._base_rl_kwargs(),
        )
        self.run_rl_arm(
            "r3_rank_grpo",
            self.args.phase3_dir / "c30",
            self.args.phase3_dir,
            cfg,
            self._fork_sampler(),
        )

    def _select_inner_winner(self) -> tuple[str, Path, bool, dict[str, Any]]:
        r2_val = read_json(self.args.phase3_dir / "evals/r2_gigpo_branch_val.json")["overall"]
        r3_val_path = self.args.phase3_dir / "evals/r3_rank_grpo_val.json"
        a2_val = read_json(self.args.phase3_dir / "evals/a2_s1_v2_lite_val.json")["overall"]
        track_a_path = self.args.phase1_dir / "track_a.json"
        ndcg = read_json(track_a_path)["LightGBM"]["NDCG@10"] if track_a_path.is_file() else 0.8798

        gate_info: dict[str, Any] = {"r2_val_success": r2_val["verified_success_rate"]}
        if r3_val_path.is_file():
            r3_val = read_json(r3_val_path)["overall"]
            rep = dict(r3_val, ndcg_at_10=ndcg)
            base = dict(a2_val, ndcg_at_10=ndcg)
            passed, reasons = run_regression_gates(rep, base)
            gate_info.update(
                r3_val_success=r3_val["verified_success_rate"],
                r3_gate_passed=passed,
                r3_gate_failures=reasons,
            )
            if passed and r3_val["verified_success_rate"] >= r2_val["verified_success_rate"]:
                gate_info["promoted_inner_arm"] = "r3_rank_grpo"
                return "r3_rank_grpo", self.args.phase3_dir / "r3_rank_grpo", False, gate_info
        gate_info["promoted_inner_arm"] = "r2_gigpo_branch"
        return "r2_gigpo_branch", self.args.phase3_dir / "r2_gigpo_branch", False, gate_info

    def _mine_outer_loop_train_data(
        self,
        train_tasks: list[ShoppingTask],
        parent_adapter: Path,
        include_rank_tool: bool,
        gate_info: dict[str, Any],
    ) -> dict[str, Any]:
        mining_path = self.args.phase3_dir / "outer_loop_mining.json"
        if not self.needed(mining_path):
            return read_json(mining_path)

        sampler = StratifiedTaskSampler(train_tasks, seed=self.args.seed + 777)
        probe_tasks = sampler.sample_batch(min(self.args.mining_tasks, len(train_tasks)))
        policy = (
            self.get_vllm(parent_adapter)
            if self.args.backend == "vllm"
            else BatchedHFPolicy(self.args.model_path, parent_adapter)
        )
        cfg = RLConfig(
            algorithm="rank_grpo" if include_rank_tool else "gigpo_branch",
            mode="multi_agent",
            include_rank_tool=include_rank_tool,
            **self._base_rl_kwargs(),
        )

        # 1) Greedy pass across probe_tasks to classify F01-F10 failures on train split.
        traces = []
        raw_errors_by_id: dict[str, dict[str, int]] = {}
        bs = self.args.eval_batch_size
        for start in range(0, len(probe_tasks), bs):
            chunk = probe_tasks[start : start + bs]
            eps = [
                RLRolloutEpisode(t, self.services.catalog, self.services, cfg, self.args.seed)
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
                fin = ep.finalize()
                traces.append(fin["trace"])
                raw_errors_by_id[fin["trace"].task.request_id] = fin["errors"]

        # 2) Stochastic G=3 pass on L3/L4 subset to identify high-variance frontier tasks.
        var_subset = [
            t for t in probe_tasks if t.request_id.startswith(("L3:", "L4:"))
        ][: self.args.mining_var_tasks]
        if not var_subset:
            var_subset = probe_tasks[: self.args.mining_var_tasks]
        stochastic_returns: dict[str, list[float]] = {t.request_id: [] for t in var_subset}
        if hasattr(policy, "sample"):
            for rep in range(3):
                for start in range(0, len(var_subset), bs):
                    chunk = var_subset[start : start + bs]
                    eps = [
                        RLRolloutEpisode(
                            t,
                            self.services.catalog,
                            self.services,
                            cfg,
                            self.args.seed + 300 + rep * 17,
                        )
                        for t in chunk
                    ]
                    active = eps
                    step_idx = 0
                    while active:
                        outs = policy.sample(
                            [generation_prompt(e.messages) for e in active],
                            temperature=0.9,
                            top_p=0.95,
                            seed=self.args.seed + rep * 10007 + step_idx * 97,
                        )
                        self.services.prewarm_queries(extract_dense_queries(outs))
                        for ep, out in zip(active, outs, strict=True):
                            ep.advance(out)
                        active = [e for e in active if not e.env.state.terminated]
                        step_idx += 1
                    for ep in eps:
                        fin = ep.finalize()
                        stochastic_returns[fin["trace"].task.request_id].append(
                            fin["terminal_reward"]
                        )

        if self.args.backend != "vllm":
            del policy
            release_cuda()

        summary = summarize_train_mining(
            probe_tasks,
            traces,
            stochastic_returns,
            self.services,
            raw_errors_by_id=raw_errors_by_id,
        )
        summary["inner_promotion"] = gate_info
        atomic_save_json(mining_path, summary)
        return summary

    def arm_r4_outer_loop(self) -> None:
        train_tasks = self.verify_zero_leakage()
        by_id = {t.request_id: t for t in train_tasks}
        winner_name, parent_adapter, include_rank, gate_info = self._select_inner_winner()
        mining = self._mine_outer_loop_train_data(
            train_tasks, parent_adapter, include_rank, gate_info
        )
        failed_tasks = [by_id[k] for k in mining["failed_task_ids"] if k in by_id]
        high_var_tasks = [by_id[k] for k in mining["high_variance_task_ids"] if k in by_id]
        guard_tasks = [by_id[k] for k in mining["passing_guard_task_ids"] if k in by_id]
        curriculum = OuterLoopCurriculumSampler(
            train_tasks,
            failed_tasks,
            high_var_tasks,
            guard_tasks,
            mix_ratios=(0.40, 0.30, 0.20, 0.10),
            seed=self.args.seed + 2026,
        )
        cfg = RLConfig(
            algorithm="rank_grpo" if include_rank else "gigpo_branch",
            mode="multi_agent",
            include_rank_tool=include_rank,
            steps=self.args.outer_steps,
            start_step=self.args.warmup_steps + self.args.fork_steps,
            **dict(self._base_rl_kwargs(), lr=max(2.5e-6, self.args.lr * 0.7)),
        )
        self.run_rl_arm(
            "r4_outer_loop",
            parent_adapter,
            self.args.phase3_dir,
            cfg,
            curriculum,
        )

    def arm_a1_single_agent_rl(self) -> None:
        train_tasks = self.verify_zero_leakage()
        sampler = StratifiedTaskSampler(train_tasks, seed=self.args.seed)
        cfg = RLConfig(
            algorithm="gigpo_branch",
            mode="single_agent",
            steps=self.args.ablation_steps,
            start_step=0,
            **self._base_rl_kwargs(),
        )
        self.run_rl_arm(
            "a1_single_agent_rl",
            self.args.phase2_dir / "s2",
            self.args.phase4_dir,
            cfg,
            sampler,
        )

    def arm_a3_no_sensor_rl(self) -> None:
        train_tasks = self.verify_zero_leakage()
        sampler = StratifiedTaskSampler(train_tasks, seed=self.args.seed)
        cfg = RLConfig(
            algorithm="gigpo_branch",
            mode="multi_agent",
            process_shaping=False,
            sensor_feedback=False,
            steps=self.args.ablation_steps,
            start_step=0,
            **self._base_rl_kwargs(),
        )
        self.run_rl_arm(
            "a3_no_sensor_rl",
            self.args.phase2_dir / "s1",
            self.args.phase4_dir,
            cfg,
            sampler,
        )

    def _track_a_ndcg_and_f1(self, split: str) -> tuple[float | None, dict[str, Any] | None]:
        track_a = self.args.phase1_dir / "track_a.json"
        ndcg = read_json(track_a)["LightGBM"]["NDCG@10"] if track_a.is_file() else None
        f1_path = self.args.phase25_dir / f"f1_{split}.json"
        f1 = read_json(f1_path) if f1_path.is_file() else None
        return ndcg, f1

    def arm_summarize_phase3(self) -> None:
        p3 = self.args.phase3_dir
        arms = (
            "a2_s1_v2_lite",
            "r0_vanilla_grpo",
            "r1_gigpo_passive",
            "r2_gigpo_branch",
            "r2_cont90",
            "r3_rank_grpo",
            "r4_outer_loop",
        )
        train_meta = {}
        for arm in ("c30", *arms[1:]):
            m_path = p3 / arm / "rl_metrics.json"
            if m_path.is_file():
                train_meta[arm] = read_json(m_path)

        mining_path = p3 / "outer_loop_mining.json"
        mining = read_json(mining_path) if mining_path.is_file() else None

        summary: dict[str, Any] = {"train_telemetry": train_meta, "outer_loop_mining": mining, "splits": {}}
        lines = [
            "# Phase 3 Agentic RL & Outer Loop Summary",
            "",
        ]
        for split in SPLITS:
            ndcg, f1 = self._track_a_ndcg_and_f1(split)
            evals: dict[str, dict[str, Any]] = {}
            for arm in arms:
                ep = p3 / "evals" / f"{arm}_{split}.json"
                if ep.is_file():
                    evals[arm] = read_json(ep)
            if "c30" not in evals and (p3 / "evals" / f"c30_{split}.json").is_file():
                evals["c30"] = read_json(p3 / "evals" / f"c30_{split}.json")

            lines.extend(
                [
                    f"## {split}",
                    "",
                    "| Arm | Verified Success | Mean Quality | Avg Tool Calls | Unique SKUs | Format Valid | Post Violations |",
                    "|---|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for arm, res in evals.items():
                m = res["overall"]
                lines.append(
                    f"| {arm} | {m['verified_success_rate']:.2%} | {m['mean_quality_valid']:.4f} | "
                    f"{m['avg_tool_calls']:.2f} | {m['unique_sku_count']} | "
                    f"{m['format_valid_rate']:.2%} | {m['post_verifier_violation_rate']:.2%} |"
                )
            lines.append("")

            gates: dict[str, Any] = {}
            if "a2_s1_v2_lite" in evals:
                base_m = dict(evals["a2_s1_v2_lite"]["overall"])
                if ndcg is not None:
                    base_m["ndcg_at_10"] = ndcg
                for arm, res in evals.items():
                    if arm == "a2_s1_v2_lite":
                        continue
                    cur_m = dict(res["overall"])
                    if ndcg is not None:
                        cur_m["ndcg_at_10"] = ndcg
                    if f1 is not None:
                        cur_m["fast_p99_ms"] = f1["overall"]["latency_ms"]["p99"]
                    passed, reasons = run_regression_gates(
                        cur_m, base_m, RegressionGateConfig(require_fast_p99=f1 is not None)
                    )
                    gates[arm] = {"passed": passed, "failures": reasons}

            pairs = [
                ("r0_vanilla_grpo", "a2_s1_v2_lite"),
                ("r1_gigpo_passive", "r0_vanilla_grpo"),
                ("r2_gigpo_branch", "r0_vanilla_grpo"),
                ("r2_gigpo_branch", "r1_gigpo_passive"),
                ("r2_gigpo_branch", "a2_s1_v2_lite"),
                ("r3_rank_grpo", "r2_gigpo_branch"),
                ("r2_cont90", "r2_gigpo_branch"),
                ("r4_outer_loop", "r2_cont90"),
                ("r4_outer_loop", "r2_gigpo_branch"),
                ("r4_outer_loop", "r3_rank_grpo"),
                ("r4_outer_loop", "r0_vanilla_grpo"),
                ("r4_outer_loop", "a2_s1_v2_lite"),
            ]
            comparisons = {}
            for lhs, rhs in pairs:
                if lhs in evals and rhs in evals:
                    comp = paired_stats(evals[lhs], evals[rhs], seed=self.args.seed)
                    comparisons[f"{lhs}_vs_{rhs}"] = comp
                    b = comp["bootstrap_10k"]
                    s = comp["cluster_sign_10k"]
                    lines.append(
                        f"- `{lhs}` vs `{rhs}`: {b['mean_diff']:+.2%} "
                        f"(95% CI [{b['ci_low']:+.2%}, {b['ci_high']:+.2%}], "
                        f"sign-test p={s['exact_or_mc_p_value']:.4g}, clusters={s['nonzero_clusters']})"
                    )
            lines.append("")
            summary["splits"][split] = {
                "overall": {k: v["overall"] for k, v in evals.items()},
                "by_level": {k: v["by_level"] for k, v in evals.items()},
                "gates": gates,
                "comparisons": comparisons,
            }

        # Explicitly separate experimental full-system A0 (`r4_outer_loop`) from val deployment selection!
        val_evals = summary["splits"].get("val", {}).get("overall", {})
        val_gates = summary["splits"].get("val", {}).get("gates", {})
        base_false_abs = val_evals.get("a2_s1_v2_lite", {}).get("false_abstention_rate", 0.01)
        candidates_deploy = [
            arm
            for arm in ("r4_outer_loop", "r3_rank_grpo", "r2_cont90", "r2_gigpo_branch")
            if arm in val_evals
            and val_gates.get(arm, {}).get("passed", False)
            and val_evals[arm].get("format_valid_rate", 0.0) >= 0.99
            and val_evals[arm].get("false_abstention_rate", 1.0) <= base_false_abs + 0.03
        ]
        deploy_winner = (
            max(candidates_deploy, key=lambda k: val_evals[k]["verified_success_rate"])
            if candidates_deploy
            else "a2_s1_v2_lite"
        )
        full_a0 = (
            "r4_outer_loop"
            if "r4_outer_loop" in val_evals
            and val_gates.get("r4_outer_loop", {}).get("passed", False)
            else deploy_winner
        )
        summary["full_system_a0_arm"] = full_a0
        summary["val_deployment_winner_arm"] = deploy_winner
        summary["promoted_a0_arm"] = full_a0
        summary["gate_fallback_used"] = not bool(candidates_deploy)
        summary["promoted_a0_adapter"] = str(
            self.args.phase2_dir / "s1" if full_a0 == "a2_s1_v2_lite" else p3 / full_a0
        )
        atomic_save_json(p3 / "phase3_summary.json", summary)
        atomic_save_lines(p3 / "phase3_report.md", lines)

    def arm_summarize_phase4(self) -> None:
        p3, p4 = self.args.phase3_dir, self.args.phase4_dir
        p3_sum_path = p3 / "phase3_summary.json"
        p3_sum = read_json(p3_sum_path) if p3_sum_path.is_file() else {}
        a0_src = p3_sum.get("full_system_a0_arm", "r4_outer_loop")
        mining_path = p3 / "outer_loop_mining.json"
        a4_src = (
            read_json(mining_path).get("inner_promotion", {}).get("promoted_inner_arm", "r2_gigpo_branch")
            if mining_path.is_file()
            else "r2_gigpo_branch"
        )
        if a0_src == a4_src:
            raise RuntimeError(f"A0 and A4 must not alias to the same checkpoint: {a0_src}")

        arm_sources = {
            "A0_full_system": (p3 / "evals", a0_src),
            "A1_single_agent_rl": (p4 / "evals", "a1_single_agent_rl"),
            "A2_multi_agent_sft": (p3 / "evals", "a2_s1_v2_lite"),
            "A3_no_process_sensor_rl": (p4 / "evals", "a3_no_sensor_rl"),
            "A4_no_outer_loop_rl": (p3 / "evals", a4_src),
            "A4b_no_outer_loop_90step": (p3 / "evals", "r2_cont90"),
            "S2_single_agent_sft": (p4 / "evals", "s2_v2_lite"),
        }

        train_meta = {}
        for label, path in [
            ("A0_full_system", p3 / a0_src / "rl_metrics.json"),
            ("A1_single_agent_rl", p4 / "a1_single_agent_rl/rl_metrics.json"),
            ("A3_no_process_sensor_rl", p4 / "a3_no_sensor_rl/rl_metrics.json"),
            ("A4_no_outer_loop_rl", p3 / a4_src / "rl_metrics.json"),
        ]:
            if path.is_file():
                train_meta[label] = read_json(path)

        summary: dict[str, Any] = {
            "a0_source_arm": a0_src,
            "a4_source_arm": a4_src,
            "train_telemetry": train_meta,
            "splits": {},
        }
        lines = [
            "# Phase 4 System Ablation Summary (Single-Seed Paired Cluster Tests)",
            "",
            f"- `A0_full_system` maps to `{a0_src}`; `A4_no_outer_loop_rl` maps to `{a4_src}`.",
            "",
        ]

        for split in SPLITS:
            ndcg, f1 = self._track_a_ndcg_and_f1(split)
            evals: dict[str, dict[str, Any]] = {}
            for label, (edir, prefix) in arm_sources.items():
                ep = edir / f"{prefix}_{split}.json"
                if ep.is_file():
                    evals[label] = read_json(ep)

            lines.extend(
                [
                    f"## {split}",
                    "",
                    "| Ablation Arm | Verified Success | Mean Quality | Avg Tool Calls | Cost / Success | Unique SKUs | Post Violations |",
                    "|---|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for label, res in evals.items():
                m = res["overall"]
                lines.append(
                    f"| {label} | {m['verified_success_rate']:.2%} | {m['mean_quality_valid']:.4f} | "
                    f"{m['avg_tool_calls']:.2f} | {m['cost_per_success']:.4f} | "
                    f"{m['unique_sku_count']} | {m['post_verifier_violation_rate']:.2%} |"
                )
            lines.append("")

            gates: dict[str, Any] = {}
            if "A2_multi_agent_sft" in evals:
                base_m = dict(evals["A2_multi_agent_sft"]["overall"])
                if ndcg is not None:
                    base_m["ndcg_at_10"] = ndcg
                for label, res in evals.items():
                    cur_m = dict(res["overall"])
                    if ndcg is not None:
                        cur_m["ndcg_at_10"] = ndcg
                    if f1 is not None:
                        cur_m["fast_p99_ms"] = f1["overall"]["latency_ms"]["p99"]
                    passed, reasons = run_regression_gates(
                        cur_m, base_m, RegressionGateConfig(require_fast_p99=f1 is not None)
                    )
                    gates[label] = {"passed": passed, "failures": reasons}

            pairs = [
                ("A0_full_system", "A1_single_agent_rl"),
                ("A0_full_system", "A2_multi_agent_sft"),
                ("A0_full_system", "A3_no_process_sensor_rl"),
                ("A0_full_system", "A4_no_outer_loop_rl"),
                ("A0_full_system", "A4b_no_outer_loop_90step"),
                ("A4_no_outer_loop_rl", "A1_single_agent_rl"),
                ("A4_no_outer_loop_rl", "A3_no_process_sensor_rl"),
                ("A4_no_outer_loop_rl", "A2_multi_agent_sft"),
                ("A1_single_agent_rl", "S2_single_agent_sft"),
                ("A2_multi_agent_sft", "S2_single_agent_sft"),
            ]
            comparisons = {}
            for lhs, rhs in pairs:
                if lhs in evals and rhs in evals:
                    comp = paired_stats(evals[lhs], evals[rhs], seed=self.args.seed)
                    comparisons[f"{lhs}_vs_{rhs}"] = comp
                    b = comp["bootstrap_10k"]
                    s = comp["cluster_sign_10k"]
                    lines.append(
                        f"- `{lhs}` vs `{rhs}`: {b['mean_diff']:+.2%} "
                        f"(95% CI [{b['ci_low']:+.2%}, {b['ci_high']:+.2%}], "
                        f"sign-test p={s['exact_or_mc_p_value']:.4g}, clusters={s['nonzero_clusters']})"
                    )
            lines.append("")
            summary["splits"][split] = {
                "overall": {k: v["overall"] for k, v in evals.items()},
                "by_level": {k: v["by_level"] for k, v in evals.items()},
                "gates": gates,
                "comparisons": comparisons,
            }

        atomic_save_json(p4 / "phase4_summary.json", summary)
        atomic_save_lines(p4 / "phase4_report.md", lines)


def main(argv=None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    args = parse_args(argv)
    runner = Phase34Runner(args)
    for arm in args.arms:
        logging.getLogger(__name__).info("=== Starting arm: %s ===", arm)
        getattr(runner, f"arm_{arm}")()
        logging.getLogger(__name__).info("=== Completed arm: %s ===", arm)


if __name__ == "__main__":
    main()

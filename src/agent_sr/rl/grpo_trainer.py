"""Native single-GPU colocated vLLM + dual-adapter PEFT Agentic RL engine.

Supports:
  - R0: Vanilla trajectory-level GRPO (`vanilla_grpo`)
  - R1: GiGPO with passive anchor-state matching (`gigpo_passive`)
  - R2 / A4: GiGPO with exact `env.snapshot()/restore()` branch replay (`gigpo_branch`)
  - R3: GiGPO + branch replay + group-standardized candidate-span Rank-GRPO (`rank_grpo`)
  - R4 / A0: Outer-Loop curriculum replay + GiGPO/Rank-GRPO
  - A1: Single-Agent RL (`mode="single_agent"`)
  - A3: Multi-Agent RL without process shaping or fine-grained sensor feedback
"""

from __future__ import annotations

import gc
import json
import logging
import math
import re
import shutil
import time
from collections import Counter
from copy import deepcopy
from pathlib import Path
from statistics import fmean, pstdev
from typing import Any, Callable, Literal

import torch
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt
from torch.nn.utils.rnn import pad_sequence

from ..agents.inner_loop import SingleAgentWrapper
from ..environment.bundle_solver import eligible
from ..environment.shopping_env import ShoppingEnv
from ..harness.guides import ROLE_TOOLS
from ..retrieval import CatalogIndex
from ..retrieval.services import CatalogServices
from ..schemas import CONTRACTS, CatalogItem, ShoppingTask, ToolCallAction, TrajectoryTrace
from ..training.hf_eval import BatchedVLLMPolicy, extract_dense_queries
from ..training.sft_dataset import (
    ObsVersion,
    _segments_with_turn,
    generation_prompt,
    initial_messages,
    observation_message,
)
from ..training.sft_trainer import resolve_device
from .anchor_state import (
    compute_canonical_anchor_hash,
    compute_decision_anchor_hash,
    compute_gigpo_advantages,
    standardized,
)
from .loss_mask import compute_masked_grpo_loss
from .rank_grpo_math import compute_rank_grpo_loss

RLAlgorithm = Literal["vanilla_grpo", "gigpo_passive", "gigpo_branch", "rank_grpo"]
_CID_RE = re.compile(r'"(C\d{2,3})"')


class RLConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    algorithm: RLAlgorithm = "gigpo_branch"
    mode: Literal["multi_agent", "single_agent"] = "multi_agent"
    obs_version: ObsVersion = "v2_lite"
    process_shaping: bool = True
    sensor_feedback: bool = True
    include_rank_tool: bool = False
    steps: PositiveInt = 30
    start_step: int = Field(default=0, ge=0)
    prompts_per_step: PositiveInt = 8
    group_size: PositiveInt = 4
    branch_k: int = Field(default=2, ge=0)
    temperature: PositiveFloat = 0.9
    top_p: PositiveFloat = 0.95
    lr: PositiveFloat = 5e-6
    eps_low: PositiveFloat = 0.20
    eps_high: PositiveFloat = 0.28
    kl_coef: float = Field(default=0.02, ge=0.0)
    max_kl_abort: PositiveFloat = 0.50
    kl_target: PositiveFloat = 0.12
    gigpo_alpha: float = Field(default=0.5, ge=0.0)
    gigpo_gamma: float = Field(default=0.95, ge=0.0, le=1.0)
    reward_sd_floor: float = Field(default=0.10, ge=0.0)
    rank_loss_weight: float = Field(default=0.25, ge=0.0)
    rank_gamma: float = Field(default=0.95, ge=0.0, le=1.0)
    ppo_epochs: PositiveInt = 2
    micro_batch_size: PositiveInt = 4
    max_length: PositiveInt = 3072
    max_new_tokens: PositiveInt = 96
    vllm_gpu_memory_utilization: PositiveFloat = 0.28
    reward_mode: Literal["v1_corrected", "v2_rl"] = "v2_rl"
    gradient_checkpointing: bool = True
    seed: int = 42
    device: str = "auto"


def _candidate_order_from_action(action: ToolCallAction) -> list[str]:
    if action.tool not in (
        "rank_candidates",
        "solve_bundle",
        "score_candidates",
        "verify_slate",
        "stop",
    ):
        return []
    if action.tool == "stop" and action.arguments.get("abstain"):
        return []
    raw_ids = action.arguments.get("local_ids")
    if not isinstance(raw_ids, list) or len(raw_ids) < 2:
        return []
    deduped = list(dict.fromkeys(x for x in raw_ids if isinstance(x, str) and x.startswith("C")))
    return deduped if len(deduped) >= 2 else []


def _score_ordered_candidates(
    ordered_ids: list[str], env: ShoppingEnv
) -> list[tuple[str, float]]:
    """Environment-grounded marginal item utility for Rank-GRPO spans."""
    s = env.state
    task = env.task
    pool = s.candidate_pool
    required = set(task.hard_constraints.required_categories)
    optimal_skus = set(env.solve().selected_sku_ids) if pool else set()
    covered: set[str] = set()
    scored: list[tuple[str, float]] = []
    for cid in ordered_ids:
        fact = pool.get(cid)
        if fact is None:
            scored.append((cid, -0.75))
            continue
        item = CatalogItem.model_validate(fact)
        if not eligible(item, task.hard_constraints):
            scored.append((cid, -0.50))
            continue
        util = min(1.5, max(0.0, env._utility(cid))) / 1.5
        cat_bonus = 0.35 if (item.category in required and item.category not in covered) else 0.0
        if item.category in required:
            covered.add(item.category)
        opt_bonus = 0.25 if item.sku_id in optimal_skus else 0.0
        scored.append((cid, round(util + cat_bonus + opt_bonus, 4)))
    return scored


class RLRolloutEpisode:
    """Single trajectory tracker supporting mid-episode snapshot branching."""

    def __init__(
        self,
        task: ShoppingTask,
        catalog: CatalogIndex,
        services: CatalogServices,
        config: RLConfig,
        seed: int,
        *,
        from_snapshot: dict[str, Any] | None = None,
        prefix_messages: list[dict[str, Any]] | None = None,
        prefix_step_records: list[dict[str, Any]] | None = None,
        is_branch: bool = False,
    ) -> None:
        self.config = config
        self.is_branch = is_branch
        self.env = ShoppingEnv(
            catalog,
            services=services,
            env_version="v2",
            process_shaping=config.process_shaping,
            reward_mode=config.reward_mode,
        )
        if from_snapshot is not None:
            self.initial = self.env.restore(from_snapshot)
            self.messages = deepcopy(prefix_messages or [])
            for msg in self.messages:
                if msg["role"] == "assistant":
                    msg["trainable"] = False
            self.step_records = [dict(r, trainable=False) for r in (prefix_step_records or [])]
            self.turn_counter = len(self.step_records)
        else:
            self.initial = self.env.reset(task, seed)
            self.messages = initial_messages(
                task,
                config.mode,
                config.obs_version,
                include_rank_tool=config.include_rank_tool,
            )
            self.step_records = []
            self.turn_counter = 0

        self.wrapper = SingleAgentWrapper(self) if config.mode == "single_agent" else None
        self.actions: list[ToolCallAction] = []
        self.steps: list[Any] = []
        self.errors: Counter[str] = Counter()
        self.turns = 0
        self.valid_turns = 0
        self.branch_candidates: list[dict[str, Any]] = []

    def act(self, state):
        return self._current_action

    def _maybe_record_branch_anchor(
        self,
        pre_state,
        decision_hash: str,
        canonical_hash: str,
    ) -> None:
        if self.is_branch or self.config.algorithm not in ("gigpo_branch", "rank_grpo"):
            return
        if self.config.branch_k <= 0 or pre_state.terminated or pre_state.remaining_calls < 1:
            return
        required = set(pre_state.hard_constraints.required_categories)
        covered = {v["category"] for v in pre_state.candidate_pool.values()}
        missing = required - covered
        priority = 0
        if pre_state.tool_calls_used >= 1 and missing:
            priority = 3
        elif pre_state.violations:
            priority = 2
        elif pre_state.candidate_pool and not pre_state.selected_local_ids:
            priority = 1
        if priority > 0:
            self.branch_candidates.append(
                {
                    "priority": priority,
                    "turn_idx": self.turn_counter,
                    "decision_hash": decision_hash,
                    "canonical_hash": canonical_hash,
                    "snapshot": self.env.snapshot(),
                    "prefix_messages": deepcopy(self.messages),
                    "prefix_step_records": deepcopy(self.step_records),
                }
            )

    def advance(self, output: tuple[str, int] | str) -> None:
        text, tokens = (output, 1) if isinstance(output, str) else output
        if not text.strip():
            text = '{"tool":"invalid","arguments":{}}'
        self.turns += 1
        turn_idx = self.turn_counter
        self.turn_counter += 1

        pre_state = self.env.state.model_copy(deep=True)
        decision_hash = compute_decision_anchor_hash(pre_state)
        canonical_hash = compute_canonical_anchor_hash(pre_state)
        self._maybe_record_branch_anchor(pre_state, decision_hash, canonical_hash)

        self._current_action = ToolCallAction(tool="invalid", tokens=max(1, tokens))
        valid_choice = None
        try:
            raw = json.loads(text)
            if not isinstance(raw, dict) or set(raw) != {"tool", "arguments"}:
                raise ValueError("expected tool and arguments")
            choice = ToolCallAction.model_validate(raw)
            choice.validated_args()
        except json.JSONDecodeError:
            self.errors["invalid_json"] += 1
        except ValueError:
            self.errors["bad_tool_args"] += 1
        else:
            self.valid_turns += 1
            allowed = (
                set(CONTRACTS) - {"delegate"}
                if self.wrapper
                else ROLE_TOOLS[pre_state.active_role]
            )
            if choice.tool not in allowed:
                self.errors["wrong_role"] += 1
            if not self.wrapper or choice.tool in allowed:
                self._current_action = choice.model_copy(update={"tokens": max(1, tokens)})
            if choice.tool in allowed:
                valid_choice = self._current_action

        rank_items: list[tuple[str, float]] = []
        if valid_choice is not None:
            ordered_cids = _candidate_order_from_action(valid_choice)
            if ordered_cids:
                rank_items = _score_ordered_candidates(ordered_cids, self.env)

        shaping_reward = 0.0
        while True:
            action = self.wrapper.act(self.env.state) if self.wrapper else self._current_action
            result = self.env.step(action)
            self.actions.append(action)
            self.steps.append(result)
            if self.config.process_shaping:
                shaping_reward += float(result.observation.get("step_shaping_reward", 0.0))
            if result.terminated or not self.wrapper or self.wrapper.pending is None:
                break

        self.step_records.append(
            {
                "turn_idx": turn_idx,
                "anchor_hash": decision_hash,
                "canonical_hash": canonical_hash,
                "reward": shaping_reward,
                "trainable": True,
                "rank_items": rank_items,
            }
        )
        self.messages.append(
            {
                "role": "assistant",
                "content": text,
                "trainable": True,
                "turn_idx": turn_idx,
                "rank_items": rank_items,
            }
        )
        self.messages.append(
            observation_message(
                result.observation,
                vars(self.env.state),
                len(self.env.state.candidate_pool),
                self.config.mode,
                self.config.obs_version,
                sensor_feedback=self.config.sensor_feedback,
            )
        )

    def finalize(self) -> dict[str, Any]:
        terminal_reward = float(self.env.reward(reward_mode=self.config.reward_mode))
        if self.step_records:
            self.step_records[-1]["reward"] = float(self.step_records[-1]["reward"]) + terminal_reward
        total_return = (
            sum(float(r["reward"]) for r in self.step_records)
            if self.step_records
            else terminal_reward
        )
        fallback, coupon = self.env.fallback()
        trace = TrajectoryTrace(
            task=self.env.task,
            seed=self.initial.replay_seed,
            initial_state=self.initial,
            actions=self.actions,
            steps=self.steps,
            final_state=self.env.state,
            raw_reward=terminal_reward,
            fallback_local_ids=fallback,
            fallback_coupon_id=coupon,
        )
        return {
            "messages": self.messages,
            "step_records": self.step_records,
            "terminal_reward": terminal_reward,
            "total_return": total_return,
            "turns": self.turns,
            "valid_turns": self.valid_turns,
            "errors": dict(self.errors),
            "is_branch": self.is_branch,
            "branch_candidates": self.branch_candidates,
            "trace": trace,
        }


def collect_step_rollouts(
    tasks: list[ShoppingTask],
    catalog: CatalogIndex,
    services: CatalogServices,
    sample_fn: Callable[[list[str], int], list[tuple[str, int]]],
    config: RLConfig,
    step_seed: int,
) -> list[list[dict[str, Any]]]:
    """Collect G rollouts per prompt plus optional K snapshot-branched continuations."""
    groups_eps: list[list[RLRolloutEpisode]] = [
        [
            RLRolloutEpisode(task, catalog, services, config, step_seed + p_idx * 97 + g_idx)
            for g_idx in range(config.group_size)
        ]
        for p_idx, task in enumerate(tasks)
    ]
    active = [ep for grp in groups_eps for ep in grp]
    round_idx = 0
    while active:
        prompts = [generation_prompt(ep.messages) for ep in active]
        outputs = sample_fn(prompts, step_seed + round_idx * 13)
        services.prewarm_queries(extract_dense_queries(outputs))
        for ep, out in zip(active, outputs, strict=True):
            ep.advance(out)
        active = [ep for ep in active if not ep.env.state.terminated]
        round_idx += 1

    grouped_results = [[ep.finalize() for ep in grp] for grp in groups_eps]

    if config.algorithm in ("gigpo_branch", "rank_grpo") and config.branch_k > 0:
        branch_eps: list[tuple[int, RLRolloutEpisode]] = []
        for p_idx, (task, grp_res) in enumerate(zip(tasks, grouped_results, strict=True)):
            rets = [r["terminal_reward"] for r in grp_res]
            # Focus branching on non-saturated or failed rollouts.
            candidates: list[tuple[tuple[int, float, int], dict[str, Any]]] = []
            for g_idx, res in enumerate(grp_res):
                for cand in res["branch_candidates"]:
                    # Prefer higher priority anchor from lower-reward rollout.
                    score_key = (cand["priority"], -res["terminal_reward"], -cand["turn_idx"])
                    candidates.append((score_key, cand))
            if not candidates or (min(rets) > 1.75 and pstdev(rets) < 1e-4):
                continue
            candidates.sort(key=lambda pair: pair[0], reverse=True)
            best_anchor = candidates[0][1]
            for k_idx in range(config.branch_k):
                b_ep = RLRolloutEpisode(
                    task,
                    catalog,
                    services,
                    config,
                    step_seed + 5000 + p_idx * 31 + k_idx,
                    from_snapshot=best_anchor["snapshot"],
                    prefix_messages=best_anchor["prefix_messages"],
                    prefix_step_records=best_anchor["prefix_step_records"],
                    is_branch=True,
                )
                branch_eps.append((p_idx, b_ep))

        active_branches = [ep for _, ep in branch_eps if not ep.env.state.terminated]
        b_round = 0
        while active_branches:
            prompts = [generation_prompt(ep.messages) for ep in active_branches]
            outputs = sample_fn(prompts, step_seed + 9000 + b_round * 17)
            services.prewarm_queries(extract_dense_queries(outputs))
            for ep, out in zip(active_branches, outputs, strict=True):
                ep.advance(out)
            active_branches = [ep for ep in active_branches if not ep.env.state.terminated]
            b_round += 1

        for p_idx, b_ep in branch_eps:
            grouped_results[p_idx].append(b_ep.finalize())

    return grouped_results


def assign_group_advantages(
    group_rollouts: list[dict[str, Any]], config: RLConfig
) -> tuple[list[list[float]], dict[str, float]]:
    """Compute per-turn advantages for all trajectories in one prompt group."""
    base_returns = [r["total_return"] for r in group_rollouts if not r.get("is_branch")]
    returns = [r["total_return"] for r in group_rollouts]
    step_rows = [r["step_records"] for r in group_rollouts]

    _, dec_meta = compute_gigpo_advantages(
        returns,
        step_rows,
        alpha=config.gigpo_alpha,
        gamma=config.gigpo_gamma,
        normalize_combined=True,
        sd_floor=config.reward_sd_floor,
        require_cross_trajectory=True,
    )
    can_rows = [
        [dict(s, anchor_hash=s["canonical_hash"]) for s in row] for row in step_rows
    ]
    _, can_meta = compute_gigpo_advantages(
        returns,
        can_rows,
        alpha=config.gigpo_alpha,
        gamma=config.gigpo_gamma,
        normalize_combined=True,
        sd_floor=config.reward_sd_floor,
        require_cross_trajectory=True,
    )

    if config.algorithm == "vanilla_grpo":
        ep_adv = (
            standardized(base_returns or returns, sd_floor=config.reward_sd_floor)
            or [0.0] * len(returns)
        )
        if len(ep_adv) < len(returns):
            ep_adv.extend([0.0] * (len(returns) - len(ep_adv)))
        turn_adv = [
            [max(-5.0, min(5.0, a)) if s.get("trainable", True) else 0.0 for s in row]
            for a, row in zip(ep_adv, step_rows, strict=True)
        ]
    else:
        raw_adv, _ = compute_gigpo_advantages(
            returns,
            step_rows,
            alpha=config.gigpo_alpha,
            gamma=config.gigpo_gamma,
            normalize_combined=True,
            sd_floor=config.reward_sd_floor,
            require_cross_trajectory=True,
        )
        turn_adv = [
            [a if s.get("trainable", True) else 0.0 for a, s in zip(adv_row, row, strict=True)]
            for adv_row, row in zip(raw_adv, step_rows, strict=True)
        ]

    # consider active signal only when magnitude exceeds micro-cost noise (> 0.02).
    has_signal = any(abs(v) > 0.02 for row in turn_adv for v in row)

    # Pre-standardize Rank-GRPO discounted returns strictly within this prompt group.
    if config.algorithm == "rank_grpo":
        from .rank_grpo_math import discounted_returns

        by_pos: dict[int, list[float]] = {}
        per_traj_turn_gains: list[dict[int, list[float]]] = []
        for rollout in group_rollouts:
            t_map: dict[int, list[float]] = {}
            for msg in rollout["messages"]:
                if (
                    msg["role"] == "assistant"
                    and msg.get("trainable", True)
                    and msg.get("rank_items")
                    and isinstance(msg.get("turn_idx"), int)
                ):
                    raw_r = [float(rv) for _, rv in msg["rank_items"]]
                    gains = discounted_returns(raw_r, config.rank_gamma)
                    t_map[msg["turn_idx"]] = gains
                    for pos_idx, gv in enumerate(gains):
                        by_pos.setdefault(pos_idx, []).append(gv)
            per_traj_turn_gains.append(t_map)

        pos_stats: dict[int, tuple[float, float] | None] = {}
        for pos_idx, vals in by_pos.items():
            if len(vals) >= 2 and (sd := pstdev(vals)) >= 1e-5:
                pos_stats[pos_idx] = (fmean(vals), sd)
            else:
                pos_stats[pos_idx] = None

        for rollout, t_map in zip(group_rollouts, per_traj_turn_gains, strict=True):
            for msg in rollout["messages"]:
                t_idx = msg.get("turn_idx")
                if (
                    msg["role"] == "assistant"
                    and msg.get("trainable", True)
                    and isinstance(t_idx, int)
                    and t_idx in t_map
                ):
                    gains = t_map[t_idx]
                    cids = [cid for cid, _ in msg["rank_items"]]
                    normed = []
                    for pos_idx, (cid, gv) in enumerate(zip(cids, gains, strict=True)):
                        st = pos_stats.get(pos_idx)
                        adv_val = 0.0 if st is None else max(-5.0, min(5.0, (gv - st[0]) / (st[1] + 1e-4)))
                        normed.append((cid, adv_val))
                    msg["rank_items"] = normed

    return turn_adv, {
        "decision_anchor_coverage": dec_meta["anchor_coverage"],
        "canonical_anchor_coverage": can_meta["anchor_coverage"],
        "has_nonzero_advantage": float(has_signal),
        "return_mean": float(fmean(returns)) if returns else 0.0,
        "return_std": float(pstdev(returns)) if len(returns) >= 2 else 0.0,
    }


def _find_subsequence(haystack: list[int], needle: list[int], start: int = 0) -> tuple[int, int] | None:
    if not needle or len(needle) > len(haystack) - start:
        return None
    limit = len(haystack) - len(needle) + 1
    first = needle[0]
    for idx in range(start, limit):
        if haystack[idx] == first and haystack[idx : idx + len(needle)] == needle:
            return idx, idx + len(needle)
    return None


def tokenize_rl_trajectory(
    messages: list[dict[str, Any]],
    turn_advantages: list[float],
    tokenizer: Any,
    max_length: int = 3072,
    *,
    extract_rank_spans: bool = False,
) -> dict[str, Any] | None:
    """Build next-token aligned tensors (`[L-1]` mask/adv/weights + candidate rank spans)."""
    rank_by_turn: dict[int, list[tuple[str, float]]] = {}
    for msg in messages:
        if msg["role"] == "assistant" and msg.get("trainable", True) and msg.get("rank_items"):
            t_idx = msg.get("turn_idx")
            if isinstance(t_idx, int):
                rank_by_turn[t_idx] = list(msg["rank_items"])

    ids: list[int] = []
    target_trainable: list[bool] = []
    target_turn: list[int] = []
    rank_spans: list[tuple[int, int]] = []
    rank_rewards: list[float] = []

    for text, trainable, turn_idx in _segments_with_turn(messages):
        seg_tokens = tokenizer.encode(text, add_special_tokens=False)
        if not seg_tokens:
            continue
        if len(ids) + len(seg_tokens) > max_length:
            break
        seg_offset = len(ids)
        ids.extend(seg_tokens)
        is_active = bool(trainable and 0 <= turn_idx < len(turn_advantages))
        target_trainable.extend([is_active] * len(seg_tokens))
        target_turn.extend([turn_idx if is_active else -1] * len(seg_tokens))

        if extract_rank_spans and is_active and turn_idx in rank_by_turn:
            # Locate candidate ID token spans in next-token space (shifted by -1).
            cursor_char = 0
            cursor_tok = 0
            for cid, r_val in rank_by_turn[turn_idx]:
                quoted = f'"{cid}"'
                pos_char = text.find(quoted, cursor_char)
                if pos_char < 0:
                    continue
                prefix_toks = tokenizer.encode(text[: pos_char + 1], add_special_tokens=False)
                full_toks = tokenizer.encode(
                    text[: pos_char + 1 + len(cid)], add_special_tokens=False
                )
                cursor_char = pos_char + len(quoted)
                local_start = max(cursor_tok, len(prefix_toks))
                local_end = len(full_toks)
                if local_end <= local_start or local_end > len(seg_tokens):
                    found = _find_subsequence(
                        seg_tokens,
                        tokenizer.encode(cid, add_special_tokens=False),
                        cursor_tok,
                    )
                    if found is None:
                        continue
                    local_start, local_end = found
                # Target token at ids[seg_offset + local_pos] is predicted by logit at (seg_offset + local_pos - 1).
                pred_start = seg_offset + local_start - 1
                pred_end = seg_offset + local_end - 1
                if pred_start >= (rank_spans[-1][1] if rank_spans else 0) and pred_end > pred_start:
                    rank_spans.append((pred_start, pred_end))
                    rank_rewards.append(float(r_val))
                    cursor_tok = local_end

    if len(ids) < 2:
        return None
    # Next-token shift: position j in [0..len(ids)-2] predicts ids[j + 1].
    loss_mask = target_trainable[1:]
    if not any(loss_mask):
        return None
    next_turns = target_turn[1:]
    turn_counts = Counter(t for t, m in zip(next_turns, loss_mask, strict=True) if m and t >= 0)
    num_active_turns = max(1, len(turn_counts))

    adv_vec: list[float] = []
    weight_vec: list[float] = []
    for m, t_idx in zip(loss_mask, next_turns, strict=True):
        if m and 0 <= t_idx < len(turn_advantages):
            adv_vec.append(float(turn_advantages[t_idx]))
            weight_vec.append(1.0 / (num_active_turns * turn_counts[t_idx]))
        else:
            adv_vec.append(0.0)
            weight_vec.append(0.0)

    return {
        "input_ids": ids,
        "loss_mask": loss_mask,
        "advantages": adv_vec,
        "token_weights": weight_vec,
        "rank_spans": rank_spans,
        "rank_rewards": rank_rewards,
    }


def _selected_token_logprobs(
    logits: torch.Tensor, target_ids: torch.Tensor, chunk_size: int = 512
) -> torch.Tensor:
    """Chunked fused cross-entropy gather: `[B, L-1]` float32 logprobs with <300MB peak overhead."""
    shifted = logits[:, :-1, :]
    bsz, seqlen, vocab = shifted.shape
    flat_logits = shifted.reshape(-1, vocab)
    flat_targets = target_ids.reshape(-1)
    chunks = [
        -torch.nn.functional.cross_entropy(
            flat_logits[start : start + chunk_size].float(),
            flat_targets[start : start + chunk_size],
            reduction="none",
        )
        for start in range(0, flat_targets.numel(), chunk_size)
    ]
    return torch.cat(chunks, dim=0).view(bsz, seqlen)


class NativeGRPOTrainer:
    """Single-GPU colocated vLLM rollout + dual-adapter PEFT (`default` + `ref_sft`) trainer."""

    def __init__(
        self,
        model_path: str,
        init_adapter_dir: str | Path,
        catalog: CatalogIndex,
        services: CatalogServices,
        config: RLConfig,
        *,
        vllm_policy: BatchedVLLMPolicy | None = None,
        custom_model_and_tokenizer: tuple[Any, Any] | None = None,
        custom_sample_fn: Callable[[list[str], int], list[tuple[str, int]]] | None = None,
    ) -> None:
        self.model_path = str(model_path)
        self.init_adapter_dir = Path(init_adapter_dir)
        self.catalog = catalog
        self.services = services
        self.config = config
        self.device = resolve_device(config.device)
        self.cuda = self.device.type == "cuda"
        self.kl_coef = float(config.kl_coef)
        self._lora_version = config.start_step * 10 + 10

        torch.manual_seed(config.seed)
        if custom_model_and_tokenizer is not None:
            self.model, self.tokenizer = custom_model_and_tokenizer
            self.model = self.model.to(self.device)
        else:
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer

            try:
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
            except Exception:
                self.tokenizer = AutoTokenizer.from_pretrained(self.init_adapter_dir)
            kwargs = {
                "dtype": torch.bfloat16 if self.cuda else torch.float32,
                "attn_implementation": "sdpa",
            }
            try:
                base = AutoModelForCausalLM.from_pretrained(self.model_path, use_kernels=False, **kwargs)
            except TypeError:
                kwargs["torch_dtype"] = kwargs.pop("dtype")
                base = AutoModelForCausalLM.from_pretrained(self.model_path, **kwargs)
            if config.gradient_checkpointing and hasattr(base, "gradient_checkpointing_enable"):
                base.gradient_checkpointing_enable()
                if hasattr(base, "enable_input_require_grads"):
                    base.enable_input_require_grads()
            base.config.use_cache = False
            # Load trainable "default" adapter + frozen "ref_sft" reference adapter on ONE backbone.
            model = PeftModel.from_pretrained(
                base, self.init_adapter_dir, adapter_name="default", is_trainable=True
            )
            model.load_adapter(self.init_adapter_dir, adapter_name="ref_sft", is_trainable=False)
            model.set_adapter("default")
            self.model = model.to(self.device)

        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model.set_adapter("default")
        self.trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        if not self.trainable_params:
            raise RuntimeError("no trainable LoRA parameters found on 'default' adapter")
        self.optimizer = torch.optim.AdamW(self.trainable_params, lr=config.lr, weight_decay=0.01)

        self.custom_sample_fn = custom_sample_fn
        if custom_sample_fn is None:
            self.vllm = vllm_policy or BatchedVLLMPolicy(
                self.model_path,
                self.init_adapter_dir,
                max_new_tokens=config.max_new_tokens,
                gpu_memory_utilization=config.vllm_gpu_memory_utilization,
                max_model_len=config.max_length,
                enable_lora=True,
                max_loras=4,
            )
            self._lora_version += 1
            self.vllm.set_adapter(
                self.init_adapter_dir,
                lora_name=f"policy_{self._lora_version}",
                lora_int_id=self._lora_version,
            )
        else:
            self.vllm = vllm_policy

    def sample_completions(self, prompts: list[str], seed: int) -> list[tuple[str, int]]:
        if self.custom_sample_fn is not None:
            return self.custom_sample_fn(prompts, seed)
        return self.vllm.sample(
            prompts,
            temperature=self.config.temperature,
            top_p=self.config.top_p,
            max_tokens=self.config.max_new_tokens,
            seed=seed,
        )

    def _collate_microbatch(self, examples: list[dict[str, Any]]) -> dict[str, Any]:
        pad_id = int(self.tokenizer.pad_token_id)
        input_ids = pad_sequence(
            [torch.tensor(ex["input_ids"], dtype=torch.long) for ex in examples],
            batch_first=True,
            padding_value=pad_id,
        ).to(self.device)
        attention_mask = pad_sequence(
            [torch.ones(len(ex["input_ids"]), dtype=torch.long) for ex in examples],
            batch_first=True,
            padding_value=0,
        ).to(self.device)
        seq_minus_1 = input_ids.size(1) - 1
        loss_mask = torch.zeros((len(examples), seq_minus_1), dtype=torch.bool, device=self.device)
        advantages = torch.zeros((len(examples), seq_minus_1), dtype=torch.float32, device=self.device)
        token_weights = torch.zeros(
            (len(examples), seq_minus_1), dtype=torch.float32, device=self.device
        )
        for row_idx, ex in enumerate(examples):
            length = len(ex["loss_mask"])
            loss_mask[row_idx, :length] = torch.tensor(ex["loss_mask"], dtype=torch.bool)
            advantages[row_idx, :length] = torch.tensor(ex["advantages"], dtype=torch.float32)
            token_weights[row_idx, :length] = torch.tensor(ex["token_weights"], dtype=torch.float32)
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "target_ids": input_ids[:, 1:],
            "loss_mask": loss_mask,
            "advantages": advantages,
            "token_weights": token_weights,
            "rank_spans": [ex["rank_spans"] for ex in examples],
            "rank_rewards": [ex["rank_rewards"] for ex in examples],
        }

    def _sync_live_lora(self, live_root: Path, step: int) -> Path:
        live_root.mkdir(parents=True, exist_ok=True)
        step_dir = live_root / f"step_{step:03d}"
        self.model.set_adapter("default")
        self.model.save_pretrained(step_dir, selected_adapters=["default"], save_embedding_layers=False)
        if self.vllm is not None:
            self._lora_version += 1
            self.vllm.set_adapter(
                step_dir,
                lora_name=f"policy_{self._lora_version}",
                lora_int_id=self._lora_version,
            )
        # Keep only the 2 most recent live hot-reload directories to save disk space.
        existing = sorted(p for p in live_root.glob("step_*") if p.is_dir())
        for old_dir in existing[:-2]:
            shutil.rmtree(old_dir, ignore_errors=True)
        return step_dir

    def save_checkpoint(self, output_dir: str | Path, metadata: dict[str, Any]) -> Path:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.model.set_adapter("default")
        self.model.save_pretrained(out, selected_adapters=["default"], save_embedding_layers=False)
        self.tokenizer.save_pretrained(out)
        (out / "rl_metrics.json").write_text(json.dumps(metadata, indent=2, allow_nan=False))
        return out

    def train(
        self,
        task_sampler: Any,
        output_dir: str | Path,
        *,
        step_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        live_root = out / "_live_lora"
        metrics_log_path = out / "step_metrics.jsonl"
        history: list[dict[str, Any]] = []
        use_rank = self.config.algorithm == "rank_grpo"

        for rel_step in range(1, self.config.steps + 1):
            global_step = self.config.start_step + rel_step
            t0 = time.perf_counter()
            step_seed = self.config.seed * 10000 + global_step * 131
            prompt_tasks = task_sampler.sample_batch(self.config.prompts_per_step)

            grouped = collect_step_rollouts(
                prompt_tasks,
                self.catalog,
                self.services,
                self.sample_completions,
                self.config,
                step_seed,
            )

            examples: list[dict[str, Any]] = []
            group_metas: list[dict[str, float]] = []
            all_term_rewards: list[float] = []
            total_turns = valid_turns = branch_count = 0

            for grp in grouped:
                turn_advs, g_meta = assign_group_advantages(grp, self.config)
                group_metas.append(g_meta)
                for res, t_adv in zip(grp, turn_advs, strict=True):
                    all_term_rewards.append(res["terminal_reward"])
                    total_turns += res["turns"]
                    valid_turns += res["valid_turns"]
                    branch_count += int(res["is_branch"])
                    ex = tokenize_rl_trajectory(
                        res["messages"],
                        t_adv,
                        self.tokenizer,
                        max_length=self.config.max_length,
                        extract_rank_spans=use_rank,
                    )
                    if ex is not None:
                        examples.append(ex)

            if not examples:
                raise RuntimeError(f"step {global_step}: zero valid tokenized trajectories")

            # Normalize token_weights across all tokenized trajectories in the step batch,
            # then skip zero-signal trajectories so zero-variance groups cost 0 backward FLOPs.
            total_episodes = len(examples)
            total_ep_weight = max(1.0, float(total_episodes))
            for ex in examples:
                ex["token_weights"] = [w / total_ep_weight for w in ex["token_weights"]]
            raw_extracted_rank_spans = sum(len(ex["rank_spans"]) for ex in examples)
            active_examples = [
                ex
                for ex in examples
                if any(abs(a) > 0.02 for a in ex["advantages"])
                or (use_rank and any(abs(r) > 0.02 for r in ex["rank_rewards"]))
            ]
            total_step_rank_spans = sum(len(ex["rank_spans"]) for ex in active_examples)

            rank_span_total = 0.0
            grad_norm_val = 0.0
            if not active_examples:
                mean_kl = 0.0
                last_ratio = 1.0
                last_clip = 0.0
            else:
                microbatches = [
                    self._collate_microbatch(
                        active_examples[i : i + self.config.micro_batch_size]
                    )
                    for i in range(0, len(active_examples), self.config.micro_batch_size)
                ]

                # Cache pre-update old_logprobs ("default") and frozen ref_logprobs ("ref_sft").
                cached_old: list[torch.Tensor] = []
                cached_ref: list[torch.Tensor] = []
                self.model.eval()
                with torch.no_grad():
                    for mb in microbatches:
                        with torch.autocast(
                            self.device.type, dtype=torch.bfloat16, enabled=self.cuda
                        ):
                            self.model.set_adapter("default")
                            old_lp = _selected_token_logprobs(
                                self.model(
                                    input_ids=mb["input_ids"],
                                    attention_mask=mb["attention_mask"],
                                ).logits,
                                mb["target_ids"],
                            )
                            self.model.set_adapter("ref_sft")
                            ref_lp = _selected_token_logprobs(
                                self.model(
                                    input_ids=mb["input_ids"],
                                    attention_mask=mb["attention_mask"],
                                ).logits,
                                mb["target_ids"],
                            )
                        cached_old.append(old_lp.detach())
                        cached_ref.append(ref_lp.detach())

                self.model.set_adapter("default")
                self.model.train()

                epoch_kls: list[float] = []
                epoch_ratios: list[float] = []
                epoch_clips: list[float] = []

                for _ in range(self.config.ppo_epochs):
                    self.optimizer.zero_grad(set_to_none=True)
                    mb_stats: list[dict[str, float]] = []
                    for mb, old_lp, ref_lp in zip(
                        microbatches, cached_old, cached_ref, strict=True
                    ):
                        with torch.autocast(
                            self.device.type, dtype=torch.bfloat16, enabled=self.cuda
                        ):
                            logits = self.model(
                                input_ids=mb["input_ids"],
                                attention_mask=mb["attention_mask"],
                            ).logits
                            new_lp = _selected_token_logprobs(logits, mb["target_ids"])
                            grpo_loss, stats = compute_masked_grpo_loss(
                                new_lp,
                                old_lp,
                                ref_lp,
                                mb["advantages"],
                                mb["loss_mask"],
                                eps_low=self.config.eps_low,
                                eps_high=self.config.eps_high,
                                kl_coef=self.kl_coef,
                                token_weights=mb["token_weights"],
                            )
                            total_mb_loss = grpo_loss * (
                                len(mb["input_ids"]) / total_ep_weight
                            )
                            if (
                                use_rank
                                and any(mb["rank_spans"])
                                and total_step_rank_spans > 0
                            ):
                                mb_span_count = sum(len(sp) for sp in mb["rank_spans"])
                                r_loss, r_stats = compute_rank_grpo_loss(
                                    new_lp,
                                    old_lp,
                                    mb["rank_spans"],
                                    mb["rank_rewards"],
                                    gamma_r=0.0,
                                    eps_low=self.config.eps_low,
                                    eps_high=self.config.eps_high,
                                    ref_logprobs=ref_lp,
                                    kl_coef=self.kl_coef,
                                    group_standardize=False,
                                )
                                total_mb_loss = total_mb_loss + (
                                    self.config.rank_loss_weight
                                    * r_loss
                                    * (mb_span_count / total_step_rank_spans)
                                )
                                rank_span_total += r_stats["rank_spans"]
                        if not torch.isfinite(total_mb_loss):
                            raise RuntimeError(f"step {global_step}: non-finite RL loss detected")
                        total_mb_loss.backward()
                        del logits, new_lp, total_mb_loss
                        mb_stats.append(stats)

                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        self.trainable_params, 1.0, error_if_nonfinite=True
                    )
                    grad_norm_val = float(
                        grad_norm.item() if hasattr(grad_norm, "item") else grad_norm
                    )
                    self.optimizer.step()
                    self.optimizer.zero_grad(set_to_none=True)

                    for p in self.trainable_params:
                        if not torch.isfinite(p).all():
                            raise RuntimeError(
                                f"step {global_step}: non-finite parameter detected"
                            )

                    epoch_kls.append(float(fmean(s["kl"] for s in mb_stats)))
                    epoch_ratios.append(float(fmean(s["mean_ratio"] for s in mb_stats)))
                    epoch_clips.append(float(fmean(s["clip_fraction"] for s in mb_stats)))

                del cached_old, cached_ref, microbatches
                if self.cuda:
                    torch.cuda.empty_cache()
                self._sync_live_lora(live_root, global_step)
                mean_kl = float(epoch_kls[-1])
                last_ratio = float(epoch_ratios[-1])
                last_clip = float(epoch_clips[-1])

            # Gentle dynamic KL controller so policy stays anchored to SFT format validity.
            if mean_kl > self.config.kl_target * 1.5 and self.kl_coef < 0.20:
                self.kl_coef = min(0.20, round(self.kl_coef * 1.25, 5))

            format_valid = valid_turns / max(1, total_turns)
            vram_gb = (
                torch.cuda.max_memory_allocated(self.device) / (1024**3) if self.cuda else 0.0
            )
            step_record = {
                "step": global_step,
                "rel_step": rel_step,
                "algorithm": self.config.algorithm,
                "mode": self.config.mode,
                "episodes": total_episodes,
                "active_episodes": len(active_examples),
                "branch_episodes": branch_count,
                "mean_terminal_reward": round(float(fmean(all_term_rewards)), 4),
                "positive_reward_rate": round(
                    sum(r > 0 for r in all_term_rewards) / max(1, len(all_term_rewards)), 4
                ),
                "decision_anchor_coverage": round(
                    float(fmean(m["decision_anchor_coverage"] for m in group_metas)), 4
                ),
                "canonical_anchor_coverage": round(
                    float(fmean(m["canonical_anchor_coverage"] for m in group_metas)), 4
                ),
                "nonzero_adv_group_rate": round(
                    float(fmean(m["has_nonzero_advantage"] for m in group_metas)), 4
                ),
                "format_valid_rate": round(format_valid, 4),
                "kl": round(mean_kl, 5),
                "kl_coef": self.kl_coef,
                "mean_ratio": round(last_ratio, 4),
                "clip_fraction": round(last_clip, 4),
                "grad_norm": round(grad_norm_val, 4),
                "raw_rank_spans": float(raw_extracted_rank_spans),
                "rank_spans": rank_span_total / max(1, self.config.ppo_epochs),
                "peak_vram_gb": round(vram_gb, 2),
                "step_wall_s": round(time.perf_counter() - t0, 2),
            }
            history.append(step_record)
            with metrics_log_path.open("a") as stream:
                stream.write(json.dumps(step_record, allow_nan=False) + "\n")
            logging.getLogger(__name__).info("RL step %s", step_record)
            if step_callback is not None:
                step_callback(step_record)

            # Circuit breakers at every step for fatal divergence, plus 5/30-step gates.
            if mean_kl > self.config.max_kl_abort:
                raise RuntimeError(
                    f"circuit breaker at step {global_step}: KL {mean_kl:.4f} > {self.config.max_kl_abort}"
                )
            if rel_step in (5, 30) and format_valid < 0.90:
                raise RuntimeError(
                    f"circuit breaker at step {global_step}: format_valid_rate {format_valid:.3f} < 0.90"
                )

        shutil.rmtree(live_root, ignore_errors=True)
        gc.collect()
        if self.cuda:
            torch.cuda.empty_cache()

        summary = {
            "config": self.config.model_dump(),
            "completed_steps": self.config.steps,
            "final_step": self.config.start_step + self.config.steps,
            "mean_terminal_reward_first5": round(
                float(fmean(r["mean_terminal_reward"] for r in history[:5])), 4
            ),
            "mean_terminal_reward_last5": round(
                float(fmean(r["mean_terminal_reward"] for r in history[-5:])), 4
            ),
            "mean_decision_anchor_coverage": round(
                float(fmean(r["decision_anchor_coverage"] for r in history)), 4
            ),
            "mean_canonical_anchor_coverage": round(
                float(fmean(r["canonical_anchor_coverage"] for r in history)), 4
            ),
            "mean_kl": round(float(fmean(r["kl"] for r in history)), 5),
            "max_kl": round(max(r["kl"] for r in history), 5),
            "min_format_valid_rate": round(min(r["format_valid_rate"] for r in history), 4),
            "peak_vram_gb": max(r["peak_vram_gb"] for r in history),
            "total_wall_s": round(sum(r["step_wall_s"] for r in history), 2),
            "last_step": history[-1],
        }
        self.save_checkpoint(out, summary)
        # Ensure persistent vLLM points cleanly to the saved final checkpoint.
        if self.vllm is not None:
            self._lora_version += 1
            self.vllm.set_adapter(
                out, lora_name=f"policy_{self._lora_version}", lora_int_id=self._lora_version
            )
        return summary

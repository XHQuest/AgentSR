"""Policy optimization, anchor-state GiGPO, Rank-GRPO, and Outer-Loop curriculum."""

from .anchor_state import (
    compute_canonical_anchor_hash,
    compute_decision_anchor_hash,
    compute_gigpo_advantages,
)
from .grpo_trainer import NativeGRPOTrainer, RLConfig, collect_step_rollouts, tokenize_rl_trajectory
from .loss_mask import compute_masked_grpo_loss
from .outer_loop import (
    FAILURE_TAXONOMY_CODES,
    OuterLoopCurriculumSampler,
    StratifiedTaskSampler,
    assert_zero_eval_overlap,
    classify_trajectory_failure,
    summarize_train_mining,
)
from .rank_grpo_math import compute_rank_grpo_loss, discounted_returns

__all__ = [
    "FAILURE_TAXONOMY_CODES",
    "NativeGRPOTrainer",
    "OuterLoopCurriculumSampler",
    "RLConfig",
    "StratifiedTaskSampler",
    "assert_zero_eval_overlap",
    "classify_trajectory_failure",
    "collect_step_rollouts",
    "compute_canonical_anchor_hash",
    "compute_decision_anchor_hash",
    "compute_gigpo_advantages",
    "compute_masked_grpo_loss",
    "compute_rank_grpo_loss",
    "discounted_returns",
    "summarize_train_mining",
    "tokenize_rl_trajectory",
]

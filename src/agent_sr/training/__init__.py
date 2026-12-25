"""Phase 2 assistant-only fine-tuning and Track C evaluation."""

from .hf_eval import (
    BatchedHFPolicy,
    BatchedVLLMPolicy,
    compare_policies,
    evaluate_hf_policy_batched,
)
from .sft_dataset import (
    build_sft_example,
    format_episode_messages,
    split_by_base_task,
    tokenize_masked_chat,
)
from .sft_trainer import SFTConfig, train_lora_sft

__all__ = [
    "BatchedHFPolicy",
    "BatchedVLLMPolicy",
    "SFTConfig",
    "build_sft_example",
    "compare_policies",
    "evaluate_hf_policy_batched",
    "format_episode_messages",
    "split_by_base_task",
    "tokenize_masked_chat",
    "train_lora_sft",
]

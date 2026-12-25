from typing import Literal

import torch


def clipped_objective(delta, advantage, eps_low, eps_high):
    ratio = delta.clamp(-10, 10).exp()
    clipped = ratio.clamp(1 - eps_low, 1 + eps_high)
    return torch.minimum(ratio * advantage, clipped * advantage), ratio


def compute_masked_grpo_loss(
    policy_logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    ref_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    loss_mask: torch.Tensor,
    eps_low: float = 0.2,
    eps_high: float = 0.28,
    kl_coef: float = 0.01,
    *,
    reduction: Literal["token_mean", "episode_action_mean"] = "token_mean",
    token_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    shape = policy_logprobs.shape
    if (
        len(shape) != 2
        or loss_mask.dtype != torch.bool
        or any(t.shape != shape for t in (old_logprobs, ref_logprobs, loss_mask))
    ):
        raise ValueError("expected [B,L] log probabilities and boolean mask")
    if token_weights is not None and token_weights.shape != shape:
        raise ValueError("expected [B,L] token_weights")
    if advantages.shape == shape[:1]:
        advantages = advantages[:, None].expand(shape)
    if advantages.shape != shape:
        raise ValueError("expected [B] or [B,L] advantages")
    # Select before arithmetic so even nonfinite padding cannot contaminate gradients.
    new = policy_logprobs[loss_mask].float()
    old = old_logprobs.detach()[loss_mask].float()
    ref = ref_logprobs.detach()[loss_mask].float()
    adv = advantages.detach()[loss_mask].float()
    objective, ratio = clipped_objective(new - old, adv, eps_low, eps_high)
    diff = (ref - new).clamp(-10, 10)
    kl = diff.expm1() - diff
    count = loss_mask.sum().float()
    denom = count.clamp_min(1.0)
    per_tok = kl_coef * kl - objective
    if token_weights is not None:
        w = token_weights.detach()[loss_mask].float()
        w_denom = w.sum().clamp_min(1e-8)
        loss = (per_tok * w).sum() / w_denom if count.item() > 0 else per_tok.sum()
    elif reduction == "episode_action_mean":
        row_counts = loss_mask.sum(dim=1).float()
        active_rows = (row_counts > 0).sum().float().clamp_min(1.0)
        row_w = torch.where(
            row_counts > 0,
            1.0 / (active_rows * row_counts.clamp_min(1.0)),
            torch.zeros_like(row_counts),
        )
        w = row_w[:, None].expand(shape)[loss_mask]
        loss = (per_tok * w).sum() if count.item() > 0 else per_tok.sum()
    else:
        loss = per_tok.sum() / denom
    clipped = ((ratio < 1.0 - eps_low) | (ratio > 1.0 + eps_high)).float()
    return loss, {
        "policy_tokens": count.item(),
        "kl": (kl.sum() / denom).item(),
        "mean_ratio": (ratio.sum() / denom).item(),
        "clip_fraction": (clipped.sum() / denom).item(),
    }

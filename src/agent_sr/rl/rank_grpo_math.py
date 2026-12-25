from collections import defaultdict
from statistics import fmean, pstdev

import torch

from .loss_mask import clipped_objective


def discounted_returns(rewards, gamma):
    returns = []
    running = 0.0
    for reward in reversed(rewards):
        running = reward + gamma * running
        returns.append(running)
    return returns[::-1]


def compute_rank_grpo_loss(
    policy_logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    rank_spans: list[list[tuple[int, int]]],
    rank_rewards: list[list[float]],
    gamma_r: float = 0.95,
    eps_low: float = 0.2,
    eps_high: float = 0.28,
    *,
    ref_logprobs: torch.Tensor | None = None,
    kl_coef: float = 0.0,
    group_standardize: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    if (
        policy_logprobs.ndim != 2
        or policy_logprobs.shape != old_logprobs.shape
        or (ref_logprobs is not None and ref_logprobs.shape != policy_logprobs.shape)
        or len(rank_spans) != len(rank_rewards)
        or len(rank_spans) != len(policy_logprobs)
    ):
        raise ValueError("inconsistent rank batch")
    deltas, kls, raw_returns, positions = [], [], [], []
    by_pos: dict[int, list[float]] = defaultdict(list)
    for row, (spans, rewards) in enumerate(zip(rank_spans, rank_rewards, strict=False)):
        if len(spans) != len(rewards):
            raise ValueError("one reward per rank required")
        row_returns = discounted_returns(rewards, gamma_r)
        for pos_idx, g_val in enumerate(row_returns):
            raw_returns.append(g_val)
            positions.append(pos_idx)
            by_pos[pos_idx].append(g_val)
        previous = 0
        for start, end in spans:
            if not previous <= start < end <= policy_logprobs.size(1):
                raise ValueError("invalid or overlapping rank span")
            previous = end
            new = policy_logprobs[row, start:end].float()
            old = old_logprobs[row, start:end].detach().float()
            deltas.append((new.double() - old.double()).mean().float())
            if ref_logprobs is not None:
                ref = ref_logprobs[row, start:end].detach().float()
                diff = (ref - new).clamp(-10, 10)
                kls.append((diff.expm1() - diff).mean())
    if not deltas:
        return policy_logprobs[:, :0].float().sum(), {
            "mean_ratio": 0.0,
            "mean_return": 0.0,
            "rank_spans": 0.0,
            "kl": 0.0,
        }
    if group_standardize:
        pos_stats = {}
        for pos_idx, vals in by_pos.items():
            if len(vals) >= 2 and (std := pstdev(vals)) >= 1e-5:
                pos_stats[pos_idx] = (fmean(vals), std)
            else:
                pos_stats[pos_idx] = None
        norm_returns = []
        for g_val, pos_idx in zip(raw_returns, positions, strict=True):
            st = pos_stats[pos_idx]
            norm_returns.append(0.0 if st is None else (g_val - st[0]) / (st[1] + 1e-4))
        adv_values = norm_returns
    else:
        adv_values = raw_returns
    delta = torch.stack(deltas)
    gains = delta.new_tensor(adv_values)
    objective, ratio = clipped_objective(delta, gains, eps_low, eps_high)
    kl_term = torch.stack(kls).mean() if kls else delta.new_zeros(())
    loss = -objective.mean() + (kl_coef * kl_term if ref_logprobs is not None and kl_coef > 0 else 0.0)
    return loss, {
        "mean_ratio": ratio.mean().item(),
        "mean_return": float(fmean(raw_returns)),
        "rank_spans": float(len(deltas)),
        "kl": kl_term.item() if kls else 0.0,
    }

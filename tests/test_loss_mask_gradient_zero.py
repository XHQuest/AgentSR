import pytest
import torch

from agent_sr.rl.loss_mask import compute_masked_grpo_loss


@pytest.mark.parametrize("per_token", [True, False])
def test_exact_zero_gradient(per_token):
    logits = torch.arange(24, dtype=torch.float32).reshape(2, 4, 3).requires_grad_()
    new = logits.log_softmax(-1)[:, :, 0]
    mask = torch.tensor([[True, False, False, True], [False, True, False, False]])
    old = new.detach().masked_fill(~mask, float("nan"))
    adv = torch.ones_like(new) if per_token else torch.tensor([1.0, -1.0])
    loss, stats = compute_masked_grpo_loss(new, old, old, adv, mask)
    loss.backward()
    assert stats["policy_tokens"] == 3
    assert (logits.grad[~mask] == 0).all()
    assert torch.isfinite(logits.grad[mask]).all() and (logits.grad[mask] != 0).all()


def test_all_false():
    new = torch.randn(2, 3, requires_grad=True)
    loss, stats = compute_masked_grpo_loss(
        new, new, new, torch.ones(2), torch.zeros_like(new, dtype=torch.bool)
    )
    assert loss.grad_fn and loss.item() == 0 and stats["kl"] == 0
    loss.backward()
    assert (new.grad == 0).all()


@pytest.mark.parametrize("high,expected", [(0.28, 1.25), (0.2, 1.2)])
def test_clip_higher(high, expected):
    new = torch.tensor([[1.25]]).log()
    loss, _ = compute_masked_grpo_loss(
        new, torch.zeros_like(new), new, torch.ones(1), torch.tensor([[True]]), eps_high=high
    )
    assert loss.item() == pytest.approx(-expected)


def test_kl_mask_and_shape_guard():
    new = torch.zeros(1, 2, requires_grad=True)
    ref = torch.tensor([[1.0, 1000.0]])
    mask = torch.tensor([[True, False]])
    loss, stats = compute_masked_grpo_loss(new, new, ref, torch.zeros(1), mask, kl_coef=1)
    assert stats["kl"] == pytest.approx(torch.e - 2)
    loss.backward()
    assert new.grad[0, 0] != 0 and new.grad[0, 1] == 0
    with pytest.raises(ValueError):
        compute_masked_grpo_loss(new, new, ref, torch.zeros(1), mask.float())

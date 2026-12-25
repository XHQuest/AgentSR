import math

import pytest
import torch
from test_schemas_and_contracts import item, task

from agent_sr.environment.shopping_env import ShoppingEnv
from agent_sr.rl.anchor_state import (
    compute_canonical_anchor_hash,
    compute_gigpo_advantages,
)
from agent_sr.rl.rank_grpo_math import compute_rank_grpo_loss, discounted_returns
from agent_sr.schemas import HardConstraints


def test_canonical():
    states = []
    for order in (["a", "b"], ["b", "a"]):
        h = HardConstraints(required_categories=order, excluded_attributes={"brand": order})
        s = ShoppingEnv([]).reset(task(hard_constraints=h))
        s.candidate_pool = {str(j): item(k).model_dump() for j, k in enumerate(order)}
        s.completed_subtasks = order
        states.append(s)
    a, b = states
    assert compute_canonical_anchor_hash(a) == compute_canonical_anchor_hash(b)
    b.active_role = "ranking"
    assert compute_canonical_anchor_hash(a) != compute_canonical_anchor_hash(b)


def test_step_advantage():
    rows = [
        [dict(anchor_hash="a", reward=0), dict(anchor_hash="b", reward=2)],
        [dict(anchor_hash="a", reward=0)],
    ]
    adv, metrics = compute_gigpo_advantages([1, 3], rows, gamma=0.5)
    assert adv[0] == pytest.approx([-0.5, -1])
    assert adv[1] == pytest.approx([0.5])
    assert metrics["anchor_coverage"] == pytest.approx(2 / 3)
    adv, metrics = compute_gigpo_advantages([1, 3], rows, gamma=0)
    assert adv[0] == pytest.approx([-1, -1]) and metrics["anchor_coverage"] == 0
    assert compute_gigpo_advantages([5], [[dict(anchor_hash="a")]])[0] == [[0]]


def test_rank_geometric_ratio_and_returns():
    new = torch.tensor([[0.0, math.log(1.21), 0.0, 0.0, 0.0]], requires_grad=True)
    loss, stats = compute_rank_grpo_loss(
        new, torch.zeros_like(new), [[(0, 2), (3, 4)]], [[1.0, 2.0]], gamma_r=0.5
    )
    assert stats["mean_ratio"] == pytest.approx(1.05)
    assert discounted_returns([1, 2], 0.5) == [2, 2]
    assert loss.item() == pytest.approx(-2.1)
    loss.backward()
    assert new.grad[0].tolist() == pytest.approx([-0.55, -0.55, 0.0, -1.0, 0.0])


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_finite_and_isolated(dtype):
    new = torch.tensor([[5000.0, -5000.0, 1.0, 0.0]], dtype=dtype, requires_grad=True)
    loss, stats = compute_rank_grpo_loss(
        new, -new.detach(), [[(0, 1), (1, 2), (3, 4)]], [[-1.0, 1.0, 0.0]]
    )
    loss.backward()
    assert torch.isfinite(loss) and math.isfinite(stats["mean_ratio"])
    assert torch.isfinite(new.grad).all() and (new.grad[0, 2:] == 0).all()


def test_bad_spans_and_empty():
    new = torch.ones(1, 3, requires_grad=True)
    with pytest.raises(ValueError):
        compute_rank_grpo_loss(new, new, [[(0, 2), (1, 3)]], [[1, 2]])
    loss, _ = compute_rank_grpo_loss(new, new, [[]], [[]])
    loss.backward()
    assert (new.grad == 0).all()


def test_only_rewarded_position_has_gradient_at_zero_discount():
    new = torch.zeros((2, 5), requires_grad=True)
    spans = [[(0, 2), (3, 5)], [(1, 4)]]
    loss, _ = compute_rank_grpo_loss(new, new.detach(), spans, [[0.0, 1.0], [0.0]], gamma_r=0)
    loss.backward()
    assert (new.grad[0, :3] == 0).all() and (new.grad[1] == 0).all()
    assert (new.grad[0, 3:] != 0).all()

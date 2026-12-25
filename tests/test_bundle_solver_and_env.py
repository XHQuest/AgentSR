import pytest
from test_schemas_and_contracts import item, task

from agent_sr.agents.inner_loop import call
from agent_sr.environment.bundle_solver import globally_infeasible, solve_exact_bundle
from agent_sr.environment.shopping_env import ShoppingEnv
from agent_sr.retrieval import CatalogIndex, rrf_fusion
from agent_sr.schemas import CouponRule, HardConstraints


def test_coupon_and_attributes():
    coupon = CouponRule(
        coupon_id="x", min_spend_cents=100, discount_cents=11, applicable_categories=["cup"]
    )
    h = HardConstraints(
        max_budget_cents=190,
        required_categories=("cup", "tea"),
        target_slate_size=2,
        coupons=[coupon],
        required_attributes={"color": ["red"]},
        excluded_attributes={"material": ["lead"]},
    )
    items = [
        item(attributes={"color": "red"}),
        item("b", 101, "tea", attributes={"color": "red"}),
        item("c", 1, attributes={"color": "red", "material": "lead"}),
        item("d", 1),
    ]
    sol = solve_exact_bundle(items, h)
    assert sol.status == "OPTIMAL" and sol.selected_sku_ids == ["a", "b"]
    assert (
        sol.applied_coupon_id,
        sol.subtotal_cents,
        sol.discount_cents,
        sol.final_price_cents,
    ) == ("x", 201, 11, 190)
    assert globally_infeasible(items, h.model_copy(update={"max_budget_cents": 189}))
    assert globally_infeasible(
        items,
        h.model_copy(update={"coupons": (coupon.model_copy(update={"min_spend_cents": 101}),)}),
    )


def test_global_oracle():
    items = [item(availability=False), item("b", 99), item("c", parent_asin="b")]
    assert globally_infeasible(items, HardConstraints(target_slate_size=2))
    assert globally_infeasible([], HardConstraints())
    assert not globally_infeasible(items, HardConstraints())
    assert not globally_infeasible(items, HardConstraints(), time_limit_s=0)
    assert solve_exact_bundle(items, HardConstraints(), {"c": 2.0}).selected_sku_ids == ["c"]


def test_snapshot_independent():
    env = ShoppingEnv([item(), item("b", category="tea")])
    env.reset(task(), 7)
    env.step(call("delegate", role="retrieval"))
    snap = env.snapshot()
    first = env.step(call("lexical_search", query="cup"))
    assert first.state.remaining_calls == 7 and first.state.proxy_latency_ms == 12
    env.restore(snap)
    assert env.snapshot() == snap
    assert env.step(call("lexical_search", query="cup")) == first
    env.restore(snap)
    assert env.step(call("get_items", sku_ids=["b"])).state.sku_to_local_id == {"b": "C01"}
    assert first.state.sku_to_local_id == {"a": "C01"}
    assert not snap["state"]["candidate_pool"]


def test_index_and_rrf():
    from pathlib import Path
    from tempfile import TemporaryDirectory

    with TemporaryDirectory(dir=Path(__file__).parent) as path:
        index = CatalogIndex([item("b", category="tea"), item()], index_version="i2")
        index.save(path)
        loaded = CatalogIndex.load(path, index_version="i2")
        assert loaded.search("cup") == index.search("cup")
        assert list(loaded.search("cup")) == ["a"]
        assert loaded.search("unknown") == {}
        with pytest.raises(ValueError):
            CatalogIndex.load(path, index_version="i1")
    scores = rrf_fusion([["a", "b"], ["b", "c"]])
    assert list(scores) == ["b", "a", "c"]
    assert scores["b"] == pytest.approx(1 / 61 + 1 / 62)


@pytest.mark.parametrize(
    "tool,args",
    [
        ("lexical_search", {"query": "cup"}),
        ("dense_search", {"query": "cup"}),
        ("cf_recall", {}),
        ("filter_catalog", {}),
        ("get_items", {"sku_ids": ["a"]}),
    ],
)
def test_recall(tool, args):
    for items, status in [([], "EMPTY"), ([item(popularity=1)], "OK")]:
        env = ShoppingEnv(items)
        env.reset(task())
        env.step(call("delegate", role="retrieval"))
        assert env.step(call(tool, **args)).observation["status"] == status


def test_coupon_discount_capped_and_verified():
    h = HardConstraints(
        target_slate_size=2,
        coupons=[
            CouponRule(
                coupon_id="cup",
                min_spend_cents=1,
                discount_cents=500,
                applicable_categories=["cup"],
            ),
            CouponRule(coupon_id="small", min_spend_cents=1, discount_cents=10),
        ],
    )
    env = ShoppingEnv([item(), item("b", 101, "tea")])
    env.reset(task(hard_constraints=h))
    env.step(call("delegate", role="retrieval"))
    state = env.step(call("filter_catalog")).state
    sol = env.solve()
    checked = env.harness.verify_slate(state, ["C01", "C02"], sol.applied_coupon_id)
    assert checked.valid and checked.final_price_cents == sol.final_price_cents == 101
    assert checked.discount_cents == 100


@pytest.mark.parametrize(
    "limits", [dict(deadline_ms=11), dict(max_total_tokens=1), dict(max_steps=1)]
)
def test_episode_limits(limits):
    env = ShoppingEnv([item()])
    env.reset(task(**limits))
    result = env.step(call("delegate", role="retrieval"))
    if not result.terminated:
        result = env.step(call("lexical_search", query="cup"))
    assert result.terminated and result.state.termination_reason == "budget"
    assert result.state.tool_calls_used == 0 and not result.state.candidate_pool
    with pytest.raises(RuntimeError):
        env.step(call("stop", abstain=True))


def test_clarification():
    env = ShoppingEnv([])
    env.reset(task())
    result = env.step(call("clarify", question="Which size?"))
    assert result.terminated and result.state.termination_reason == "clarify"
    assert result.observation["question"] == "Which size?"


def test_solver_matches_exhaustive_verification():
    from itertools import combinations

    items = [
        item(),
        item("b", 95, parent_asin="a"),
        item("c", 110, "tea"),
        item("d", 120, "tea"),
        item("e", 5, "tea", availability=False),
    ]
    coupons = [
        CouponRule(
            coupon_id="tea", min_spend_cents=120, discount_cents=40, applicable_categories=["tea"]
        ),
        CouponRule(coupon_id="both", min_spend_cents=205, discount_cents=20),
    ]
    for size in (1, 2, 3, 4):
        for budget in (0, 175, 210, None):
            h = HardConstraints(
                target_slate_size=size,
                max_budget_cents=budget,
                coupons=coupons,
                required_categories=["tea"],
            )
            env = ShoppingEnv(items)
            env.reset(task(hard_constraints=h))
            env.step(call("delegate", role="retrieval"))
            s = env.step(call("filter_catalog")).state
            prices = []
            for slate in combinations(s.candidate_pool, size):
                for coupon in (None, "tea", "both"):
                    result = env.harness.verify_slate(s, list(slate), coupon)
                    if result.valid:
                        prices.append(result.final_price_cents)
            sol = env.solve()
            assert sol.feasible == bool(prices)
            if prices:
                assert sol.final_price_cents == min(prices)
            else:
                assert sol.status == "INFEASIBLE"


def test_offline_dense_and_cf_features():
    index = CatalogIndex(
        [item(), item("b", category="tea")],
        token_vectors={"mug": [1, 0], "cup": [1, 0], "tea": [0, 1]},
        item_neighbors={"a": {"b": 0.9}},
    )
    env = ShoppingEnv(index)
    env.reset(task(user_history_summary=["a"]))
    env.step(call("delegate", role="retrieval"))
    assert env.step(call("dense_search", query="mug", top_k=1)).observation["scores"] == {"a": 1}
    env.step(call("delegate", role="retrieval"))
    assert env.step(call("cf_recall")).observation["scores"] == {"b": 0.9}

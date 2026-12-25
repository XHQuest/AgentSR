import pytest
from test_double_replay_and_inner_loop import Script
from test_schemas_and_contracts import item, task

from agent_sr.agents.inner_loop import InnerLoopRunner, SingleAgentWrapper, call
from agent_sr.environment.reward import diversity, proxy_cost, quality
from agent_sr.environment.shopping_env import ShoppingEnv
from agent_sr.schemas import HardConstraints


def run(items, end, repeats=1, **constraints):
    policy = SingleAgentWrapper(Script(*[call("filter_catalog") for _ in range(repeats)], end))
    return InnerLoopRunner(ShoppingEnv(items)).run(
        task(hard_constraints=HardConstraints(**constraints)), policy
    )


def test_hallucination_and_invalid():
    for action in (
        call("stop", local_ids=["C99"]),
        call("stop"),
        call("stop", local_ids=["C01"], hard_constraints={}),
    ):
        trace = run([item()], action)
        assert trace.raw_reward == pytest.approx(
            -1 - 0.1 * proxy_cost(trace.final_state, trace.task)
        )


def test_one_cent_over():
    trace = run([item()], call("stop", local_ids=["C01"]), max_budget_cents=99)
    assert trace.final_state.violations == [{"code": "OVER_BUDGET", "excess_cents": 1}]
    assert trace.raw_reward == pytest.approx(-0.5 - 0.1 * proxy_cost(trace.final_state, trace.task))


def test_false_abstention_on_missed_candidate():
    policy = SingleAgentWrapper(
        Script(call("filter_catalog", category="tea"), call("stop", abstain=True))
    )
    trace = InnerLoopRunner(ShoppingEnv([item()])).run(task(), policy)
    assert not trace.final_state.candidate_pool
    assert trace.raw_reward == pytest.approx(-0.3 - 0.1 * proxy_cost(trace.final_state, trace.task))


def test_quality_gates():
    assert quality() == 0
    assert quality(personal=0.6) == pytest.approx(0.6)
    assert quality(rel=1, soft=0) == pytest.approx(0.45 / 0.65)
    assert quality(rel=0.24, dn=1) == quality(rel=0.24, dn=0)
    assert quality(rel=0.25, dn=1) > quality(rel=0.25, dn=0)
    assert diversity([item(popularity=0)]) == 0
    assert quality(dn=1) == 0


@pytest.mark.parametrize(
    "ids,code", [(["C01", "C01"], "DUPLICATE_SKU"), (["C01", "C02"], "DUPLICATE_VARIANT")]
)
def test_variants(ids, code):
    trace = run(
        [item(), item("b", parent_asin="a")], call("stop", local_ids=ids), target_slate_size=2
    )
    assert code in {v["code"] for v in trace.final_state.violations}
    assert trace.raw_reward < -0.5


def test_redundancy_and_fallback():
    end = call("stop", local_ids=["C01"])
    normal, redundant, stalled = [run([item()], end, n) for n in (1, 2, 3)]
    assert normal.raw_reward > redundant.raw_reward > 1
    assert stalled.raw_reward < 0 and stalled.fallback_local_ids == ["C01"]
    assert not stalled.final_state.selected_local_ids


def test_tamper_policy_sees_copy():
    class Tamper:
        def act(self, state):
            state.candidate_pool["C01"] = item(price=0).model_dump()
            return call("stop", local_ids=["C01"])

    trace = InnerLoopRunner(ShoppingEnv([item()])).run(task(), Tamper())
    assert trace.raw_reward < -1 and not trace.final_state.candidate_pool

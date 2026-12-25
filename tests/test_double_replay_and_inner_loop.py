import pytest
from test_schemas_and_contracts import item, task

from agent_sr.agents.inner_loop import (
    InnerLoopRunner,
    RuleMockPolicy,
    SingleAgentWrapper,
    call,
)
from agent_sr.environment.shopping_env import ShoppingEnv
from agent_sr.harness.replay import replay_environment, replay_observation
from agent_sr.schemas import HardConstraints, TrajectoryTrace


class Script:
    def __init__(self, *actions):
        self.actions = iter(actions)

    def act(self, state):
        return next(self.actions, None) or RuleMockPolicy().act(state)


def test_submit_double_replay():
    env = ShoppingEnv([item()])
    trace = InnerLoopRunner(env).run(task(), RuleMockPolicy(), seed=17)
    trace = TrajectoryTrace.model_validate_json(trace.model_dump_json())
    assert trace.final_state.termination_reason == "submit" and trace.raw_reward > 1
    assert {step.state.active_role for step in trace.steps} == {"planner", "retrieval", "ranking"}
    assert replay_environment(trace, env).matched
    changed = ShoppingEnv([item(price=111)])
    assert replay_observation(trace, changed).matched
    assert not replay_environment(trace, changed).matched
    trace.steps[1].observation["items"][0]["price_cents"] = 400
    assert not replay_observation(trace, env).matched
    assert not replay_environment(trace, env).matched


@pytest.mark.parametrize("category,code", [("tea", "MISSING_CATEGORY"), ("cup", "OVER_BUDGET")])
def test_structured_repair(category, code):
    env = ShoppingEnv([item(), item("b", 99, category)])
    h = HardConstraints(max_budget_cents=99, required_categories=[category])
    policy = Script(
        call("delegate", role="retrieval"),
        call("lexical_search", query="cup"),
        call("delegate", role="ranking"),
        call("verify_slate", local_ids=["C01"]),
    )
    trace = InnerLoopRunner(env).run(task(hard_constraints=h), policy)
    assert code in {v["code"] for v in trace.steps[3].state.violations}
    assert trace.final_state.selected_local_ids == ["C02"] and trace.raw_reward > 0


@pytest.mark.parametrize("items", [[], [item()]])
def test_infeasible(items):
    trace = InnerLoopRunner(ShoppingEnv(items)).run(
        task(hard_constraints=HardConstraints(max_budget_cents=0)), RuleMockPolicy()
    )
    assert trace.final_state.abstained and 0 < trace.raw_reward < 0.2


def test_single_policy():
    policy = SingleAgentWrapper(
        Script(
            call("filter_catalog"),
            call("score_candidates", local_ids=["C01"]),
            call("stop", local_ids=["C01"]),
        )
    )
    trace = InnerLoopRunner(ShoppingEnv([item()])).run(task(), policy)
    assert trace.raw_reward > 1
    assert trace.final_state.retrieval_scores["C01"]["score_candidates"] == 1


@pytest.mark.parametrize("budget,reason", [(1, "budget"), (8, "stall")])
def test_fallback(budget, reason):
    policy = SingleAgentWrapper(Script(*[call("filter_catalog") for _ in range(4)]))
    trace = InnerLoopRunner(ShoppingEnv([item()])).run(task(max_tool_calls=budget), policy)
    assert trace.final_state.termination_reason == reason
    assert trace.fallback_local_ids == ["C01"]
    assert trace.raw_reward < -1 and not trace.final_state.selected_local_ids
    assert replay_environment(trace, ShoppingEnv([item()])).matched

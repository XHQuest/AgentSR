from typing import Protocol

from ..environment.shopping_env import ShoppingEnv
from ..harness.guides import ROLE_TOOLS, repair_guide
from ..schemas import AgentState, ShoppingTask, ToolCallAction, TrajectoryTrace


class BasePolicy(Protocol):
    def act(self, state: AgentState) -> ToolCallAction: ...


def call(tool, **kwargs):
    return ToolCallAction(tool=tool, arguments=kwargs)


class RuleMockPolicy:
    def act(self, state):
        s = state
        if s.active_role == "retrieval":
            if not s.candidate_pool and s.tool_calls_used == 0:
                return call("lexical_search", query=s.query)
            return call("filter_catalog", top_k=10000)
        if s.active_role == "ranking":
            if not s.selected_local_ids or s.violations:
                return call("solve_bundle")
            return call("verify_slate", local_ids=s.selected_local_ids, coupon_id=s.applied_coupon_id)
        if s.violations:
            role = "retrieval" if repair_guide(s.violations) == "filter_catalog" else "ranking"
            return call("delegate", role=role)
        if not s.candidate_pool or s.last_observation.get("status") == "INFEASIBLE":
            if "filter_catalog" in s.completed_subtasks:
                return call("stop", abstain=True)
            return call("delegate", role="retrieval")
        if s.last_observation.get("valid"):
            return call("stop", local_ids=s.selected_local_ids, coupon_id=s.applied_coupon_id)
        return call("delegate", role="ranking")


class SingleAgentWrapper:
    """Route a single policy's tool choices through the same budgeted role transitions."""

    def __init__(self, policy: BasePolicy):
        self.policy = policy
        self.pending = None

    def act(self, state):
        if state.step == 0:
            self.pending = None
        if self.pending is not None:
            action, self.pending = self.pending, None
            return action
        action = self.policy.act(state)
        if state.active_role == "planner":
            for role in ("retrieval", "ranking"):
                if action.tool in ROLE_TOOLS[role]:
                    self.pending = action
                    return call("delegate", role=role)
        return action


class InnerLoopRunner:
    def __init__(self, env: ShoppingEnv):
        self.env = env

    def run(self, task: ShoppingTask, policy: BasePolicy, seed: int = 42) -> TrajectoryTrace:
        initial = self.env.reset(task, seed)
        state = initial
        actions, steps = [], []
        while not state.terminated:
            action = policy.act(state.model_copy(deep=True))
            actions.append(action.model_copy(deep=True))
            result = self.env.step(action)
            steps.append(result)
            state = result.state
        reward = self.env.reward()
        fallback, coupon = self.env.fallback()
        return TrajectoryTrace(
            task=task.model_copy(deep=True),
            seed=seed,
            initial_state=initial,
            actions=actions,
            steps=steps,
            final_state=state.model_copy(deep=True),
            raw_reward=reward,
            fallback_local_ids=fallback,
            fallback_coupon_id=coupon,
        )

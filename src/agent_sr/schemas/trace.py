from typing import Any

from pydantic import Field

from .actions import ToolCallAction
from .catalog import FrozenModel
from .state import AgentState, ShoppingTask


class VerificationResult(FrozenModel):
    valid: bool
    violations: list[dict[str, Any]]
    subtotal_cents: int = 0
    discount_cents: int = 0
    final_price_cents: int = 0


class StepResult(FrozenModel):
    state: AgentState
    observation: dict[str, Any]
    terminated: bool

    @property
    def step_shaping_reward(self) -> float:
        return self.observation.get("step_shaping_reward", 0.0)


class TrajectoryTrace(FrozenModel):
    task: ShoppingTask
    seed: int
    initial_state: AgentState
    actions: list[ToolCallAction]
    steps: list[StepResult]
    final_state: AgentState
    raw_reward: float
    fallback_local_ids: list[str] = Field(default_factory=list)
    fallback_coupon_id: str | None = None


class ReplayReport(FrozenModel):
    matched: bool
    mismatches: list[str]

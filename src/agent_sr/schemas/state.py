from typing import Any, Literal

from pydantic import BaseModel, Field

from .catalog import FrozenModel, HardConstraints

RESERVED_PREF_KEYS: frozenset[str] = frozenset(
    {"split", "_split", "dataset_version", "base_task_id", "infeasibility_certificate"}
)


def public_soft_preferences(prefs: dict[str, Any] | None) -> dict[str, Any]:
    return {k: v for k, v in (prefs or {}).items() if k not in RESERVED_PREF_KEYS}


class ShoppingTask(FrozenModel):
    request_id: str
    query: str
    request_timestamp: int
    user_id: str | None = None
    user_history_summary: list[str] = Field(default_factory=list)
    hard_constraints: HardConstraints
    soft_preferences: dict[str, Any] = Field(default_factory=dict)
    history_timestamps: list[int] = Field(default_factory=list)
    max_steps: int = Field(default=12, ge=1)
    max_tool_calls: int = Field(default=8, ge=0)
    max_total_tokens: int = Field(default=640, ge=0)
    deadline_ms: int = Field(default=5000, ge=0)
    max_stall_rounds: int = Field(default=2, ge=1)

    def public_task_json(self) -> str:
        return self.model_copy(
            update={"soft_preferences": public_soft_preferences(self.soft_preferences)}
        ).model_dump_json(exclude={"request_id"})


class AgentState(BaseModel):
    request_id: str
    query: str
    request_timestamp: int
    user_id: str | None = None
    user_history_summary: list[str] = Field(default_factory=list)
    hard_constraints: HardConstraints = Field(frozen=True)
    soft_preferences: dict[str, Any] = Field(default_factory=dict)
    candidate_pool: dict[str, dict[str, Any]] = Field(default_factory=dict)  # "C01" -> item fact dict
    sku_to_local_id: dict[str, str] = Field(default_factory=dict)
    retrieval_scores: dict[str, dict[str, float]] = Field(default_factory=dict)
    selected_local_ids: list[str] = Field(default_factory=list)
    applied_coupon_id: str | None = None
    violations: list[dict[str, Any]] = Field(default_factory=list)
    completed_subtasks: list[str] = Field(default_factory=list)
    active_role: Literal["planner", "retrieval", "ranking"] = "planner"
    step: int = 0
    tool_calls_used: int = 0
    tokens_used: int = 0
    proxy_latency_ms: float = 0.0
    remaining_calls: int = 8
    remaining_tokens: int = 640
    deadline_ms: int = 5000
    catalog_version: str = "v1"
    index_version: str = "v1"
    replay_seed: int = 42
    terminated: bool = False
    termination_reason: str | None = None
    abstained: bool = False

    stall_rounds: int = 0
    last_observation: dict[str, Any] = Field(default_factory=dict)

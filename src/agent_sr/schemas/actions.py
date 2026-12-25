from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .catalog import FrozenModel


class Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_min_length=1)


class Recall(Arguments):
    top_k: int = Field(default=10, ge=1)


class Search(Recall):
    query: str


class Filter(Recall):
    category: str | None = None
    max_price_cents: int | None = Field(default=None, ge=0)
    attributes: dict[str, Any] = Field(default_factory=dict)


class GetItems(Arguments):
    sku_ids: list[str] = Field(min_length=1)


class Candidates(Arguments):
    local_ids: list[str] = Field(min_length=1)


class Solve(Arguments):
    local_ids: list[str] | None = None


class Slate(Candidates):
    coupon_id: str | None = None
    claimed_attributes: dict[str, dict[str, Any]] = Field(default_factory=dict)


class Stop(Slate):
    local_ids: list[str] = Field(default_factory=list)
    abstain: bool = False

    @model_validator(mode="after")
    def exclusive(self):
        if (
            self.abstain == bool(self.local_ids)
            or self.abstain
            and (self.coupon_id or self.claimed_attributes)
        ):
            raise ValueError("submit a slate or abstain")
        return self


class Delegate(Arguments):
    role: Literal["retrieval", "ranking"]


class Clarify(Arguments):
    question: str


CONTRACTS = {
    "lexical_search": Search,
    "dense_search": Search,
    "cf_recall": Recall,
    "filter_catalog": Filter,
    "get_items": GetItems,
    "score_candidates": Candidates,
    "rank_candidates": Candidates,
    "solve_bundle": Solve,
    "verify_slate": Slate,
    "delegate": Delegate,
    "clarify": Clarify,
    "stop": Stop,
}
LATENCY_MS = {
    "lexical_search": 12,
    "dense_search": 18,
    "cf_recall": 15,
    "filter_catalog": 4,
    "get_items": 5,
    "score_candidates": 25,
    "rank_candidates": 8,
    "solve_bundle": 20,
    "verify_slate": 5,
}


class ToolCallAction(FrozenModel):
    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    tokens: int = Field(default=1, strict=True, ge=0)

    def validated_args(self):
        if self.tool not in CONTRACTS:
            raise ValueError("unknown action")
        return CONTRACTS[self.tool].model_validate(self.arguments)

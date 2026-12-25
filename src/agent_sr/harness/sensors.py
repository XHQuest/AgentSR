from typing import Any

from ..environment.bundle_solver import applies, eligible
from ..schemas import AgentState, CatalogItem, ToolCallAction, VerificationResult
from ..schemas.actions import LATENCY_MS
from .guides import ROLE_TOOLS


class LeakageDetector:
    def check_leakage(
        self,
        task_timestamp: int,
        history_timestamps: list[int],
        observation_payload: dict[str, Any],
    ) -> list[str]:
        issues = set()
        if any(t > task_timestamp for t in history_timestamps):
            issues.add("FUTURE_HISTORY")

        def visit(value):
            if isinstance(value, dict):
                for key, child in value.items():
                    name = key.lower()
                    if "esci" in name or name in {
                        "label",
                        "labels",
                        "relevance_label",
                        "ground_truth",
                    }:
                        issues.add("HIDDEN_LABEL")
                    if (
                        name.endswith("timestamp")
                        and isinstance(child, (int, float))
                        and child > task_timestamp
                    ):
                        issues.add("FUTURE_OBSERVATION")
                    visit(child)
            elif isinstance(value, (list, tuple)):
                for child in value:
                    visit(child)

        visit(observation_payload)
        return sorted(issues)


class DeterministicHarness(LeakageDetector):
    """Check format, role, resource limits, immutability, grounding, feasibility and leakage."""

    def __init__(self, constraints=None, *, env_version="v1"):
        self.env_version = env_version
        self.baseline = constraints.model_dump() if constraints is not None else None

    def validate_action(self, state: AgentState, action: ToolCallAction) -> list[dict[str, Any]]:
        errors = []
        if (
            self.baseline is not None
            and state.hard_constraints.model_dump() != self.baseline
            or "hard_constraints" in action.arguments
        ):
            errors.append({"code": "CONSTRAINT_TAMPERING"})
        try:
            args = action.validated_args()
        except ValueError:
            return errors + [{"code": "INVALID_FORMAT"}]
        if action.tool not in ROLE_TOOLS[state.active_role]:
            errors.append({"code": "WRONG_ROLE"})
        if (
            state.terminated
            or action.tokens > state.remaining_tokens
            or (self.env_version == "v2" and state.remaining_calls == 0 and action.tool != "stop")
            or action.tool in LATENCY_MS
            and state.remaining_calls <= 0
            or state.proxy_latency_ms + LATENCY_MS.get(action.tool, 0) > state.deadline_ms
        ):
            errors.append({"code": "BUDGET_EXHAUSTED"})
        for key in getattr(args, "local_ids", None) or []:
            if key not in state.candidate_pool:
                errors.append({"code": "HALLUCINATED_SKU", "local_id": key})
        return errors

    def verify_slate(
        self,
        state: AgentState,
        local_ids: list[str],
        coupon_id: str | None = None,
        claimed_attributes: dict[str, dict[str, Any]] | None = None,
    ) -> VerificationResult:
        h = state.hard_constraints
        errors = []
        items = []
        if self.baseline is not None and h.model_dump() != self.baseline:
            errors.append({"code": "CONSTRAINT_TAMPERING"})
        if len(local_ids) != h.target_slate_size:
            errors.append({"code": "WRONG_SIZE", "required": h.target_slate_size})
        for key in local_ids:
            fact = state.candidate_pool.get(key)
            if not fact:
                errors.append({"code": "HALLUCINATED_SKU", "local_id": key})
                continue
            try:
                item = CatalogItem.model_validate(fact)
            except ValueError:
                errors.append({"code": "INVALID_EVIDENCE", "local_id": key})
                continue
            if item.snapshot_version != state.catalog_version or (
                state.sku_to_local_id and state.sku_to_local_id.get(item.sku_id) != key
            ):
                errors.append({"code": "INVALID_EVIDENCE", "local_id": key})
            if not eligible(item, h):
                errors.append({"code": "INELIGIBLE_ITEM", "local_id": key})
            items.append(item)
        for key, claims in (claimed_attributes or {}).items():
            fact = state.candidate_pool.get(key, {})
            evidence = {**fact.get("attributes", {}), **fact}
            if key not in local_ids or any(
                k not in evidence or evidence[k] != v for k, v in claims.items()
            ):
                errors.append({"code": "UNSUPPORTED_CLAIM", "local_id": key})
        if len({i.sku_id for i in items}) < len(items):
            errors.append({"code": "DUPLICATE_SKU"})
        if len({i.parent_asin for i in items}) < len(items):
            errors.append({"code": "DUPLICATE_VARIANT"})
        for cat in sorted(set(h.required_categories) - {i.category for i in items}):
            errors.append({"code": "MISSING_CATEGORY", "category": cat})
        subtotal = sum(i.price_cents for i in items)
        discount = 0
        if coupon_id is not None:
            coupon = next((c for c in h.coupons if c.coupon_id == coupon_id), None)
            spend = sum(i.price_cents for i in items if coupon and applies(i, coupon))
            if coupon is None or spend < coupon.min_spend_cents:
                errors.append({"code": "INVALID_COUPON"})
            else:
                discount = min(spend, coupon.discount_cents)
        total = subtotal - discount
        if h.max_budget_cents is not None and total > h.max_budget_cents:
            errors.append({"code": "OVER_BUDGET", "excess_cents": total - h.max_budget_cents})
        return VerificationResult(
            valid=not errors,
            violations=errors,
            subtotal_cents=subtotal,
            discount_cents=discount,
            final_price_cents=total,
        )

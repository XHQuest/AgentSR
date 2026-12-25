import math
from collections import defaultdict

from ortools.sat.python import cp_model
from pydantic import BaseModel, Field

from ..schemas import CatalogItem, HardConstraints


class BundleSolution(BaseModel):
    feasible: bool
    selected_sku_ids: list[str] = Field(default_factory=list)
    applied_coupon_id: str | None = None
    subtotal_cents: int = 0
    discount_cents: int = 0
    final_price_cents: int = 0
    status: str = "UNKNOWN"


def eligible(item: CatalogItem, constraints: HardConstraints) -> bool:
    if not constraints.required_attributes and not constraints.excluded_attributes:
        return item.availability
    attrs = {**item.attributes, "brand": item.brand}
    return (
        item.availability
        and all(
            k in attrs and str(attrs[k]) in values
            for k, values in constraints.required_attributes.items()
        )
        and not any(
            k in attrs and str(attrs[k]) in values
            for k, values in constraints.excluded_attributes.items()
        )
    )


def applies(item, coupon):
    return not coupon.applicable_categories or item.category in coupon.applicable_categories


def solve_exact_bundle(
    items: list[CatalogItem],
    constraints: HardConstraints,
    item_scores: dict[str, float] | None = None,
    time_limit_s: float = 1.0,
) -> BundleSolution:
    categories = set(constraints.required_categories)
    size = constraints.target_slate_size
    budget = constraints.max_budget_cents
    ceiling = (
        None
        if budget is None
        else budget + max((c.discount_cents for c in constraints.coupons), default=0)
    )
    domain = {i.sku_id: i for i in items if eligible(i, constraints)}
    candidates = [
        i
        for i in domain.values()
        if (len(categories) != size or i.category in categories)
        and (ceiling is None or i.price_cents <= ceiling)
    ]
    if item_scores is None:
        # When independent category minima form a valid slate, their sum
        # bounds the optimum. A coupon cannot beat it if even the minimum
        # qualifying spend minus the discount already exceeds that sum.
        sensitive = constraints.coupons
        if sensitive and len(categories) == size:
            cheapest = {}
            for item in candidates:
                prior = cheapest.get(item.category)
                if prior is None or item.price_cents < prior.price_cents:
                    cheapest[item.category] = item
            if len({i.parent_asin for i in cheapest.values()}) == size:
                bound = sum(i.price_cents for i in cheapest.values())
                sensitive = tuple(c for c in sensitive if c.min_spend_cents - c.discount_cents < bound)
        groups = defaultdict(list)
        # Applicability depends only on category. Below a spend threshold,
        # a cheaper substitution can lose the coupon, so preserve each price.
        thresholds = {}
        for item in candidates:
            cat = item.category
            if cat not in thresholds:
                thresholds[cat] = max(
                    (c.min_spend_cents for c in sensitive if applies(item, c)), default=0
                )
            groups[cat, min(item.price_cents, thresholds[cat])].append(item)
        candidates = []
        for group in groups.values():
            parents = set()
            for item in sorted(group, key=lambda i: (i.price_cents, i.sku_id)):
                if item.parent_asin not in parents:
                    candidates.append(item)
                    parents.add(item.parent_asin)
                    if len(parents) == size:
                        break
    items = sorted(candidates, key=lambda i: i.sku_id)
    model = cp_model.CpModel()
    picks = [model.new_bool_var(i.sku_id) for i in items]
    pairs = list(zip(items, picks, strict=False))
    model.add(sum(picks) == constraints.target_slate_size)
    variants = defaultdict(list)
    for i, x in pairs:
        variants[i.parent_asin].append(x)
    for group in variants.values():
        model.add_at_most_one(group)
    for cat in sorted(set(constraints.required_categories)):
        model.add(sum(x for i, x in pairs if i.category == cat) >= 1)

    subtotal = sum(i.price_cents * x for i, x in pairs)
    coupons, discounts = [], []
    for c in constraints.coupons:
        use = model.new_bool_var(c.coupon_id)
        spend = sum(i.price_cents * x for i, x in pairs if applies(i, c))
        model.add(spend >= c.min_spend_cents).only_enforce_if(use)
        discount = model.new_int_var(0, c.discount_cents, "")
        model.add_min_equality(discount, [spend, c.discount_cents * use])
        coupons.append(use)
        discounts.append(discount)
    model.add_at_most_one(coupons)
    final = subtotal - sum(discounts)
    if constraints.max_budget_cents is not None:
        model.add(final <= constraints.max_budget_cents)
    utilities = []
    if item_scores is not None:
        for item in items:
            score = float(item_scores.get(item.sku_id, 0.0))
            if not math.isfinite(score):
                raise ValueError("nonfinite item utility")
            utilities.append(max(0, round(score * 10_000)))
    if any(utilities):
        scale = sum(sorted((i.price_cents for i in items), reverse=True)[:size]) + 1
        model.maximize(sum(u * scale * x for u, x in zip(utilities, picks, strict=True)) - final)
    else:
        model.minimize(final)
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.max_time_in_seconds = time_limit_s
    status = solver.solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return BundleSolution(feasible=False, status=solver.status_name(status))
    return BundleSolution(
        feasible=True,
        status=solver.status_name(status),
        selected_sku_ids=[i.sku_id for i, x in pairs if solver.value(x)],
        applied_coupon_id=next(
            (
                c.coupon_id
                for c, x in zip(constraints.coupons, coupons, strict=False)
                if solver.value(x)
            ),
            None,
        ),
        subtotal_cents=solver.value(subtotal),
        discount_cents=solver.value(sum(discounts)),
        final_price_cents=solver.value(final),
    )


def globally_infeasible(
    catalog: list[CatalogItem], constraints: HardConstraints, time_limit_s: float = 1.0
) -> bool:
    """A timeout or invalid model is never a proof of infeasibility."""
    return solve_exact_bundle(catalog, constraints, time_limit_s=time_limit_s).status == "INFEASIBLE"

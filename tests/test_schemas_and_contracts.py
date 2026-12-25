import pytest
from pydantic import ValidationError

from agent_sr.schemas import (
    CatalogItem,
    CouponRule,
    HardConstraints,
    ShoppingTask,
    ToolCallAction,
)


def item(sku="a", price=100, category="cup", **kwargs):
    return CatalogItem(
        sku_id=sku,
        title=category,
        category=category,
        price_cents=price,
        parent_asin=kwargs.pop("parent_asin", sku),
        evidence_id="e" + sku,
        snapshot_version="v1",
        **kwargs,
    )


def task(**kwargs):
    return ShoppingTask(
        request_id="r",
        query="cup",
        request_timestamp=10,
        hard_constraints=kwargs.pop("hard_constraints", HardConstraints()),
        **kwargs,
    )


@pytest.mark.parametrize("price", [1.0, 1.2, -1, "1", True])
def test_strict_cents(price):
    with pytest.raises(ValidationError):
        item(price=price)
    with pytest.raises(ValidationError):
        HardConstraints(max_budget_cents=price)
    with pytest.raises(ValidationError):
        CouponRule(coupon_id="x", min_spend_cents=0, discount_cents=price)


def test_nested_constraints_frozen():
    h = HardConstraints(coupons=[dict(coupon_id="x", min_spend_cents=10, discount_cents=5)])
    with pytest.raises(ValidationError):
        h.target_slate_size = 2
    with pytest.raises(TypeError):
        h.required_attributes["new"] = ("x",)
    with pytest.raises(TypeError):
        h.coupons[0].applicable_categories.append("cup")
    assert HardConstraints.model_validate_json(h.model_dump_json()) == h


@pytest.mark.parametrize(
    "tool,arguments",
    [
        ("lexical_search", {"query": "cup"}),
        ("dense_search", {"query": "cup"}),
        ("cf_recall", {}),
        ("filter_catalog", {"max_price_cents": 1}),
        ("get_items", {"sku_ids": ["a"]}),
        ("score_candidates", {"local_ids": ["C01"]}),
        ("solve_bundle", {}),
        ("verify_slate", {"local_ids": ["C01"]}),
        ("delegate", {"role": "ranking"}),
        ("clarify", {"question": "size?"}),
        ("stop", {"abstain": True}),
        ("stop", {"local_ids": ["C01"]}),
    ],
)
def test_contracts(tool, arguments):
    assert ToolCallAction(tool=tool, arguments=arguments).validated_args()
    with pytest.raises(ValidationError):
        ToolCallAction(tool=tool, arguments={**arguments, "extra": 1}).validated_args()


@pytest.mark.parametrize(
    "tool,args",
    [
        ("stop", {}),
        ("stop", dict(local_ids=["C01"], abstain=True)),
        ("lexical_search", dict(query="cup", top_k=0)),
        ("filter_catalog", dict(max_price_cents=1.0)),
        ("delegate", dict(role="other")),
        ("unknown", {}),
    ],
)
def test_reject_malformed(tool, args):
    with pytest.raises(ValueError):
        ToolCallAction(tool=tool, arguments=args).validated_args()

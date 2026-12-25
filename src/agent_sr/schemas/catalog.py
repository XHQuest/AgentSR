from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator

Cents = Annotated[int, Field(strict=True, ge=0)]


class FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class _Immutable:
    def _deny(self, *args, **kwargs):
        raise TypeError("immutable constraint")

    __setitem__ = __delitem__ = clear = pop = _deny

    def __deepcopy__(self, memo):
        return self


class _Attributes(_Immutable, dict):
    update = setdefault = popitem = __ior__ = _Immutable._deny


class _Categories(_Immutable, list):
    append = extend = insert = remove = reverse = sort = __iadd__ = __imul__ = _Immutable._deny


class CatalogItem(FrozenModel):
    sku_id: str = Field(min_length=1)
    parent_asin: str
    title: str
    description: str = ""
    category: str
    brand: str = ""
    price_cents: Cents
    attributes: dict[str, str | bool | int | float] = Field(
        default_factory=dict, validate_default=True
    )
    availability: bool = True
    popularity: float = 0.0
    evidence_id: str = Field(min_length=1)
    snapshot_version: str

    @field_validator("attributes")
    @classmethod
    def freeze_attributes(cls, value):
        return _Attributes(value)


class CouponRule(FrozenModel):
    coupon_id: str
    min_spend_cents: Cents
    discount_cents: Cents
    applicable_categories: list[str] = Field(
        default_factory=list, validate_default=True
    )  # empty => all

    @field_validator("applicable_categories", mode="after")
    @classmethod
    def freeze_categories(cls, value):
        return _Categories(value)


class HardConstraints(FrozenModel):
    model_config = ConfigDict(frozen=True)
    max_budget_cents: Cents | None = None
    required_categories: tuple[str, ...] = ()
    excluded_attributes: dict[str, tuple[str, ...]] = Field(
        default_factory=dict, validate_default=True
    )
    required_attributes: dict[str, tuple[str, ...]] = Field(
        default_factory=dict, validate_default=True
    )
    target_slate_size: int = Field(default=1, strict=True, ge=1)
    coupons: tuple[CouponRule, ...] = ()

    @field_validator("excluded_attributes", "required_attributes")
    @classmethod
    def freeze_attributes(cls, value):
        return _Attributes(value)

    @field_validator("coupons")
    @classmethod
    def unique_coupons(cls, value):
        if len({c.coupon_id for c in value}) != len(value):
            raise ValueError("duplicate coupon ID")
        return value

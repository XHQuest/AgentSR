import hashlib
import json
import math
import random
from collections import defaultdict

from ..environment.bundle_solver import eligible
from ..schemas import CatalogItem, CouponRule, HardConstraints, ShoppingTask

RATIOS = {"L1": .2, "L2": .2, "L3": .25, "L4": .2, "L5": .15}


def base_task_id(task: ShoppingTask) -> str:
    return task.request_id.rsplit(":", 1)[0]


def _counts(n, weights):
    if n < 0 or any(w < 0 for w in weights) or not math.isclose(sum(weights), 1):
        raise ValueError("expected nonnegative count and ratios summing to one")
    counts = [int(n * w) for w in weights]
    order = sorted(range(len(weights)), key=lambda i: counts[i] - n * weights[i])
    for i in order[:n - sum(counts)]:
        counts[i] += 1
    return counts


class TaskGenerator:
    def __init__(self, catalog_items: list[CatalogItem], seed: int = 42) -> None:
        self.catalog = catalog_items
        self.available = [i for i in catalog_items if i.availability]
        self.seed = seed
        self.hard_negatives = {}
        self.targets = {}

        self.by_category = defaultdict(list)
        self.by_cat_brand = defaultdict(list)
        self.with_attrs = []
        representatives = defaultdict(dict)
        for item in self.available:
            cat = item.category
            self.by_category[cat].append(item)
            self.by_cat_brand[cat, item.brand].append(item)
            if set(item.attributes) - {"brand"}:
                self.with_attrs.append(item)
            if len(representatives[cat]) < 3:
                representatives[cat].setdefault(item.parent_asin, item)
        self.categories = list(self.by_category)
        self.minimum = {c: min(i.price_cents for i in rows)
                        for c, rows in self.by_category.items()}
        self.brands = tuple(sorted({i.brand for i in self.available}))
        # Three distinct parents suffice since at most two are already taken.
        self.reps = {c: list(rows.values()) for c, rows in representatives.items()}
        self.pair = None
        if self.categories:
            first = self.categories[0]
            self.pair = next(((a, b) for c in self.categories[1:]
                              for a in self.reps[first] for b in self.reps[c]
                              if a.parent_asin != b.parent_asin), None)

    def _sample(self, level, rng):
        choices = self.with_attrs if level == "L2" else self.available
        if not choices:
            raise ValueError(f"catalog lacks suitable targets for {level}")
        first = rng.choice(choices)
        target = [first]
        if level in ("L3", "L4"):
            if not self.pair:
                raise ValueError("no distinct category and parent pair")
            for _ in range(rng.randint(1, 2)):
                used = {i.category for i in target}
                parents = {i.parent_asin for i in target}
                start = rng.randrange(len(self.categories))
                for offset in range(min(12, len(self.categories))):
                    cat = self.categories[(start + offset) % len(self.categories)]
                    if cat in used:
                        continue
                    item = rng.choice(self.by_category[cat])
                    if item.parent_asin in parents:
                        item = next((i for i in self.reps[cat]
                                     if i.parent_asin not in parents), None)
                    if item:
                        target.append(item)
                        break
                else:
                    if len(target) == 1:
                        target = list(self.pair)
                    break
        total = sum(i.price_cents for i in target)
        args = dict(required_categories=tuple(sorted(i.category for i in target)),
                    target_slate_size=len(target), max_budget_cents=total)
        if level in ("L1", "L2"):
            facts = {**first.attributes, "brand": first.brand}
            attrs = {"brand": (first.brand,)}
            if level == "L2":
                key = "model" if "model" in facts else rng.choice(sorted(set(facts) - {"brand"}))
                attrs[key] = (str(facts[key]),)
            else:
                key = rng.choice(sorted(facts))
                attrs = {key: (str(facts[key]),)}
            args["required_attributes"] = attrs
        if level == "L4":
            discount = min(total, max(1, total // 10))
            args["coupons"] = (CouponRule(coupon_id="SAVE", min_spend_cents=total,
                                          discount_cents=discount),)
            args["max_budget_cents"] -= discount
            exclusions = [(k, str(v)) for item in rng.sample(self.available, min(12, len(self.available)))
                          for k, v in {**item.attributes, "brand": item.brand}.items()
                          if all(str({**t.attributes, "brand": t.brand}.get(k)) != str(v)
                                 for t in target)]
            if exclusions:
                key, value = rng.choice(exclusions)
            else:
                # A homogeneous snapshot has no observed alternative value.
                key, value = "brand", "unlisted"
                while any(i.brand == value for i in target):
                    value += "_"
            args["excluded_attributes"] = {key: (value,)}
        if level == "L5":
            cheapest = self.minimum[first.category]
            args["max_budget_cents"] = max(0, cheapest - 1)
            if cheapest == 0:
                args["excluded_attributes"] = {"brand": self.brands}
        h = HardConstraints(**args)
        # L1-L4 have a constructive witness (distinct parents, exact spend).
        # L5 is certified by the global category minimum or exclusion of all brands.
        return target, h

    def _negatives(self, target, h):
        """Mine replacement SKUs from the same snapshot, never fabricate evidence."""
        negatives = defaultdict(list)
        for old in target:
            rng = random.Random(f"{self.seed}:{old.sku_id}")
            rows = self.by_category[old.category]
            brand = self.by_cat_brand[old.category, old.brand]
            sample = rng.sample(rows, min(64, len(rows))) + rng.sample(brand, min(16, len(brand)))
            seen = {i.sku_id for i in target}
            for item in sample:
                if item.sku_id in seen:
                    continue
                seen.add(item.sku_id)
                if (item.brand == old.brand and "model" in item.attributes
                        and "model" in old.attributes
                        and item.attributes["model"] != old.attributes["model"]):
                    negatives["same_brand_wrong_model"].append(item.sku_id)
                budget = h.max_budget_cents
                if budget is None or not eligible(item, h):
                    continue
                subtotal = sum(t.price_cents for t in target) - old.price_cents + item.price_cents
                price = subtotal - max((c.discount_cents for c in h.coupons
                                        if subtotal >= c.min_spend_cents), default=0)
                if 101 * budget <= 100 * price <= 105 * budget and budget:
                    negatives["over_budget_1_5_pct"].append(item.sku_id)
                if len(target) > 1 and item.price_cents <= budget < price:
                    negatives["bundle_over_budget"].append(item.sku_id)
        return dict(negatives)

    def generate_dataset(
        self, n_tasks: int = 100, level_ratios: dict[str, float] | None = None,
        split_ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
    ) -> dict[str, list[ShoppingTask]]:
        rng = random.Random(self.seed)
        ratios = RATIOS if level_ratios is None else level_ratios
        if not ratios.keys() <= RATIOS.keys() or len(split_ratios) != 3:
            raise ValueError("invalid levels or splits")
        groups = defaultdict(list)
        self.hard_negatives.clear()
        self.targets.clear()
        for level, count in zip(ratios, _counts(n_tasks, list(ratios.values()))):
            for index in range(0, count, 2):
                target, h = self._sample(level, rng)
                prefs = {"brand": target[0].brand}
                signature = json.dumps([h.model_dump(), prefs], sort_keys=True)
                base = level + ":" + hashlib.sha256(signature.encode()).hexdigest()[:20]
                if base not in groups:
                    self.targets[base] = [i.sku_id for i in target] if level != "L5" else []
                    self.hard_negatives[base] = self._negatives(target, h)
                subject = " and ".join(f"{i.brand} {i.category}".strip() for i in target)
                for key, values in h.required_attributes.items():
                    if key != "brand":
                        subject += f" {key} {values[0]}"
                subject += f" within a budget of ${h.max_budget_cents / 100:.2f}"
                if h.coupons:
                    subject += " after coupon SAVE"
                for key, values in h.excluded_attributes.items():
                    subject += f", excluding {key} {values[0]}" if len(values) == 1 else ""
                for prefix in ("Find", "I need")[:min(2, count - index)]:
                    groups[base].append(ShoppingTask(
                        request_id=f"{base}:{len(groups[base])}", request_timestamp=1,
                        query=f"{prefix} {subject}", hard_constraints=h, soft_preferences=prefs,
                    ))
        splits = {"train": [], "val": [], "test": []}
        goals = dict(zip(splits, _counts(n_tasks, split_ratios)))
        batches = list(groups.values())
        rng.shuffle(batches)
        for batch in sorted(batches, key=len, reverse=True):
            split = max(splits, key=lambda s: goals[s] - len(splits[s]))
            splits[split].extend(batch)
        return splits

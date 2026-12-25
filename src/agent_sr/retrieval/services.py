"""Shared retrieval, feasibility certificates and environment-owned scoring."""

import json
from bisect import bisect_left
from collections import OrderedDict, defaultdict
from heapq import merge
from itertools import chain, islice
from typing import Any

import numpy as np

from ..environment.bundle_solver import eligible, solve_exact_bundle
from ..schemas import CatalogItem, HardConstraints, ShoppingTask
from ..schemas.state import public_soft_preferences
from .catalog import CatalogIndex, document, matches_attrs, tokenize
from .dense_index import TASK, DenseCatalogIndex, encode_texts


class CatalogServices:
    def __init__(
        self,
        catalog: CatalogIndex,
        dense_index: DenseCatalogIndex | None = None,
        query_encoder: Any = None,
        reranker: Any = None,
    ) -> None:
        self.catalog = catalog
        self.items_map = catalog.items
        self.dense_index, self.query_encoder, self.reranker = dense_index, query_encoder, reranker
        self._query_emb_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._infeasible_cache = {}
        self._positions = {
            cat: np.array([catalog.positions[k] for k in rows], dtype=np.int64)
            for cat, rows in [(None, catalog.by_price), *catalog.by_category.items()]
        }
        self._available = np.array([i.availability for i in self.items_map.values()], dtype=bool)

        # Sparse attribute postings use the same string coercion as eligible().
        self._attrs = defaultdict(list)
        self._brands_ci = defaultdict(list)
        for n, item in enumerate(self.items_map.values()):
            for key, value in {**item.attributes, "brand": item.brand}.items():
                self._attrs[key, str(value)].append(n)
            if item.brand:
                self._brands_ci[item.brand.casefold()].append(n)

    def prewarm_queries(self, queries: list[str]) -> int:
        """Batch-encode uncached dense_search queries in a single encoder call."""
        if self.dense_index is None or self.query_encoder is None or not queries:
            return 0
        missing = list(
            dict.fromkeys(q for q in queries if isinstance(q, str) and q and q not in self._query_emb_cache)
        )
        if not missing:
            return 0
        embs = encode_texts(self.query_encoder, missing, task_description=TASK)
        for idx, q in enumerate(missing):
            self._query_emb_cache[q] = embs[idx : idx + 1]
            if len(self._query_emb_cache) > 16384:
                self._query_emb_cache.popitem(last=False)
        return len(missing)

    def _eligible_positions(self, pos, h):
        pos = pos[self._available[pos]]
        for attrs, invert in ((h.required_attributes, False), (h.excluded_attributes, True)):
            for key, values in attrs.items():
                matches = list(chain.from_iterable(self._attrs.get((key, v), ()) for v in values))
                pos = pos[np.isin(pos, matches, invert=invert)]
        return pos

    def dense_search(
        self, query: str, top_k: int = 20, category: str | None = None
    ) -> dict[str, float]:
        if top_k <= 0:
            return {}
        if self.dense_index is None or self.query_encoder is None:
            scores = self.catalog.score_array(query)
            if category is None:
                return self.catalog.search(query, top_k)
            pos = self._positions.get(category, np.empty(0, dtype=int))
            return {
                self.catalog._sku_tuple[n]: float(scores[n]) + 0.1
                for n in self.catalog.top_positions(scores, pos, top_k)
            }
        if query not in self._query_emb_cache:
            self._query_emb_cache[query] = encode_texts(
                self.query_encoder, [query], task_description=TASK
            )
            if len(self._query_emb_cache) > 16384:
                self._query_emb_cache.popitem(last=False)
        self._query_emb_cache.move_to_end(query)
        limit = top_k if category is None else min(len(self.items_map), max(8 * top_k, 200))
        ids, values = self.dense_index.search(self._query_emb_cache[query], top_k=limit)
        hits = (
            (k, float(v))
            for k, v in zip(ids[0], values[0], strict=True)
            if k in self.items_map and (category is None or self.items_map[k].category == category)
        )
        return dict(islice(hits, top_k))

    def structured_filter(
        self,
        query: str,
        category: str | None,
        max_price_cents: int | None,
        attributes: dict[str, Any],
        top_k: int = 25,
        hard_constraints: HardConstraints | None = None,
        *,
        min_price_cents: int = 0,
    ) -> dict[str, float]:
        k = min(max(1, top_k), 30)
        h = hard_constraints
        brand = attributes.get("brand")
        if h and len(h.required_attributes.get("brand", ())) == 1:
            brand = h.required_attributes["brand"][0]
        rows, end = self.catalog.postings(category, max_price_cents, brand)
        start = (
            bisect_left(rows, min_price_cents, hi=end, key=self.catalog._prices_by_sku.get)
            if min_price_cents
            else 0
        )
        if start >= end:
            return {}
        if category is not None and isinstance(brand, str):
            pos = np.fromiter(
                (self.catalog.positions[k] for k in islice(rows, start, end)), dtype=np.int64
            )
        else:
            base_pos = self._positions.get(category)
            if base_pos is None:
                return {}
            pos = base_pos[start:end]
        if h:
            pos = self._eligible_positions(pos, h)
        if attributes:
            for key, value in attributes.items():
                if key == "brand" and isinstance(value, str):
                    matches = self._brands_ci.get(value.casefold(), ())
                else:
                    matches = self._attrs.get((key, str(value)), ())
                pos = pos[np.isin(pos, matches)]
                if not len(pos):
                    return {}
        if not len(pos):
            return {}
        scores = self.catalog.score_array(query)
        best = self.catalog.top_positions(scores, pos, k)
        scale = float(scores[best[0]]) or 1.0
        order = dict.fromkeys(chain(best[: max(0, k - 4)], pos[: min(k, 4)], best))
        return {self.catalog._sku_tuple[n]: float(scores[n]) / scale for n in islice(order, k)}

    def _domain(self, h, *, cheapest_only=False):
        cats = set(h.required_categories)
        if len(cats) != h.target_slate_size:
            yield from self.items_map.values()
            return
        for cat in sorted(cats):
            brands = h.required_attributes.get("brand")
            rows = self.catalog.by_category.get(cat, ())
            if brands:
                postings = [
                    self.catalog.by_cat_brand.get((cat, b), ())
                    for b in sorted({b.casefold() for b in brands})
                ]
                rows = merge(*postings, key=self.catalog._prices_by_sku.get)
            # Without spend thresholds only the cheapest distinct parents can matter.
            parents = set()
            for sku in rows:
                item = self.items_map[sku]
                if eligible(item, h):
                    yield item
                    parents.add(item.parent_asin)
                    if (cheapest_only or not h.coupons) and len(parents) >= h.target_slate_size:
                        break

    def is_globally_infeasible(self, constraints: HardConstraints) -> bool:
        h = constraints
        key = json.dumps(h.model_dump(mode="json"), sort_keys=True)
        if key not in self._infeasible_cache:
            cats = set(h.required_categories)
            impossible = (
                h.max_budget_cents is not None
                and not h.coupons
                and len(cats) == h.target_slate_size
                and sum(self.catalog.min_price_by_category.get(c, 10**12) for c in cats)
                > h.max_budget_cents
            )
            if not impossible and h.coupons and len(cats) == h.target_slate_size:
                witness = solve_exact_bundle(list(self._domain(h, cheapest_only=True)), h)
                if witness.feasible:
                    self._infeasible_cache[key] = False
                    return False
            if not impossible:
                impossible = solve_exact_bundle(list(self._domain(h)), h).status == "INFEASIBLE"
            self._infeasible_cache[key] = impossible
        return self._infeasible_cache[key]

    def trusted_item_utility(
        self, item: CatalogItem, task: ShoppingTask, retrieval_entry: dict[str, float]
    ) -> float:
        terms = set(tokenize(task.query))
        lexical = len(terms.intersection(document(item))) / max(1, len(terms))
        prefs = public_soft_preferences(task.soft_preferences)
        attrs = {**item.attributes, "brand": item.brand}
        match = sum(attrs.get(k) == v for k, v in prefs.items()) / max(1, len(prefs))
        brand = bool(item.brand) and item.brand.casefold() in task.query.casefold()
        dense = retrieval_entry.get("score_candidates", retrieval_entry.get("dense_search", 0.0))
        rank = retrieval_entry.get("rank_candidates", 0.0)
        return (
            0.45 * lexical
            + 0.30 * min(1.0, max(0.0, dense))
            + 0.25 * match
            + 0.35 * brand
            + 0.20 * min(1.0, max(0.0, rank))
        )

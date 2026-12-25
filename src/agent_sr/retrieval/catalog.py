import json
import re
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path

import bm25s
import numpy as np

from ..schemas import CatalogItem


def tokenize(text):
    return re.findall(r"\w+", text.casefold())


def document(item):
    return tokenize(
        " ".join(
            [
                item.title,
                item.description,
                item.category,
                item.brand,
                *map(str, item.attributes.values()),
            ]
        )
    )


def rrf_fusion(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, sku in enumerate(dict.fromkeys(ranking), 1):
            scores[sku] += 1 / (k + rank)
    return dict(sorted(scores.items(), key=lambda pair: (-pair[1], pair[0])))


class CatalogIndex:
    def __init__(
        self,
        items: list[CatalogItem],
        catalog_version="v1",
        index_version="v1",
        *,
        token_vectors: dict[str, list[float]] | None = None,
        item_neighbors: dict[str, dict[str, float]] | None = None,
        _loaded=None,
    ):
        self.catalog_version = catalog_version
        self.index_version = index_version
        self.items = {i.sku_id: i.model_copy(deep=True) for i in sorted(items, key=lambda i: i.sku_id)}
        if len(self.items) != len(items) or any(i.snapshot_version != catalog_version for i in items):
            raise ValueError("duplicate SKU or catalog version mismatch")
        self._sku_tuple: tuple[str, ...] = tuple(self.items.keys())
        self.positions = {sku: n for n, sku in enumerate(self.items)}
        self._prices_by_sku: dict[str, int] = {k: i.price_cents for k, i in self.items.items()}
        self.by_category: dict[str, list[str]] = defaultdict(list)
        self.by_cat_brand: dict[tuple[str, str], list[str]] = defaultdict(list)
        self.by_price = sorted(self.items, key=self._prices_by_sku.get)
        for sku in self.by_price:
            item = self.items[sku]
            self.by_category[item.category].append(sku)
            self.by_cat_brand[item.category, item.brand.casefold()].append(sku)
        self.min_price_by_category: dict[str, int] = {
            c: self._prices_by_sku[v[0]] for c, v in self.by_category.items()
        }
        self._last_scores = (None, None)
        self.token_vectors = token_vectors or {}
        self.item_neighbors = item_neighbors or {}
        self.index = _loaded
        if items and _loaded is None:
            self.index = bm25s.BM25()
            self.index.index([document(i) or [""] for i in self.items.values()], show_progress=False)

    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        if self.index is not None:
            self.index.save(str(path))
        (path / "catalog.json").write_text(
            json.dumps(
                {
                    "catalog_version": self.catalog_version,
                    "index_version": self.index_version,
                    "token_vectors": self.token_vectors,
                    "item_neighbors": self.item_neighbors,
                    "items": [i.model_dump() for i in self.items.values()],
                }
            )
        )

    @classmethod
    def load(cls, path, catalog_version=None, index_version=None):
        data = json.loads((Path(path) / "catalog.json").read_text())
        for key, expected in (
            ("catalog_version", catalog_version),
            ("index_version", index_version),
        ):
            if expected is not None and expected != data[key]:
                raise ValueError(f"{key} mismatch")
        items = [CatalogItem.model_validate(i) for i in data.pop("items")]
        return cls(items, **data, _loaded=bm25s.BM25.load(str(path)) if items else None)

    def score_array(self, query):
        previous, scores = self._last_scores
        if query != previous:
            tokens = tokenize(query)
            scores = (
                np.asarray(self.index.get_scores(tokens), dtype=np.float64)
                if self.index is not None and tokens
                else np.zeros(len(self.items))
            )
            scores.setflags(write=False)
            self._last_scores = (query, scores)
        return scores

    @staticmethod
    def top_positions(scores, pos, top_k):
        if len(pos) > top_k * 4 and top_k > 0:
            boundary = min(len(pos) - 1, top_k * 2)
            partition = np.argpartition(-scores[pos], boundary)
            cutoff = scores[pos[partition[boundary]]]
            pos = pos[scores[pos] >= cutoff]
        return pos[np.lexsort((pos, -scores[pos]))[:top_k]]

    def search(self, query: str, top_k: int = 10) -> dict[str, float]:
        scores = self.score_array(query)
        pos = np.flatnonzero(scores > 0)
        return {self._sku_tuple[n]: float(scores[n]) for n in self.top_positions(scores, pos, top_k)}

    def postings(self, category=None, ceiling=None, brand=None):
        rows = self.by_price if category is None else self.by_category.get(category, [])
        if category is not None and isinstance(brand, str):
            rows = self.by_cat_brand.get((category, brand.casefold()), [])
        end = len(rows) if ceiling is None else bisect_right(rows, ceiling, key=self._prices_by_sku.get)
        return rows, end

    def recall(self, tool, args, history):
        if tool == "lexical_search":
            return self.search(args.query, args.top_k)
        if tool == "get_items":
            return {sku: 1.0 for sku in args.sku_ids if sku in self.items}
        if tool == "filter_catalog":
            rows, end = self.postings(args.category, args.max_price_cents, args.attributes.get("brand"))
            matches = (sku for sku in rows[:end] if matches_attrs(self.items[sku], args.attributes))
            return dict.fromkeys(sorted(matches)[: args.top_k], 1.0)
        if tool == "dense_search" and self.token_vectors:
            query = self._embedding(tokenize(args.query))
            if query is None:
                return {}
            scores = {}
            for sku, item in self.items.items():
                vector = self._embedding(document(item))
                if vector is not None:
                    scores[sku] = float(query @ vector)
        elif tool == "cf_recall" and self.item_neighbors:
            scores = defaultdict(float)
            for seed in history:
                for sku, weight in self.item_neighbors.get(seed, {}).items():
                    if sku in self.items and sku not in history:
                        scores[sku] += weight
        else:
            # Deterministic cold-start proxies when no offline features are supplied.
            text = args.query if tool == "dense_search" else " ".join(history)
            query = set(tokenize(text))
            scores = {}
            for sku, item in self.items.items():
                terms = set(document(item))
                similarity = len(query & terms) / max(1, len(query | terms))
                if tool == "cf_recall":
                    similarity += item.popularity
                if similarity > 0:
                    scores[sku] = similarity
        return dict(sorted(scores.items(), key=lambda p: (-p[1], p[0]))[: args.top_k])

    def _embedding(self, terms):
        vectors = [self.token_vectors[t] for t in terms if t in self.token_vectors]
        if not vectors:
            return None
        vector = np.mean(vectors, axis=0)
        return vector / max(float(np.linalg.norm(vector)), 1e-8)


def matches_attrs(item, attributes):
    attrs = {**item.attributes, "brand": item.brand}
    return all(attrs.get(k) == v for k, v in attributes.items())

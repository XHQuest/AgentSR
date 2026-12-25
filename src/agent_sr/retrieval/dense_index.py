"""Qwen embeddings and a flat cosine index with a portable FP16 snapshot."""
import hashlib
import json
import logging
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from ..schemas import CatalogItem

MODEL = "Qwen/Qwen3-Embedding-0.6B"
TASK = "Given a shopping query, retrieve products that satisfy the request"


def resolve_device(device):
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def precision(device):
    if torch.device(device).type == "cpu":
        return torch.float32
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def autocast(device):
    dtype = precision(device)
    return nullcontext() if dtype == torch.float32 else torch.autocast("cuda", dtype)


def last_token_pool(last_hidden_states, attention_mask):
    last = attention_mask.shape[1] - 1 - attention_mask.long().flip(1).argmax(1)
    return last_hidden_states[torch.arange(len(last), device=last.device), last]


class QwenEncoder:
    def __init__(self, model_name=MODEL, device="auto", max_length=128):
        # Lazy imports let huggingface_hub honor HF_ENDPOINT before first use.
        from transformers import AutoModel, AutoTokenizer

        self.device = resolve_device(device)
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
        self.model = AutoModel.from_pretrained(
            model_name, torch_dtype=precision(self.device)
        ).to(self.device).eval()

    @torch.inference_mode()
    def encode(self, texts):
        batch = self.tokenizer(texts, padding=True, truncation=True,
                               max_length=self.max_length, return_tensors="pt").to(self.device)
        with autocast(self.device):
            hidden = self.model(**batch, use_cache=False).last_hidden_state
        emb = last_token_pool(hidden, batch.attention_mask)
        return F.normalize(emb.float(), p=2, dim=-1).cpu().numpy()


def normalize(values):
    a = np.asarray(values, dtype=np.float32)
    if a.ndim != 2 or not np.isfinite(a).all():
        raise ValueError("expected a finite embedding matrix")
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)


def encode_texts(encoder, texts, batch_size=128, task_description=None):
    encode = getattr(encoder, "encode", encoder)
    result = None
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        if task_description:
            batch = [f"Instruct: {task_description}\nQuery: {q}" for q in batch]
        vectors = normalize(encode(batch))
        if len(vectors) != len(batch):
            raise ValueError("encoder returned wrong batch size")
        if result is None:
            result = np.empty((len(texts), vectors.shape[1]), dtype=np.float32)
        result[start:start + len(batch)] = vectors
        if start % (100 * batch_size) == 0:
            logging.info("Encoded %d/%d", start + len(batch), len(texts))
    if result is None:
        raise ValueError("expected nonempty texts and positive batch size")
    return result


def item_text(item):
    return " ".join(filter(None, [item.title, item.brand, item.category,
                                  *map(str, item.attributes.values()), item.description]))


def _digest(ids, model, vectors):
    digest = hashlib.sha256(json.dumps([ids, model, vectors.shape]).encode())
    digest.update(np.ascontiguousarray(vectors, dtype="<f2"))
    return digest.hexdigest()


class DenseCatalogIndex:
    def __init__(self, sku_ids: list[str], embeddings: np.ndarray, model_name: str,
                 index_version: str) -> None:
        if len(set(sku_ids)) != len(sku_ids) or len(sku_ids) != len(embeddings):
            raise ValueError("expected one vector per unique SKU")
        self.sku_ids = sku_ids
        self.model_name = model_name
        self.index_version = index_version
        self._snapshot = np.asarray(embeddings, dtype=np.float16)
        self.embeddings = normalize(self._snapshot)
        self._index = None

    @property
    def index(self):
        if self._index is None:
            try:
                import faiss
            except ImportError:
                return None
            self._index = faiss.IndexFlatIP(self.embeddings.shape[1])
            self._index.add(self.embeddings)
        return self._index

    @classmethod
    def build_from_items(cls, items: list[CatalogItem], model_name: str = MODEL,
                         batch_size: int = 256, device: str = "auto",
                         encoder: Any = None) -> "DenseCatalogIndex":
        if encoder is None:
            encoder = QwenEncoder(model_name, device)
        ids = [i.sku_id for i in items]
        vectors = encode_texts(encoder, [item_text(i) for i in items], batch_size)
        return cls(ids, vectors, model_name, _digest(ids, model_name, vectors))

    def search(self, query_embeddings: np.ndarray, top_k: int = 50
               ) -> tuple[list[list[str]], list[list[float]]]:
        queries = normalize(np.atleast_2d(query_embeddings))
        k = min(max(top_k, 0), len(self.sku_ids))
        if self.index is not None and k:
            scores, indices = self.index.search(queries, k)
        else:
            values = queries @ self.embeddings.T
            indices = np.argsort(-values, kind="stable")[:, :k]
            scores = np.take_along_axis(values, indices, axis=1)
        return [[self.sku_ids[i] for i in row] for row in indices], scores.tolist()

    def save(self, directory: str | Path) -> Path:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        np.save(path / "embeddings.npy", self._snapshot)
        (path / "sku_ids.json").write_text(json.dumps(self.sku_ids))
        meta = dict(model_name=self.model_name, index_version=self.index_version,
                    sha256=_digest(self.sku_ids, self.model_name, self._snapshot))
        if self.index is not None:
            import faiss
            faiss.write_index(self.index, str(path / "faiss.index"))
            meta["faiss_sha256"] = _file_hash(path / "faiss.index")
        (path / "meta.json").write_text(json.dumps(meta))
        return path

    @classmethod
    def load(cls, directory: str | Path) -> "DenseCatalogIndex":
        path = Path(directory)
        meta = json.loads((path / "meta.json").read_text())
        ids = json.loads((path / "sku_ids.json").read_text())
        vectors = np.load(path / "embeddings.npy")
        if _digest(ids, meta["model_name"], vectors) != meta["sha256"]:
            raise ValueError("dense index hash mismatch")
        obj = cls(ids, vectors, meta["model_name"], meta["index_version"])
        if "faiss_sha256" in meta:
            try:
                import faiss
            except ImportError:
                return obj
            if _file_hash(path / "faiss.index") != meta["faiss_sha256"]:
                raise ValueError("FAISS hash mismatch")
            obj._index = faiss.read_index(str(path / "faiss.index"))
        return obj


def _file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

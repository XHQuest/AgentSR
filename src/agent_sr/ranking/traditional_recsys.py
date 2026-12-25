"""Train-only implicit feedback baselines. Item IDs are one-based, zero is padding."""
import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
from scipy import sparse
from torch import nn
from torch.nn import functional as F

from ..evaluation.metrics import ndcg_at_k, recall_at_k
from ..retrieval.dense_index import resolve_device


class TrainHistories:
    """Compact, chronologically ordered rows shared by all four rankers."""

    def __init__(self, train: pl.DataFrame):
        rows = train.select("user_id", "parent_asin", "timestamp").sort(
            "user_id", "timestamp", "parent_asin"
        )
        self.users = rows["user_id"].unique(maintain_order=True)
        self.items = rows["parent_asin"].unique().sort().to_list()
        self.vocab = {sku: i for i, sku in enumerate(self.items, 1)}
        self.ids = rows["parent_asin"].rank("dense").to_numpy().astype(np.int32)
        self.offsets = np.r_[0, rows["user_id"].rle().struct.field("len").to_numpy().cumsum()]
        self.offsets = self.offsets.astype(np.int64)
        counts = np.bincount(self.ids)
        self.popularity = {sku: int(counts[i]) for sku, i in self.vocab.items()}
        self.order = np.argsort(-counts[1:], kind="stable") + 1
        self.matrix = sparse.csr_matrix(
            (np.ones(len(self.ids), np.float32), self.ids - 1, self.offsets.copy()),
            shape=(len(self.users), len(self.items)),
        )
        self.matrix.sum_duplicates()
        self.matrix.data.fill(1)

    def lookup(self, users):
        positions = self.users.search_sorted(pl.Series(users)).to_numpy()
        return {u: int(i) if i < len(self.users) and self.users[int(i)] == u else -1
                for u, i in zip(users, positions)}

    def history(self, idx):
        if idx < 0:
            return self.ids[:0]
        return self.ids[self.offsets[idx]:self.offsets[idx + 1]]

    def sequences(self, indices, length, device):
        ends = self.offsets[indices + 1]
        starts = np.maximum(self.offsets[indices], ends - length)
        pos = starts[:, None] + np.arange(length)
        values = np.where(pos < ends[:, None], self.ids[pos.clip(max=len(self.ids)-1)], 0)
        return torch.as_tensor(values, dtype=torch.long, device=device)


class PopularityBaseline:
    def fit(self, train):
        self.data = train if isinstance(train, TrainHistories) else TrainHistories(train)
        return self

    def candidates(self, history):
        return self.data.order

    def recommend(self, users, top_k=20):
        result = {}
        for user, idx in self.data.lookup(users).items():
            history = self.data.history(idx)
            seen = set(history)
            result[user] = []
            for item in self.candidates(history):
                if item not in seen:
                    result[user].append(self.data.items[item - 1])
                    seen.add(item)
                    if len(result[user]) == top_k:
                        break
        return result


class ItemCFBaseline(PopularityBaseline):
    def __init__(self, top_k=100):
        self.top_k = top_k

    def fit(self, train):
        super().fit(train)
        matrix = self.data.matrix
        norms = np.sqrt(np.asarray(matrix.sum(axis=0)).ravel())
        x = matrix.multiply(1 / norms).tocsr()
        xt = x.T.tocsr()
        # Bound intermediate products by block size, retain only K entries per row.
        n = x.shape[1]
        ids = np.empty(n * self.top_k, np.int32)
        weights = np.empty(n * self.top_k, np.float32)
        offsets = [0]
        for start in range(0, n, 256):
            block = xt[start:start + 256] @ x
            for j, (a, b) in enumerate(zip(block.indptr, block.indptr[1:])):
                cols, vals = block.indices[a:b], block.data[a:b]
                vals[cols == start + j] = 0
                keep = np.flatnonzero(vals > 0)
                if len(keep) > self.top_k:
                    threshold = np.partition(vals[keep], -self.top_k)[-self.top_k]
                    higher = keep[vals[keep] > threshold]
                    tied = keep[vals[keep] == threshold]
                    slots = self.top_k - len(higher)
                    keep = np.r_[higher, tied[np.argsort(cols[tied])[:slots]]]
                end = offsets[-1] + len(keep)
                ids[offsets[-1]:end] = cols[keep]
                weights[offsets[-1]:end] = vals[keep]
                offsets.append(end)
        self.neighbors = sparse.csr_matrix(
            (weights[:offsets[-1]], ids[:offsets[-1]], offsets), shape=(n, n)
        )
        return self

    def candidates(self, history):
        scores = Counter()
        for item in np.unique(history):
            a, b = self.neighbors.indptr[item-1:item+1]
            for col, value in zip(self.neighbors.indices[a:b], self.neighbors.data[a:b]):
                scores[col+1] += value
        yield from sorted(scores, key=lambda i: (-scores[i], i))
        yield from self.data.order


class LightGCNModel(nn.Module):
    def __init__(self, num_users, num_items, embedding_dim=32, n_layers=3):
        super().__init__()
        self.num_users = num_users
        self.n_layers = n_layers
        self.nodes = nn.Embedding(num_users + num_items, embedding_dim)
        nn.init.normal_(self.nodes.weight, std=0.1)

    def forward(self, graph):
        x = total = self.nodes.weight
        for _ in range(self.n_layers):
            x = torch.sparse.mm(graph, x)
            total = total + x
        return (total / (self.n_layers + 1)).split(
            [self.num_users, len(total) - self.num_users]
        )


def normalized_graph(data, device):
    edges = data.matrix.tocoo()
    users = len(data.users)
    u, i = edges.row, edges.col + users
    size = users + len(data.items)
    degrees = np.r_[np.diff(data.matrix.indptr), np.bincount(edges.col)].astype(np.float32)
    weights = 1 / np.sqrt(degrees[u] * degrees[i])
    indices = np.stack([np.r_[u, i], np.r_[i, u]])
    return torch.sparse_coo_tensor(indices, np.tile(weights, 2), (size, size),
                                   device=device).coalesce()


def _negative_items(data, users, rng):
    """Uniform unseen samples. Callers exclude users who have seen the entire catalog."""
    neg = rng.integers(len(data.items), size=len(users))
    pending = np.arange(len(users))
    while len(pending):
        hits = np.asarray(data.matrix[users[pending], neg[pending]]).ravel()
        pending = pending[hits > 0]
        neg[pending] = rng.integers(len(data.items), size=len(pending))
    return neg


def train_lightgcn(train, device="auto", epochs=3, batch_size=65536, embedding_dim=32,
                   n_layers=3, lr=0.01, reg=1e-4, seed=42) -> tuple[LightGCNModel, dict[str, Any]]:
    data = train if isinstance(train, TrainHistories) else TrainHistories(train)
    device = resolve_device(device)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = LightGCNModel(len(data.users), len(data.items), embedding_dim, n_layers).to(device)
    graph = normalized_graph(data, device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, foreach=False)
    edges = data.matrix.tocoo()
    valid = np.flatnonzero(np.diff(data.matrix.indptr)[edges.row] < len(data.items))
    if not len(valid):
        raise ValueError("no unseen negatives for BPR")
    losses = []
    for epoch in range(epochs):
        opt.zero_grad(set_to_none=True)
        users, items = model(graph)
        # Accumulate mini-batch gradients before one full sparse backward per epoch.
        user_grad = torch.zeros_like(users)
        item_grad = torch.zeros_like(items)
        total = torch.zeros((), device=device)
        rng.shuffle(valid)
        for start in range(0, len(valid), batch_size):
            batch = valid[start:start + batch_size]
            uid = edges.row[batch]
            neg = _negative_items(data, uid, rng)
            uid, pos, neg = [torch.as_tensor(x, device=device, dtype=torch.long)
                             for x in (uid, edges.col[batch], neg)]
            u, p, n = [table.detach()[idx].requires_grad_() for table, idx in
                       ((users, uid), (items, pos), (items, neg))]
            loss = F.softplus(-(u * (p - n)).sum(1)).sum()
            loss = (loss + reg * (u.square() + p.square() + n.square()).sum()) / len(valid)
            loss.backward()
            user_grad.index_add_(0, uid, u.grad)
            item_grad.index_add_(0, pos, p.grad)
            item_grad.index_add_(0, neg, n.grad)
            total += loss.detach()
        torch.autograd.backward((users, items), (user_grad, item_grad))
        del user_grad, item_grad, users, items
        opt.step()
        losses.append(total.item())
        logging.info("LightGCN epoch %d BPR %.6f", epoch + 1, losses[-1])
    return model.eval(), {"loss": losses[-1], "losses": losses}


class SASRecModel(nn.Module):
    def __init__(self, num_items, d_model=128, n_heads=2, n_layers=2, max_seq_len=50):
        super().__init__()
        self.config = dict(num_items=num_items, d_model=d_model, n_heads=n_heads,
                           n_layers=n_layers, max_seq_len=max_seq_len)
        self.max_seq_len = max_seq_len
        self.item_embedding = nn.Embedding(num_items + 1, d_model, padding_idx=0)
        self.position = nn.Embedding(max_seq_len, d_model)
        nn.init.normal_(self.item_embedding.weight[1:], std=0.02)
        nn.init.normal_(self.position.weight, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 4*d_model, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.register_buffer("mask", torch.ones(max_seq_len, max_seq_len, dtype=torch.bool).triu(1))

    def forward(self, seq):
        # Right padding is strictly in the future of every supervised position.
        length = seq.shape[1]
        x = self.item_embedding(seq) + self.position(torch.arange(length, device=seq.device))
        return self.encoder(x, mask=self.mask[:length, :length], src_key_padding_mask=seq.eq(0))

    def save(self, directory, item_vocab):
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        torch.save(dict(config=self.config, weights=self.state_dict()), path / "sasrec.pt")
        (path / "item_vocab.json").write_text(json.dumps(item_vocab))

    @classmethod
    def load(cls, directory, device="cpu"):
        path = Path(directory)
        checkpoint = torch.load(path / "sasrec.pt", map_location=device, weights_only=True)
        model = cls(**checkpoint["config"]).to(device)
        model.load_state_dict(checkpoint["weights"])
        return model.eval().requires_grad_(False), json.loads((path / "item_vocab.json").read_text())


def train_sasrec(train, device="auto", epochs=3, batch_size=512, lr=0.001, seed=42,
                 output_dir=None, **config) -> tuple[SASRecModel, dict[str, Any]]:
    data = train if isinstance(train, TrainHistories) else TrainHistories(train)
    device = resolve_device(device)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SASRecModel(len(data.items), **config).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    indices = np.flatnonzero(np.diff(data.offsets) > 1)
    if not len(indices) or len(data.items) < 2:
        raise ValueError("SASRec needs next-item examples and at least two items")
    losses = []
    for epoch in range(epochs):
        rng.shuffle(indices)
        total = torch.zeros((), device=device)
        for start in range(0, len(indices), batch_size):
            batch = indices[start:start + batch_size]
            seq = data.sequences(batch, model.max_seq_len + 1, device)
            valid = seq[:, 1:] != 0
            targets = seq[:, 1:][valid]
            states = model(seq[:, :-1])[valid]
            negatives = torch.randint(1, len(data.items), (len(targets), 16), device=device)
            negatives += (negatives >= targets[:, None]).long()
            choices = torch.cat([targets[:, None], negatives], dim=1)
            logits = torch.bmm(model.item_embedding(choices), states.unsqueeze(2)).squeeze(2)
            loss = F.cross_entropy(logits, torch.zeros_like(targets))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.detach() * len(batch)
        losses.append(total.item() / len(indices))
        logging.info("SASRec epoch %d CE %.6f", epoch + 1, losses[-1])
    model.eval().requires_grad_(False)
    if output_dir is not None:
        model.save(output_dir, data.vocab)
    return model, {"loss": losses[-1], "losses": losses}


@torch.inference_mode()
def recommend_neural(model, data, users, top_k=20, batch_size=256):
    device = next(model.parameters()).device
    lookup = data.lookup(users)
    known = [u for u in users if lookup[u] >= 0]
    fallback = [data.items[i-1] for i in data.order[:top_k]]
    result = {u: fallback for u in users if lookup[u] < 0}
    if isinstance(model, LightGCNModel):
        vectors, items = model(normalized_graph(data, device))
    else:
        items = model.item_embedding.weight[1:]
    for start in range(0, len(known), batch_size):
        batch = known[start:start + batch_size]
        idx = np.array([lookup[u] for u in batch])
        if isinstance(model, SASRecModel):
            seq = data.sequences(idx, model.max_seq_len, device)
            vectors_batch = model(seq)[torch.arange(len(batch), device=device), seq.ne(0).sum(1)-1]
        else:
            vectors_batch = vectors[idx]
        scores = vectors_batch @ items.T
        rows, cols = data.matrix[idx].nonzero()
        scores[rows, cols] = -torch.inf
        values, ids = scores.topk(min(top_k, len(data.items)))
        for user, row, vals in zip(batch, ids.tolist(), values.tolist()):
            result[user] = [data.items[i] for i, v in zip(row, vals) if v > -float("inf")]
    return result


def evaluate_recsys_rankings(predictions: dict[str, list[str]], ground_truth: dict[str, set[str]],
                             item_popularity: dict[str, int], cold_users: set[str]) -> dict[str, float]:
    tail = sorted(item_popularity, key=lambda i: (item_popularity[i], i))
    tail = set(tail[:int(0.8 * len(tail))])
    covered = set()
    hits = ndcg = recall = cold = 0.0
    for user, truth in ground_truth.items():
        ranked = list(dict.fromkeys(predictions.get(user, [])))[:20]
        gains = [int(i in truth) for i in ranked]
        hits += any(gains[:10])
        ndcg += ndcg_at_k(gains, [1] * len(truth))
        r = recall_at_k(ranked, truth, 20)
        recall += r
        if user in cold_users:
            cold += r
        covered.update(tail.intersection(ranked))
    n = max(1, len(ground_truth))
    return {"HR@10": hits/n, "NDCG@10": ndcg/n, "Recall@20": recall/n,
            "Tail Coverage": len(covered)/max(1, len(tail)),
            "Cold-Start Recall@20": cold/max(1, len(cold_users.intersection(ground_truth)))}

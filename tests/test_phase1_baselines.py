import importlib.util
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch

from agent_sr.ranking import fast_path as fast
from agent_sr.ranking import traditional_recsys as rec
from agent_sr.ranking.reranker import QwenReranker
from agent_sr.retrieval import CatalogIndex
from agent_sr.retrieval.dense_index import DenseCatalogIndex, last_token_pool
from agent_sr.schemas import CatalogItem, HardConstraints, ShoppingTask


@pytest.fixture
def items():
    return [CatalogItem(sku_id=sku, parent_asin=sku, title=title, category="Tools",
                        price_cents=price, evidence_id=sku, snapshot_version="v1")
            for sku, title, price in [("a", "red drill", 500), ("b", "blue drill", 100),
                                      ("c", "hammer", 200)]]


def encode(texts):
    return np.array([[3, 0] if "red" in t else [1, 1] if "blue" in t else [0, 2]
                     for t in texts])


def test_dense_round_trip(items, tmp_path):
    index = DenseCatalogIndex.build_from_items(items, batch_size=1, encoder=encode)
    assert index.index_version == DenseCatalogIndex.build_from_items(items, encoder=encode).index_version
    assert len(bytes.fromhex(index.index_version)) == 32
    np.testing.assert_allclose(np.linalg.norm(index.embeddings, axis=1), 1, atol=1e-6)
    queries = np.array([[2, 0], [0, 1]])
    ids, scores = index.search(queries)
    assert ids == [["a", "b", "c"], ["c", "b", "a"]]
    np.testing.assert_allclose(scores[0], [1, 2**-0.5, 0], atol=1e-6)
    index.save(tmp_path)
    if index.index is not None:
        assert (tmp_path / "faiss.index").is_file()
    assert np.load(tmp_path / "embeddings.npy").dtype == np.float16
    restored = DenseCatalogIndex.load(tmp_path)
    assert restored.index_version == index.index_version
    assert restored.search(queries) == (ids, scores)
    (tmp_path / "sku_ids.json").write_text('["b","a","c"]')
    with pytest.raises(ValueError, match="hash"):
        DenseCatalogIndex.load(tmp_path)


def test_pooling_both_padding_sides():
    hidden = torch.arange(6).view(2, 3, 1)
    mask = torch.tensor([[0, 1, 1], [1, 1, 0]])
    assert last_token_pool(hidden, mask).flatten().tolist() == [2, 4]


class Tokenizer:
    def convert_tokens_to_ids(self, label):
        return {"yes": 2, "no": 0}[label]

    def encode(self, text, **kwargs):
        return [4] if "system" in text else [5]

    def __call__(self, texts, **kwargs):
        assert all("<Instruct>:" in t and "<Query>:" in t and "<Document>:" in t for t in texts)
        return {"input_ids": [[int(t.endswith("good"))] for t in texts]}

    def pad(self, batch, **kwargs):
        return {"input_ids": torch.tensor(batch["input_ids"])}


class DummyLM(torch.nn.Module):
    def forward(self, input_ids, **kwargs):
        assert input_ids[:, 0].eq(4).all() and input_ids[:, -1].eq(5).all()
        logits = torch.zeros(len(input_ids), 3, 3)
        logits[:, :, 1] = 100
        logits[:, -1, 2] = input_ids[:, 1] * math.log(3)
        return SimpleNamespace(logits=logits)


def test_reranker():
    model = QwenReranker(device="cpu", batch_size=2, model_bundle=(Tokenizer(), DummyLM()))
    assert model.score_pairs([("q", s) for s in ["good", "bad", "good"]]) == pytest.approx(
        [0.75, 0.5, 0.75]
    )


@pytest.fixture
def train():
    return pl.DataFrame(dict(user_id=list("aabbccdd"), parent_asin=list("baacbcdc"),
                             timestamp=[2, 1, 1, 2, 1, 2, 1, 2]))


def test_popularity_and_cf(train):
    data = rec.TrainHistories(train)
    assert data.history(0).tolist() == [1, 2]
    assert rec.PopularityBaseline().fit(data).recommend(["new", "a"]) == {
        "new": ["c", "a", "b", "d"], "a": ["c", "d"]
    }
    cf = rec.ItemCFBaseline(top_k=2).fit(data)
    assert np.diff(cf.neighbors.indptr).max() <= 2
    assert cf.neighbors[0, 1] == pytest.approx(0.5)
    assert cf.recommend(["d"])["d"] == ["a", "b"]


@pytest.mark.parametrize("trainer", [rec.train_lightgcn, rec.train_sasrec])
def test_neural_rankers(train, trainer, tmp_path):
    data = rec.TrainHistories(train)
    options = dict(epochs=1, device="cpu", batch_size=3)
    if trainer == rec.train_sasrec:
        options.update(output_dir=tmp_path, d_model=8, max_seq_len=4)
    model, stats = trainer(data, **options)
    assert math.isfinite(stats["loss"]) and stats["loss"] > 0
    predictions = rec.recommend_neural(model, data, ["a", "b", "new"])
    assert set(predictions["a"]) == {"c", "d"}
    assert set(predictions["b"]) == {"b", "d"}
    assert predictions["new"][0] == "c"
    if trainer == rec.train_sasrec:
        restored, vocab = rec.SASRecModel.load(tmp_path)
        assert vocab == data.vocab and not any(p.requires_grad for p in restored.parameters())
        seq = torch.tensor([[1, 2, 3], [1, 2, 4]])
        torch.testing.assert_close(model(seq), restored(seq))
        torch.testing.assert_close(model(seq)[0, :2], model(seq)[1, :2])


def test_recsys_metrics():
    result = rec.evaluate_recsys_rankings(
        {"a": ["b", "a"]}, {"a": {"a"}, "b": {"b"}}, dict(a=1, b=2, c=3), {"a"}
    )
    assert result == pytest.approx({"HR@10": .5, "NDCG@10": .5/math.log2(3), "Recall@20": .5,
                                   "Tail Coverage": 1, "Cold-Start Recall@20": 1})


def test_esci_us_metrics_and_lambdarank(monkeypatch):
    rows = pl.DataFrame(dict(query_id=[2, 1, 2, 1, 3], product_locale=["us"]*4 + ["es"],
                             esci_label=["E", "S", "I", "E", "I"], split=["train"]*5,
                             score=[3, 2, 0, 1, 9]))
    metrics = fast.evaluate_esci_ranking(rows, "score")
    discount = 1 / math.log2(3)
    assert metrics == pytest.approx({"Exact@1": .5, "Exact@5": .5, "MRR@10": .75,
                                    "Recall@50": 1,
                                    "NDCG@10": (1 + (.1 + discount)/(1 + .1*discount))/2})
    with pytest.raises(ValueError, match="train"):
        fast.train_lgbm_esci_ranker(rows.with_columns(pl.lit("test").alias("split")), ["score"])

    class Ranker:
        def __init__(self, **kwargs):
            assert kwargs["objective"] == "lambdarank" and kwargs["ndcg_eval_at"] == [10]

        def fit(self, x, y, group, eval_at):
            assert group == [2, 2] and eval_at == [10]
            assert y.tolist() == [2, 3, 3, 0]
            assert x.ravel().tolist() == [2, 1, 3, 0]
            return self

    monkeypatch.setitem(sys.modules, "lightgbm", SimpleNamespace(LGBMRanker=Ranker))
    assert isinstance(fast.train_lgbm_esci_ranker(rows, ["score"]), Ranker)


def test_track_c_verification_and_latency(items):
    tasks = [ShoppingTask(request_id=f"L{i}:task", request_timestamp=1, query="red drill",
                          hard_constraints=HardConstraints(max_budget_cents=50 if i == 5 else 150))
             for i in range(1, 6)]
    dense = DenseCatalogIndex.build_from_items(items, encoder=encode)

    def queries(texts):
        assert texts[0].startswith("Instruct: ") and texts[0].endswith("\nQuery: red drill")
        return encode(texts)

    ranker = SimpleNamespace(score_pairs=lambda pairs: [float("red" in d) for _, d in pairs])
    result = fast.evaluate_fast_path_track_c(tasks, CatalogIndex(items), dense, queries, ranker)
    assert set(result["by_level"]) == {f"L{i}" for i in range(1, 6)}
    for group in [result["overall"], *result["by_level"].values()]:
        assert group["verified_success_rate"] == 1
        assert group["raw_violation_rate"] == 1
        assert group["post_verifier_violation_rate"] == 0
        times = group["latency_ms"]
        assert 0 < times["p50"] <= times["p95"] <= times["p99"]


def test_runner_resume_and_force(tmp_path, train, monkeypatch):
    path = Path(__file__).parents[1] / "scripts/run_phase1_baselines.py"
    spec = importlib.util.spec_from_file_location("baselines", path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    reviews = tmp_path / "track_b_reviews"
    reviews.mkdir()
    train.write_parquet(reviews / "train.parquet")
    pl.DataFrame(dict(user_id=["a", "b", "z"], timestamp=[3]*3,
                      parent_asin=["d", "b", "unseen"])).write_parquet(reviews / "test.parquet")
    args = ["--stages", "track_b", "--data-dir", str(tmp_path), "--output-dir", str(tmp_path),
            "--device", "cpu"]
    runner.main(args)
    assert "unseen" not in json.loads((tmp_path / "track_b/item_vocab.json").read_text())
    assert json.loads((tmp_path / "phase1_summary.json").read_text())["track_b"]["users"] == 3
    assert "LightGCN" in (tmp_path / "phase1_report.md").read_text()
    calls = []
    monkeypatch.setitem(runner.STAGES, "track_b", lambda args: calls.append(1) or {})
    runner.main(args)
    assert not calls
    runner.main(args + ["--force"])
    assert calls == [1]


def test_fast_path_lambdarank_features(items):
    def predict(features):
        assert features.shape == (3, len(fast.FEATURES))
        assert (features[:, 2] > 0).all()
        return features[:, 1]

    pipeline = fast.FastPathPipeline(
        CatalogIndex(items), DenseCatalogIndex.build_from_items(items, encoder=encode),
        encode, SimpleNamespace(predict=predict)
    )
    task = ShoppingTask(request_id="L1:blue", query="blue drill", request_timestamp=1,
                        hard_constraints=HardConstraints())
    state, raw, post = pipeline.run(task)
    assert state.selected_local_ids == ["b"]
    assert not raw and not post


def test_esci_feature_groups():
    rows = pl.DataFrame(dict(query_id=[2, 1, 1], query=["blue", "red", "red"],
                             product_id=["b", "a", "b"], product_brand=["", "Red", None],
                             product_title=["blue drill", "red drill", "blue drill"],
                             product_description=["", None, ""], split=["test"]*3,
                             gain=[1., 1., 0.], esci_label=["E", "E", "I"]))
    frame = fast.esci_features(rows, encode, SimpleNamespace(score_pairs=lambda p: [1, 0, 1]))
    assert frame["query_id"].to_list() == [1, 1, 2]
    assert frame["brand_in_query"].to_list() == [1, 0, 0]
    assert frame["rrf_score"].to_list() == pytest.approx([2/61, 2/62, 2/61])
    for col in ("bm25_score", "dense_cosine", "rrf_score", "reranker"):
        assert fast.evaluate_esci_ranking(frame, col)["NDCG@10"] == 1

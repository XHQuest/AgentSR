"""Run the Phase 1 baselines against prepare_real_datasets.py outputs."""
import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent_sr.ranking import traditional_recsys as rec
from agent_sr.ranking.fast_path import (
    FEATURES, esci_features, evaluate_esci_ranking, evaluate_fast_path_track_c,
    train_lgbm_esci_ranker,
)
from agent_sr.ranking.reranker import MODEL as RERANKER, QwenReranker
from agent_sr.retrieval import CatalogIndex
from agent_sr.retrieval.dense_index import MODEL, DenseCatalogIndex, QwenEncoder
from agent_sr.schemas import CatalogItem, ShoppingTask


def read_jsonl(path, schema):
    with path.open(encoding="utf-8", newline="\n") as stream:
        return [schema.model_validate_json(line) for line in stream if line.strip()]


def faiss(args):
    items = read_jsonl(args.reviews / "catalog_real.jsonl", CatalogItem)
    index = DenseCatalogIndex.build_from_items(items, args.embedding_model, device=args.device)
    index.save(args.output_dir / "faiss")
    return dict(count=len(items), model=index.model_name, sha256=index.index_version,
                backend="IndexFlatIP" if index.index is not None else "numpy")


def track_b(args):
    train = pl.read_parquet(args.reviews / "train.parquet")
    test = pl.read_parquet(args.reviews / "test.parquet")
    if train["timestamp"].max() >= test["timestamp"].min():
        raise ValueError("expected strict global temporal split")
    data = rec.TrainHistories(train)
    del train
    users = test["user_id"].unique().sort()
    if len(users) > args.max_trackb_eval_users:
        users = users.sample(n=args.max_trackb_eval_users, seed=args.seed).sort()
    targets = test.filter(pl.col("user_id").is_in(users.implode())).group_by("user_id").agg(
        pl.col("parent_asin").unique()
    )
    truth = {u: set(ids) for u, ids in targets.iter_rows()}
    del test
    users = users.to_list()
    cold = {u for u, i in data.lookup(users).items() if len(data.history(i)) <= 3}

    def metrics(predictions):
        return rec.evaluate_recsys_rankings(predictions, truth, data.popularity, cold)

    result = dict(users=len(users), cold_users=len(cold))
    for name, ranker in [("Popularity", rec.PopularityBaseline()), ("ItemCF", rec.ItemCFBaseline())]:
        result[name] = metrics(ranker.fit(data).recommend(users))
    del ranker
    for name, trainer, options in [
        ("LightGCN", rec.train_lightgcn, {}),
        ("SASRec", rec.train_sasrec, {"output_dir": args.output_dir / "track_b"}),
    ]:
        model, stats = trainer(data, device=args.device, seed=args.seed, **options)
        result[name] = {**metrics(rec.recommend_neural(model, data, users)), **stats}
        del model
    return result


def sample_esci(rows, limit, seed):
    # Systematic sampling across the sorted candidate-count distribution.
    groups = rows.group_by("query_id").len().sort("len", "query_id")
    if len(groups) <= limit:
        return rows
    positions = ((np.arange(limit) + np.random.default_rng(seed).random()) *
                 len(groups) / limit).astype(int)
    return rows.filter(pl.col("query_id").is_in(groups["query_id"][positions].implode()))


def track_a(args):
    folder = args.processed / "track_a_esci"
    us = pl.col("product_locale") == "us"
    products = pl.scan_parquet(folder / "products.parquet").filter(us).select(
        "product_id", "product_title", "product_brand", "product_description"
    ).collect()
    encoder = QwenEncoder(args.embedding_model, args.device)
    counts = {}

    def features(split, reranker=None):
        rows = pl.read_parquet(folder / f"{split}.parquet").filter(us)
        counts[split] = dict(rows=len(rows), queries=rows["query_id"].n_unique())
        if split == "test":
            rows = sample_esci(rows, args.max_esci_eval_queries, args.seed)
        elif split == "train" and args.max_esci_train_queries:
            rows = sample_esci(rows, args.max_esci_train_queries, args.seed)
        counts[split].update(used_rows=len(rows), used_queries=rows["query_id"].n_unique())
        logging.info("US ESCI %s %s", split, counts[split])
        rows = rows.sort("query_id").join(products, on="product_id", how="left",
                                          validate="m:1", maintain_order="left")
        # Slice on group boundaries to avoid a corpus-sized embedding tensor.
        bounds = rows["query_id"].rle().struct.field("len").to_numpy().cumsum()
        blocks = []
        start = 0
        for end in bounds:
            if end - start >= 8192 or end == len(rows):
                blocks.append(esci_features(rows.slice(start, int(end)-start), encoder, reranker))
                start = int(end)
        return pl.concat(blocks)

    train_cache = args.output_dir / "track_a_train_features.parquet"
    if train_cache.is_file() and not args.force:
        train_feat = pl.read_parquet(train_cache)
    else:
        train_feat = features("train")
        train_feat.write_parquet(train_cache)
    ranker = train_lgbm_esci_ranker(train_feat, FEATURES, args.seed)
    ranker.booster_.save_model(str(args.output_dir / "lambdarank.txt"))
    test = features("test", QwenReranker(args.reranker_model, args.device))
    test = test.with_columns(pl.Series("lgbm", ranker.predict(test.select(FEATURES).to_numpy())))
    methods = {"BM25S": "bm25_score", args.embedding_model: "dense_cosine",
               "Hybrid RRF": "rrf_score", "LightGBM": "lgbm", args.reranker_model: "reranker"}
    return {"US": counts, **{name: evaluate_esci_ranking(test, col) for name, col in methods.items()}}


def track_c(args):
    tasks = read_jsonl(args.processed / "track_c_tasks/test.jsonl", ShoppingTask)
    version = json.loads((args.reviews / "summary.json").read_text())["version"]
    catalog = CatalogIndex.load(args.reviews / "bm25s" / version)
    dense = DenseCatalogIndex.load(args.output_dir / "faiss")
    if set(dense.sku_ids) != catalog.items.keys():
        raise ValueError("catalog mismatch, rebuild faiss with --force")
    return evaluate_fast_path_track_c(tasks, catalog, dense,
                                      QwenEncoder(dense.model_name, args.device),
                                      QwenReranker(args.reranker_model, args.device))


STAGES = {"faiss": faiss, "track_b": track_b, "track_a": track_a, "track_c": track_c}


def complete(folder, name):
    required = {"faiss": ["faiss/meta.json", "faiss/sku_ids.json", "faiss/embeddings.npy"],
                "track_b": ["track_b/sasrec.pt", "track_b/item_vocab.json"],
                "track_a": ["lambdarank.txt"], "track_c": []}
    marker = folder / f"{name}.json"
    if not marker.is_file():
        return False
    if name == "faiss" and json.loads(marker.read_text())["backend"] == "IndexFlatIP":
        required[name].append("faiss/faiss.index")
    return all((folder / f).is_file() for f in required[name])


def report(folder):
    results = {name: json.loads((folder / f"{name}.json").read_text())
               for name in STAGES if complete(folder, name)}
    (folder / "phase1_summary.json").write_text(json.dumps(results, indent=2))
    lines = ["# Phase 1 baselines", ""]

    def render(data, depth):
        for key, value in data.items():
            if isinstance(value, dict):
                lines.extend(["#" * depth + " " + key, ""])
                render(value, depth + 1)
            else:
                formatted = f"{value:.6g}" if isinstance(value, float) else str(value)
                lines.append(f"- **{key}**  {formatted}")
        lines.append("")

    render(results, 2)
    (folder / "phase1_report.md").write_text("\n".join(lines))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts/phase1")
    parser.add_argument("--stages", default="all")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--embedding-model", default=MODEL)
    parser.add_argument("--reranker-model", default=RERANKER)
    parser.add_argument("--max-esci-train-queries", type=int, default=15000)
    parser.add_argument("--max-esci-eval-queries", type=int, default=5000)
    parser.add_argument("--max-trackb-eval-users", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    selected = set(STAGES) if args.stages == "all" else set(args.stages.split(","))
    if selected - STAGES.keys() or min(args.max_esci_eval_queries, args.max_trackb_eval_users) < 1:
        parser.error("expected valid stage names and positive evaluation limits")
    logging.basicConfig(level=logging.INFO)
    logging.getLogger("bm25s").setLevel(logging.WARNING)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.processed = args.data_dir / "processed"
    if not args.processed.exists():
        args.processed = args.data_dir
    args.reviews = args.processed / "track_b_reviews"
    folder = args.output_dir
    folder.mkdir(parents=True, exist_ok=True)
    if "track_c" in selected and not complete(folder, "faiss"):
        selected.add("faiss")
    for name, run in STAGES.items():
        if name not in selected:
            continue
        if not args.force and complete(folder, name):
            logging.info("Skipping completed %s", name)
            continue
        logging.info("Starting %s", name)
        marker = folder / f"{name}.json"
        marker.unlink(missing_ok=True)
        result = run(args)
        temporary = marker.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, indent=2, allow_nan=False))
        temporary.replace(marker)
        report(folder)
    report(folder)


if __name__ == "__main__":
    main()

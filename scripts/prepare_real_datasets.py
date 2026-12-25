"""Prepare ESCI, a train-frozen Reviews catalog, and grouped shopping tasks."""
import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent_sr.data.cleaners import clean_esci_dataframe
from agent_sr.data.task_generator import TaskGenerator
from agent_sr.retrieval import CatalogIndex
from agent_sr.schemas import CatalogItem

CATEGORIES = ("Appliances", "Electronics", "Home_and_Kitchen")


def summary(folder, **stats):
    (folder / "summary.json").write_text(json.dumps(stats, indent=2))


def esci(raw, out):
    out.mkdir(parents=True, exist_ok=True)
    def scan(name):
        return pl.scan_parquet(raw / f"shopping_queries_dataset_{name}.parquet")

    examples = scan("examples")
    products = scan("products").drop_nulls("product_id")
    products.sink_parquet(out / "products.parquet")
    counts = {"products": products.select(pl.len()).collect(engine="streaming").item()}
    for split in ("train", "test"):
        rows = examples.filter(pl.col("split").str.strip_chars().str.to_lowercase() == split)
        clean = clean_esci_dataframe(rows.collect(engine="streaming"))
        clean.write_parquet(out / f"{split}.parquet")
        counts[split] = clean.height
    summary(out, **counts)


def reviews(raw, out, limit):
    out.mkdir(parents=True, exist_ok=True)
    # 5core is a subset of 0core. Never count the same events twice.
    sources = []
    for cat in CATEGORIES:
        paths = [raw / "benchmark" / core / "rating_only" / f"{cat}.csv"
                 for core in ("0core", "5core")]
        sources.append(str(next((p for p in paths if p.exists()), paths[0])))
    with TemporaryDirectory(dir=out) as tmp, duckdb.connect(str(Path(tmp) / "stage.db")) as db:
        db.execute("SET memory_limit='3GB'")
        db.execute("SET threads=4")
        db.execute("SET preserve_insertion_order=false")
        db.execute("""
            CREATE TABLE events AS
            SELECT user_id, parent_asin, try_cast(timestamp AS BIGINT) AS ts,
                   try_cast(rating AS DOUBLE) AS rating
            FROM read_csv(?, header=true, all_varchar=true)
            WHERE user_id IS NOT NULL AND parent_asin IS NOT NULL
              AND try_cast(timestamp AS BIGINT) IS NOT NULL
        """, [sources])
        train, val = db.execute("""
            SELECT quantile_disc(ts, [0.8, 0.9]) FROM events
        """).fetchone()[0]
        if train >= val:
            raise ValueError("insufficient distinct timestamps for temporal split")
        db.execute("CREATE TABLE counts AS SELECT parent_asin, count(*) AS n FROM events "
                   "WHERE ts <= ? GROUP BY parent_asin", [train])
        db.execute("CREATE TABLE metadata(parent_asin VARCHAR, title VARCHAR, category VARCHAR, "
                   "brand VARCHAR, price_cents BIGINT, model VARCHAR, color VARCHAR, size VARCHAR)")
        for cat in CATEGORIES:
            path = raw / "raw/meta_categories" / f"meta_{cat}.jsonl"
            db.execute("""
                INSERT INTO metadata
                SELECT trim(parent_asin), trim(title), ?,
                       coalesce(nullif(trim(details->>'Brand'), ''), nullif(trim(brand),''),
                                nullif(trim(store),'')),
                       try_cast(replace(replace(price,'$',''),',','') AS DECIMAL(12,2))*100,
                       coalesce(details->>'Item model number', details->>'Model Name', details->>'Model'),
                       details->>'Color', details->>'Size'
                FROM read_json(?, format='newline_delimited', columns={
                    parent_asin:'VARCHAR', title:'VARCHAR', brand:'VARCHAR', store:'VARCHAR',
                    price:'VARCHAR', details:'JSON'})
                WHERE length(trim(title)) > 0 AND length(trim(parent_asin)) > 0
            """, [cat.replace("_", " "), str(path)])
        db.execute("""
            CREATE TABLE catalog AS
            SELECT * FROM metadata JOIN counts USING(parent_asin)
            WHERE price_cents > 0 AND brand IS NOT NULL
            QUALIFY row_number() OVER (PARTITION BY parent_asin ORDER BY category, title,
                     price_cents, brand, model, color, size) = 1
            ORDER BY n DESC, parent_asin LIMIT ?
        """, [limit])
        for name, condition in (("train", f"ts <= {train}"), ("val", f"ts > {train} AND ts <= {val}"),
                                ("test", f"ts > {val}")):
            db.sql(f"""SELECT user_id, parent_asin, ts AS timestamp, rating
                       FROM events SEMI JOIN catalog USING(parent_asin) WHERE {condition}"""
                   ).write_parquet(str(out / f"{name}.parquet"))
        db.table("catalog").write_parquet(str(out / "catalog.parquet"))
        version = f"reviews-v1-{train}-{limit}"
        items = []
        rows = db.execute("SELECT parent_asin,title,category,brand,price_cents,model,color,size,n "
                          "FROM catalog ORDER BY parent_asin")
        with (out / "catalog_real.jsonl").open("w") as stream:
            while batch := rows.fetchmany(4096):
                for sku, title, cat, brand, price, model, color, size, count in batch:
                    attrs = {k: v.strip() for k, v in dict(model=model, color=color, size=size).items()
                             if v and 0 < len(v.strip()) <= 100 and v.lower() not in ("unknown", "n/a")}
                    item = CatalogItem(sku_id=sku, parent_asin=sku, title=title, category=cat,
                                       brand=brand, price_cents=price, attributes=attrs,
                                       popularity=count, evidence_id=f"meta:{sku}", snapshot_version=version)
                    items.append(item)
                    print(item.model_dump_json(), file=stream)
    if not items:
        raise ValueError("no priced training products")
    CatalogIndex(items, version, version).save(out / "bm25s" / version)
    summary(out, catalog_size=len(items), train_end=train, val_end=val, version=version, sources=sources)
    return items


def tasks(items, out, n, seed):
    out.mkdir(parents=True, exist_ok=True)
    holdout = n // 10
    total = n + 2 * holdout
    splits = TaskGenerator(items, seed).generate_dataset(
        total, split_ratios=(n / total, holdout / total, holdout / total))
    for name, rows in splits.items():
        with (out / f"{name}.jsonl").open("w") as stream:
            for task in rows:
                if name != "train":
                    task = task.model_copy(update={
                        "soft_preferences": {**task.soft_preferences, "split": name}})
                print(task.model_dump_json(), file=stream)
    summary(out, **{name: len(rows) for name, rows in splits.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--n-tasks", type=int, default=10000, help="training count, plus 10%% each for val/test")
    parser.add_argument("--max-skus", type=int, default=250000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    raw, out = args.data_dir / "raw", args.data_dir / "processed"
    external = args.data_dir / "eval_external/shoppingbench"
    if not external.is_dir() or not external.resolve().is_relative_to(args.data_dir.resolve() / "eval_external"):
        parser.error("expected isolated eval_external/shoppingbench")
    files = [p for p in external.rglob("*") if p.is_file() and ".git" not in p.parts]
    if any(not p.resolve().is_relative_to(external.resolve()) for p in files):
        parser.error("external file outside ShoppingBench")
    if any("shoppingbench" in str(p.relative_to(raw)).lower() or not p.resolve().is_relative_to(raw.resolve())
           for p in raw.rglob("*") if p.is_file()):
        parser.error("unexpected external input in raw data")
    out.mkdir(parents=True, exist_ok=True)
    (out / "shoppingbench_summary.json").write_text(json.dumps(
        dict(split="eval_external", files=len(files), bytes=sum(p.stat().st_size for p in files))))
    esci(raw / "esci", out / "track_a_esci")
    items = reviews(raw / "reviews", out / "track_b_reviews", args.max_skus)
    tasks(items, out / "track_c_tasks", args.n_tasks, args.seed)


if __name__ == "__main__":
    main()

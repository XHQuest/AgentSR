import json
from pathlib import Path

import polars as pl

from ..schemas import ShoppingTask

GAINS = {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}


def clean_esci_dataframe(df: pl.DataFrame) -> pl.DataFrame:
    label = pl.col("esci_label").str.strip_chars().str.to_uppercase()
    split = pl.col("split").str.strip_chars().str.to_lowercase()
    keys = [k for k in ("query_id", "query", "product_id") if k in df.columns]
    return (
        df.drop_nulls(keys)
        .filter(split.is_in(["train", "test"]) & label.is_in(list(GAINS)))
        .with_columns(label, split, label.replace_strict(GAINS).alias("gain"))
        .unique(maintain_order=True)
    )


def scan_reviews(path: str | Path) -> pl.LazyFrame:
    return pl.scan_parquet(path) if Path(path).suffix == ".parquet" else pl.scan_ndjson(path)


def clean_reviews_temporal_split(
    interactions_df: pl.DataFrame,
    items_df: pl.DataFrame,
    train_end_ts: int,
    val_end_ts: int,
    min_user_interactions: int = 2,
    min_item_interactions: int = 2,
) -> dict[str, pl.DataFrame]:
    """Freeze eligibility and catalog counts at train end. Split endpoints are inclusive."""
    if train_end_ts >= val_end_ts:
        raise ValueError("unordered split boundaries")
    events, items = interactions_df.lazy(), items_df.lazy()
    names = items.collect_schema().names()
    key = next(k for k in ("parent_asin", "asin", "sku_id", "item_id")
               if k in names and k in events.collect_schema())
    if "price_cents" not in names:
        price = pl.col("price").cast(pl.String).str.strip_chars().str.replace_all("[$,]", "")
        items = items.with_columns(
            (price.cast(pl.Decimal(precision=18, scale=2), strict=False) * 100)
            .cast(pl.Int64).alias("price_cents")
        )
    else:
        items = items.with_columns(pl.col("price_cents").cast(pl.Int64, strict=False))
    items = items.filter(pl.col("price_cents") >= 0).unique(key, keep="first")
    events = events.drop_nulls(["user_id", key, "timestamp"]).drop(
        "popularity", "rating_number", "average_rating", strict=False
    )
    ts = pl.col("timestamp")
    train = events.filter(ts <= train_end_ts)
    counts = train.group_by(key).agg(pl.len().alias("popularity")).filter(
        pl.col("popularity") >= min_item_interactions
    )
    catalog = items.drop("popularity", "rating_number", "average_rating", "reviews",
                         "review_text", "text", strict=False).join(counts, on=key)
    users = train.join(catalog, on=key, how="semi").group_by("user_id").len().filter(
        pl.col("len") >= min_user_interactions
    )
    rows = (events.join(users, on="user_id", how="semi").join(catalog, on=key, how="semi")
            .sort(["user_id", "timestamp", key]).collect(engine="streaming"))
    # Minimum rank is the first position of the timestamp, even for ties.
    fields = [key, "timestamp"] + [c for c in ("text", "review_text", "rating") if c in rows]
    prior = ts.rank("min").over("user_id") - 1
    # The static catalog is an end-of-train snapshot. Earlier targets need
    # per-event popularity, excluding the entire current timestamp group.
    rows = rows.with_columns(
        (ts.rank("min").over(key) - 1).alias("prior_item_interactions"),
        pl.struct(fields).implode().over("user_id").list.slice(0, prior).alias("history")
    )
    return dict(train=rows.filter(ts <= train_end_ts),
                val=rows.filter((ts > train_end_ts) & (ts <= val_end_ts)),
                test=rows.filter(ts > val_end_ts), catalog=catalog.sort(key).collect(engine="streaming"))


def load_shoppingbench_external(path: str | Path) -> list[ShoppingTask]:
    source = Path(path).resolve()
    if "eval_external" not in source.parent.parts:
        raise ValueError("ShoppingBench requires eval_external/")
    tasks = []
    with source.open() as stream:
        rows = json.load(stream) if source.suffix == ".json" else (
            json.loads(line) for line in stream if line.strip()
        )
        for row in rows:
            if row.pop("split", "eval_external") not in {"test", "external", "eval_external"}:
                raise ValueError("external split only")
            if row.get("soft_preferences", {}).get("split", "test") not in {
                "test", "external", "eval_external"
            }:
                raise ValueError("invalid external tag")
            task = ShoppingTask.model_validate(row)
            tasks.append(task.model_copy(update={"request_id": "eval_external:" + task.request_id}))
    return tasks

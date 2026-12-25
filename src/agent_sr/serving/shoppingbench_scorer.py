"""Standalone isolated subprocess entrypoint for official ShoppingBench scoring."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..evaluation.metrics import paired_bootstrap_ci
from ..retrieval.dense_index import MODEL, QwenEncoder
from .shoppingbench_eval import (
    _encode_titles, _load_gold, _lookup_products, score_shoppingbench_predictions_isolated,
)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--sb-dir", type=Path, required=True)
    parser.add_argument("--embedding-model", default=MODEL)
    parser.add_argument("--no-encoder", action="store_true")
    parser.add_argument("--expected-cases", type=int, default=750)
    args = parser.parse_args(argv)

    docs_gz = args.sb_dir / "resources" / "documents.jsonl.gz"
    known: dict[str, dict] = {}
    raw_p = args.out_dir / "working_index" / "working_raw_products.jsonl"
    if not docs_gz.is_file() and raw_p.is_file():
        for ln in raw_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                prod = json.loads(ln)
                known[str(prod["product_id"])] = prod

    def read_rows(path):
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    arms = {"fast_f1_ext": read_rows(args.out_dir / "predictions_fast.jsonl")}
    for stem, label in (("a2", "a2_sft"), ("a0", "a0_full_rl")):
        rows = read_rows(args.out_dir / f"predictions_{stem}.jsonl")
        arms[f"{label}_assisted"] = rows
        raw_path = args.out_dir / f"predictions_{stem}_raw.jsonl"
        if raw_path.is_file():
            arms[f"{label}_raw"] = read_rows(raw_path)
        elif rows and all("raw_recommended_product_ids" in row for row in rows):
            arms[f"{label}_raw"] = [
                dict(row, recommended_product_ids=row["raw_recommended_product_ids"]) for row in rows
            ]

    keys = sorted(r["case_id"] for r in arms["fast_f1_ext"])
    for label, rows in arms.items():
        ids = {r["case_id"] for r in rows}
        if len(ids) != len(rows):
            raise ValueError(f"{label}: duplicate case_id")
        if sorted(ids) != keys or (args.expected_cases > 0 and len(ids) != args.expected_cases):
            raise ValueError(f"{label}: inconsistent case set or unexpected case count {len(ids)}")

    all_rows = [row for rows in arms.values() for row in rows]
    products = _lookup_products(all_rows, docs_gz, known)
    cache = {}
    if not args.no_encoder:
        _encode_titles(all_rows, _load_gold(args.sb_dir), products, QwenEncoder(args.embedding_model), cache)
    reports = {
        label: score_shoppingbench_predictions_isolated(
            rows, args.sb_dir, docs_gz, known_products=products, products_preloaded=True,
            emb_cache=cache, allow_lexical_fallback=bool(args.no_encoder),
        )
        for label, rows in arms.items()
    }
    comps = {}
    for name, lhs, rhs in (
        ("a0_raw_vs_a2_raw", "a0_full_rl_raw", "a2_sft_raw"),
        ("a0_assisted_vs_a2_assisted", "a0_full_rl_assisted", "a2_sft_assisted"),
        ("a0_assisted_vs_fast_f1_ext", "a0_full_rl_assisted", "fast_f1_ext"),
    ):
        if lhs in reports and rhs in reports:
            comps[name] = paired_bootstrap_ci(
                [reports[lhs]["per_case_success"][k] for k in keys],
                [reports[rhs]["per_case_success"][k] for k in keys],
                n_resamples=10000, seed=42,
            )

    # Keep old consumers working for legacy prediction files with no raw data.
    if len(arms) == 3:
        for label in ("a0_full_rl", "a2_sft"):
            reports[label] = reports[f"{label}_assisted"]

    payload = {
        "evaluated_case_count": len(keys),
        "arms": {
            k: {"overall": v["overall"], "by_task_type": v["by_task_type"]}
            for k, v in reports.items()
        },
        "comparisons": comps,
        "note": reports["a0_full_rl_assisted"]["excluded_web_simpleqa_note"],
    }
    (args.out_dir / "shoppingbench_official_scores.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()

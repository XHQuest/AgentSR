import gzip
import json
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from agent_sr.environment.bundle_solver import solve_exact_bundle
from agent_sr.retrieval import CatalogIndex
from agent_sr.retrieval.services import CatalogServices
from agent_sr.schemas import CatalogItem, CouponRule, HardConstraints, ShoppingTask
from agent_sr.serving import (
    CostAwareRouter,
    FastSlowDistilledPipeline,
    PublicShoppingBenchCase,
    benchmark_fast_path_concurrency,
    benchmark_routed_two_tier,
    benchmark_slow_e2e_grid,
    benchmark_ttft_and_tpot,
    build_zero_leakage_working_corpus,
    evaluate_routing_pareto,
    extract_router_features,
    load_public_shoppingbench_cases,
    parse_public_query_constraints,
    run_zero_leakage_policy_predictions,
    score_shoppingbench_predictions_isolated,
)


def _item(sku: str, *, cat: str = "audio", price: int = 1200, brand: str = "Vega", title: str | None = None):
    return CatalogItem(
        sku_id=sku,
        parent_asin=sku,
        title=title or f"{brand} {cat} studio {sku}",
        category=cat,
        brand=brand,
        price_cents=price,
        attributes={"color": "black"},
        evidence_id=sku,
        snapshot_version="v1",
    )


def _task(idx: int, *, hard: bool = False) -> ShoppingTask:
    if hard:
        return ShoppingTask(
            request_id=f"L4:t{idx}:0",
            query="Vega audio studio headphones and Belkin cables bundle",
            request_timestamp=1,
            hard_constraints=HardConstraints(
                max_budget_cents=2500,
                required_categories=["audio", "cables"],
                target_slate_size=2,
                coupons=[CouponRule(coupon_id="C500", min_spend_cents=2600, discount_cents=500)],
            ),
        )
    return ShoppingTask(
        request_id=f"L1:t{idx}:0",
        query="Vega audio studio headphones",
        request_timestamp=1,
        hard_constraints=HardConstraints(
            max_budget_cents=2000,
            required_categories=["audio"],
            target_slate_size=1,
        ),
    )


def test_cost_aware_router_and_pareto_and_f2_distillation():
    items = (
        [_item(f"a{i}", cat="audio", price=1100 + i * 50) for i in range(10)]
        + [_item(f"c{i}", cat="cables", price=1300 + i * 40, brand="Belkin") for i in range(10)]
    )
    catalog = CatalogIndex(items)
    services = CatalogServices(catalog)

    tasks = [_task(i, hard=(i % 2 == 1)) for i in range(28)]
    feats = extract_router_features(tasks[0], services)
    assert feats.ndim == 1 and np.isfinite(feats).all()

    # Fast succeeds on L1 (even), fails on hard L4 (odd); Slow succeeds on all!
    fast_scores = {t.request_id: (1.0 if i % 2 == 0 else 0.0) for i, t in enumerate(tasks)}
    slow_scores = {t.request_id: 1.0 for t in tasks}
    slow_costs = {t.request_id: 0.30 for t in tasks}

    router = CostAwareRouter(cost_penalty=0.04, seed=42)
    fit_meta = router.fit(tasks, services, fast_scores, slow_scores, slow_costs)
    assert fit_meta["positive_slow_win_rate"] == pytest.approx(0.5)

    fast_eval = {
        "overall": {"latency_ms": {"p50": 5.0}},
        "per_task_scores": fast_scores,
        "base_task_ids": {t.request_id: t.request_id for t in tasks},
    }
    slow_eval = {
        "overall": {"avg_tool_calls": 3.0},
        "per_task_scores": slow_scores,
        "base_task_ids": {t.request_id: t.request_id for t in tasks},
    }
    pareto = evaluate_routing_pareto(
        tasks, services, router, fast_eval, slow_eval, target_slow_rate=0.50, seed=42
    )
    by_pol = {row["policy"]: row for row in pareto["policies"]}
    assert by_pol["Learned_Cost_Aware_Router"]["verified_success_rate"] > by_pol["Random_Router"]["verified_success_rate"]
    assert by_pol["Learned_Cost_Aware_Router"]["first_screen_p99_ms"] < 50.0

    # F2 distillation training & evaluation
    teacher_skus = {
        t.request_id: (["a0"] if i % 2 == 0 else ["a3", "c2"]) for i, t in enumerate(tasks)
    }
    f2 = FastSlowDistilledPipeline(catalog, services, seed=42)
    d_meta = f2.fit_from_teacher(tasks, teacher_skus)
    assert d_meta["distill_query_groups"] > 0
    f2_res = f2.evaluate(tasks[:8], teacher_selected_skus=teacher_skus)
    assert f2_res["overall"]["post_verifier_violation_rate"] == 0.0
    assert f2_res["overall"]["latency_ms"]["p99"] < 150.0
    assert "topk_teacher_retention" in f2_res["overall"]
    assert "f2_same_pool_base_topk_retention" in f2_res["overall"]
    assert by_pol["Always_Slow"]["rescued_failures"] == 14
    assert by_pol["Always_Slow"]["latency_source"] == "offline_analytic_estimate"
    assert by_pol["Always_Slow"]["modeled_blocking_e2e_p99_ms"] == by_pol["Always_Slow"]["blocking_e2e_p99_ms"]


def test_5dim_latency_benchmark_functions():
    items = [_item("a0", cat="audio", price=1200), _item("c0", cat="cables", price=600)]
    catalog = CatalogIndex(items)
    services = CatalogServices(catalog)
    tasks = [_task(i, hard=False) for i in range(6)]
    f2 = FastSlowDistilledPipeline(catalog, services)

    fast_conc = benchmark_fast_path_concurrency(tasks, f2, concurrencies=(1, 4))
    assert "c1" in fast_conc and "c4" in fast_conc

    def fake_gen_full(prompts):
        outs = []
        for p in prompts:
            if '"active_role":"retrieval"' in p:
                outs.append(('{"tool":"filter_catalog","arguments":{"category":"audio","top_k":5}}', 14))
            elif '"candidate_count":0' in p:
                outs.append(('{"tool":"delegate","arguments":{"role":"retrieval"}}', 10))
            else:
                outs.append(('{"tool":"stop","arguments":{"local_ids":["C01"]}}', 11))
        return outs

    def fake_gen_1tok(prompts):
        return [("{", 1) for _ in prompts]

    ttft_tpot = benchmark_ttft_and_tpot(tasks, fake_gen_full, fake_gen_1tok, concurrencies=(1, 4))
    assert ttft_tpot["c1"]["ttft_ms"]["count"] == 6
    assert ttft_tpot["c1"]["tpot_ms"]["p99"] >= 0.0

    grid, c1_ms = benchmark_slow_e2e_grid(
        tasks[:4], services, fake_gen_full, concurrencies=(1, 4), tool_budgets=(1, 2)
    )
    assert "c1_b2" in grid and len(c1_ms) == 4

    router = CostAwareRouter(seed=42)
    f_scores = {t.request_id: (1.0 if i % 2 == 0 else 0.0) for i, t in enumerate(tasks)}
    s_scores = {t.request_id: 1.0 for t in tasks}
    router.fit(tasks, services, f_scores, s_scores)
    routed = benchmark_routed_two_tier(
        tasks[:4],
        services,
        router,
        f2,
        fake_gen_full,
        {"per_task_scores": f_scores},
        {"per_task_scores": s_scores},
        target_slow_rate=0.5,
        concurrencies=(1, 4),
    )
    assert "c1" in routed and routed["c1"]["first_screen_p99_ms"] < 150.0


def test_shoppingbench_zero_leakage_voucher_algebra_and_isolated_scoring(tmp_path):
    # 1) PublicShoppingBenchCase strictly forbids reward/voucher injection!
    with pytest.raises(ValidationError):
        PublicShoppingBenchCase(
            case_id="sb_product_000",
            task_type="product",
            query="shoes",
            reward={"product_id": "1"},  # type: ignore[call-arg]
        )

    # 2) Percentage-with-cap voucher exact algebraic equivalence check!
    pct_case = PublicShoppingBenchCase(
        case_id="sb_voucher_001",
        task_type="voucher",
        query=(
            "I'm looking for a stainless steel sponge holder, and also searching for a bamboo coffee brush.\n\n"
            "My budget is only `295`, but I have a voucher with the following rules:\n"
            "1. The voucher only applies to the products from the same shop.\n"
            "2. It is valid only when the total price of the products exceeds `149`.\n"
            "3. It provides a percentage discount of `35%` with a cap of `134`."
        ),
    )
    parsed = parse_public_query_constraints(pct_case)
    assert parsed["same_shop"] is True
    assert parsed["target_slate_size"] == 2
    assert parsed["max_budget_cents"] == 29500
    coupon = parsed["coupons"][0]
    assert coupon.min_spend_cents == 14900
    # Verify algebraic equivalence across subtotal prices 150..460 PHP!
    h = HardConstraints(
        max_budget_cents=parsed["max_budget_cents"],
        target_slate_size=1,
        coupons=[coupon],
    )
    for subtotal_php in (160.0, 295.0, 380.0, 428.0, 430.0, 450.0):
        official_after = max(subtotal_php * (1.0 - 0.35), subtotal_php - 134.0)
        official_ok = official_after <= 295.0 + 1e-6
        test_item = _item("x", price=round(subtotal_php * 100))
        sol = solve_exact_bundle([test_item], h, time_limit_s=0.05)
        assert sol.feasible == official_ok

    # 3) Mini end-to-end zero-leakage streaming build -> prediction -> isolated official evaluator!
    sb_root = tmp_path / "sb"
    (sb_root / "data").mkdir(parents=True)
    (sb_root / "resources").mkdir(parents=True)

    docs = [
        {
            "id": "101",
            "contents": "arborea hybrid ghost crash cymbals b20 cast bronze",
            "product": {
                "product_id": "101",
                "shop_id": "S1",
                "brand": "Arborea",
                "category": "Music > Drums",
                "title": "Arborea Hybrid ghost crash cymbals B20 cast bronze",
                "price": 180.0,
                "service": ["official"],
                "sold_count": 50,
            },
        },
        {
            "id": "201",
            "contents": "sponge holder stainless steel kitchen sink rack",
            "product": {
                "product_id": "201",
                "shop_id": "S9",
                "brand": "HomePro",
                "category": "Kitchen > Holders",
                "title": "304 Stainless Steel Kitchen Sponge Holder",
                "price": 210.0,
                "service": ["COD"],
                "sold_count": 120,
                "attributes": {"material": ["stainless steel"]},
            },
        },
        {
            "id": "202",
            "contents": "bamboo coffee brush grinder reusable capsule filter",
            "product": {
                "product_id": "202",
                "shop_id": "S9",
                "brand": "HomePro",
                "category": "Kitchen > Coffee",
                "title": "Bamboo Coffee Grinder Brush Accessory",
                "price": 200.0,
                "service": ["COD"],
                "sold_count": 85,
                "attributes": {"cookware_material": ["bamboo"]},
            },
        },
    ]
    gz_path = sb_root / "resources" / "documents.jsonl.gz"
    with gzip.open(gz_path, "wt", encoding="utf-8") as fout:
        for d in docs:
            fout.write(json.dumps(d) + "\n")

    (sb_root / "data" / "synthesize_product_test.jsonl").write_text(
        json.dumps(
            {
                "query": "Looking for Arborea hybrid ghost B20 cast bronze crash cymbals.",
                "reward": {
                    "product_id": "101",
                    "title": ["Arborea Hybrid ghost crash cymbals B20 cast bronze"],
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (sb_root / "data" / "synthesize_shop_test.jsonl").write_text(
        json.dumps(
            {
                "query": "Find a shop that offers these items: (1) A stainless steel kitchen sponge holder; (2) A bamboo coffee grinder brush accessory. The shop should sell all these products.",
                "reward": [
                    {"product_id": "201", "title": ["304 Stainless Steel Kitchen Sponge Holder"]},
                    {"product_id": "202", "title": ["Bamboo Coffee Grinder Brush Accessory"]},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (sb_root / "data" / "synthesize_voucher_test.jsonl").write_text(
        json.dumps(
            {
                "query": pct_case.query,
                "reward": [
                    {"product_id": "201", "title": ["304 Stainless Steel Kitchen Sponge Holder"]},
                    {"product_id": "202", "title": ["Bamboo Coffee Grinder Brush Accessory"]},
                ],
                "voucher": {
                    "voucher_type": "shop",
                    "threshold": 149,
                    "discount_type": "percentage",
                    "face_value": None,
                    "discount": 0.35,
                    "cap": 134,
                    "budget": 295,
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )

    pub_cases = load_public_shoppingbench_cases(sb_root)
    assert len(pub_cases) == 3
    items, raw_map = build_zero_leakage_working_corpus(
        pub_cases, gz_path, cache_dir=tmp_path / "sb_cache"
    )
    assert len(items) == 3

    sb_cat = CatalogIndex(items, catalog_version="sb-v1", index_version="sb-v1")
    sb_services = CatalogServices(sb_cat)
    preds = run_zero_leakage_policy_predictions(pub_cases, sb_services, "fast_f1_ext")
    scores = score_shoppingbench_predictions_isolated(
        preds, sb_root, gz_path, known_products=raw_map
    )
    assert scores["overall"]["success_rate"] == pytest.approx(1.0)
    assert scores["by_task_type"]["shop"]["shop_match_rate"] == pytest.approx(1.0)
    assert scores["by_task_type"]["voucher"]["budget_match_rate"] == pytest.approx(1.0)

    # Exercise the standalone entrypoint in process on macOS.
    out_sb = tmp_path / "sb_out"
    (out_sb / "working_index").mkdir(parents=True)
    with (out_sb / "working_index" / "working_raw_products.jsonl").open("w", encoding="utf-8") as fout:
        for p in raw_map.values():
            fout.write(json.dumps(p) + "\n")
    for fname in ("predictions_fast.jsonl", "predictions_a2.jsonl", "predictions_a0.jsonl"):
        (out_sb / fname).write_text("\n".join(json.dumps(r) for r in preds) + "\n", encoding="utf-8")

    from agent_sr.serving import shoppingbench_scorer

    shoppingbench_scorer.main(
        [
            "--out-dir",
            str(out_sb),
            "--sb-dir",
            str(sb_root),
            "--no-encoder",
            "--expected-cases",
            "3",
        ]
    )
    scored_payload = json.loads((out_sb / "shoppingbench_official_scores.json").read_text())
    assert scored_payload["evaluated_case_count"] == 3
    assert scored_payload["arms"]["a0_full_rl"]["overall"]["success_rate"] == pytest.approx(1.0)


def test_router_calibration_cross_fit_and_online_path(monkeypatch):
    from agent_sr.serving.router_and_distill import cross_fit_f2_scores, split_query_clauses

    assert split_query_clauses('Find "red headphones" and "blue speakers". Apply SAVE10.') == [
        "red headphones", "blue speakers"
    ]
    assert split_query_clauses("Can you pair “blue laptop”, “red speakers”? Apply SAVE.") == [
        "blue laptop", "red speakers"
    ]
    catalog = CatalogIndex([_item(f"a{i}") for i in range(6)])
    services = CatalogServices(catalog)
    tasks = [_task(i) for i in range(9)]
    tasks += [t.model_copy(update={"request_id": t.request_id[:-1] + "1"}) for t in tasks]
    teachers = {t.request_id: ["a0", "missing"] for t in tasks}
    fit = FastSlowDistilledPipeline.fit_from_teacher
    evaluate = FastSlowDistilledPipeline.evaluate
    folds = []

    def track_fit(self, rows, labels):
        self.fit_groups = {t.request_id.rsplit(":", 1)[0] for t in rows}
        meta = fit(self, rows, labels)
        assert meta["recall_teacher_coverage"] == 0.5
        return meta

    def track_eval(self, rows):
        held = {t.request_id.rsplit(":", 1)[0] for t in rows}
        assert not held & self.fit_groups
        folds.append(held)
        return evaluate(self, rows)

    monkeypatch.setattr(FastSlowDistilledPipeline, "fit_from_teacher", track_fit)
    monkeypatch.setattr(FastSlowDistilledPipeline, "evaluate", track_eval)
    scores = cross_fit_f2_scores(tasks, teachers, catalog, services)
    assert len(folds) == 3 and set(scores) == set(teachers)
    router = CostAwareRouter()
    router.fit(tasks, services, scores, scores)
    assert np.all(router.score_tasks(tasks, services)[0] <= 0)
    assert router.calibrate_threshold(tasks, services, scores, scores)["realized_net_utility"] == 0
    monkeypatch.setattr(services, "is_globally_infeasible", lambda *_: pytest.fail("offline check"))
    f2 = FastSlowDistilledPipeline(catalog, services)
    assert f2.serve_one(_task(0, hard=True))["abstained"]


def test_per_request_latency_and_batch_tpot(monkeypatch):
    import time
    from types import SimpleNamespace
    from agent_sr.serving import latency_bench

    tasks = [_task(i) for i in range(4)]

    def serve_one(task):
        if task is tasks[0]:
            time.sleep(0.04)

    pipeline = SimpleNamespace(serve_one=serve_one)
    stats = benchmark_fast_path_concurrency(tasks, pipeline, (4,))["c4"]
    assert stats["count"] == 4
    assert stats["p99"] - stats["p50"] > 10
    ticks = iter([0, 0.01, 1, 1.05])
    monkeypatch.setattr(latency_bench, "time", SimpleNamespace(perf_counter=lambda: next(ticks)))
    report = benchmark_ttft_and_tpot(
        tasks[:2], lambda ps: [("a", 3), ("b", 7)][:len(ps)], lambda ps: [("x", 1)] * len(ps), (2,)
    )
    assert report["sample_count"] == 2
    assert report["c2"]["tpot_ms"]["mean"] == 10


def test_abstention_preserves_empty_raw_submission():
    services = CatalogServices(CatalogIndex([_item("a0")]))
    case = PublicShoppingBenchCase(case_id="p", task_type="product", query="Vega audio studio")
    actions = iter([
        '{"tool":"filter_catalog","arguments":{"category":"audio","top_k":5}}',
        '{"tool":"stop","arguments":{"abstain":true}}',
    ])
    row, = run_zero_leakage_policy_predictions(
        [case], services, "a2_sft_assisted", mode="single_agent",
        generate_fn=lambda prompts: [(next(actions), 8)],
    )
    assert row["abstained"] and row["termination_reason"] == "abstain"
    assert row["raw_recommended_product_ids"] == ""
    assert row["assisted_recommended_product_ids"] == row["recommended_product_ids"] == "a0"


def test_public_bounds_and_exact_percentage_voucher():
    from agent_sr.serving.shoppingbench_eval import (
        parse_subquery_price_bounds, split_shoppingbench_subqueries, _select_best_external_slate,
    )

    for query in (
        "Find 1. black headphones 2. wireless speakers",
        "1) black headphones 2) wireless speakers",
        "First, black headphones. Second, wireless speakers",
        "both black headphones (price between 5 and 10) and wireless speakers",
        "black headphones along with wireless speakers",
    ):
        assert len(split_shoppingbench_subqueries(query)) == 2
    assert parse_subquery_price_bounds("from PHP 10 to 20") == (1000, 2000)
    assert parse_subquery_price_bounds("above 8 and under 14") == (800, 1400)
    case = PublicShoppingBenchCase(case_id="p", task_type="product", query="audio between 10 and 14")
    parsed = parse_public_query_constraints(case)
    assert (parsed["min_price_cents"], parsed["max_budget_cents"]) == (1000, 1400)
    items = [_item("cheap", price=999), _item("ok", price=1000)]
    services = CatalogServices(CatalogIndex(items))
    assert _select_best_external_slate(items, _task(1), parsed, services, ["cheap"]) == ["ok"]

    case = PublicShoppingBenchCase(
        case_id="v", task_type="voucher",
        query="audio speakers\n\nMy budget is only `10`. It exceeds `5`. "
              "percentage discount of `30%` with a cap of `10`.",
    )
    parsed = parse_public_query_constraints(case)
    assert parsed["coupons"][0].discount_cents == 429
    for cents, expected in [(1428, ["x"]), (1429, [])]:
        item = _item("x", price=cents)
        assert _select_best_external_slate([item], _task(1), parsed, services, ["x"]) == expected


def test_cold_start_and_force_rebuild(tmp_path, monkeypatch):
    import runpy
    from types import SimpleNamespace

    module = runpy.run_path(str(Path(__file__).parents[1] / "scripts/run_phase5_serving_and_external.py"))
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    with pytest.raises(FileNotFoundError):
        module["adapter_sha256"](adapter)
    (adapter / "adapter_model.bin").write_bytes(b"checkpoint")
    args = module["parse_args"]([
        "--output-dir", str(tmp_path), "--shoppingbench-dir", str(tmp_path),
        "--a0-adapter", str(adapter), "--a2-adapter", str(adapter),
    ])
    assert args.latency_tasks == 200
    runner = module["Phase5Runner"](args)
    (tmp_path / "data").mkdir()
    for kind in ("shop", "product", "voucher"):
        (tmp_path / "data" / f"synthesize_{kind}_test.jsonl").write_text(
            json.dumps({"query": "Vega audio studio speakers", "reward": "private"})
        )
    (tmp_path / "resources").mkdir()
    with gzip.open(tmp_path / "resources/documents.jsonl.gz", "wt") as f:
        f.write(json.dumps({"contents": "Vega audio studio speakers", "id": "1", "product": {
            "product_id": "1", "title": "Vega audio studio speakers", "price": 10, "shop_id": "S",
        }}) + "\n")
    runner.encoder = SimpleNamespace(encode=lambda texts: np.ones((len(texts), 3)))
    monkeypatch.setattr(runner, "get_vllm", lambda _: lambda ps: [
        ('{"tool":"stop","arguments":{"abstain":true}}', 2) for _ in ps
    ])
    index = module["DenseCatalogIndex"]
    build = index.build_from_items
    builds = []

    def record(items, **kwargs):
        builds.append(kwargs)
        return build(items, **kwargs)

    monkeypatch.setattr(index, "build_from_items", record)
    runner.stage_shoppingbench_policy()
    out = tmp_path / "shoppingbench"
    assert "reward" not in (out / "public_cases.jsonl").read_text()
    assert len(list(out.glob("predictions_*.jsonl"))) == 5
    assert builds == [dict(model_name=args.embedding_model, batch_size=128, encoder=runner.encoder)]
    (out / "predictions_a2_raw.jsonl").unlink()
    runner.stage_shoppingbench_policy()
    assert (out / "predictions_a2_raw.jsonl").exists() and len(builds) == 1
    args.force = True
    runner.stage_shoppingbench_policy()
    assert len(builds) == 2


def test_five_arm_scoring_uses_one_corpus_scan_and_title_cache(tmp_path, monkeypatch):
    from agent_sr.serving import shoppingbench_scorer

    for directory in ("resources", "data", "working_index"):
        (tmp_path / directory).mkdir()
    gold = {"reward": {"product_id": "gold", "title": ["gold title"]}}
    (tmp_path / "data/synthesize_product_test.jsonl").write_text(json.dumps(gold))
    docs = tmp_path / "resources/documents.jsonl.gz"
    product = {"product_id": "pid", "title": "correct title"}
    with gzip.open(docs, "wt") as stream:
        stream.write(json.dumps({"id": "doc", "product": product}) + "\n")
    (tmp_path / "working_index/working_raw_products.jsonl").write_text("invalid cache")
    row = dict(case_id="sb_product_000", task_type="product", recommended_product_ids="pid")
    with pytest.raises(ValueError, match="duplicate"):
        score_shoppingbench_predictions_isolated([row, row], tmp_path, docs)
    with pytest.raises(ValueError, match="embedding"):
        score_shoppingbench_predictions_isolated([row], tmp_path, docs, allow_lexical_fallback=False)
    for stem in ("fast", "a2", "a0"):
        record = dict(row, raw_recommended_product_ids="")
        (tmp_path / f"predictions_{stem}.jsonl").write_text(json.dumps(record))
    (tmp_path / "predictions_a0_raw.jsonl").write_text(json.dumps(dict(row, recommended_product_ids="doc")))
    encoded, scans = [], []
    open_gz = gzip.open

    def track_scan(*args, **kwargs):
        scans.append(args[0])
        return open_gz(*args, **kwargs)

    class Encoder:
        def encode(self, texts):
            encoded.append(texts)
            return np.ones((len(texts), 2))

    monkeypatch.setattr(gzip, "open", track_scan)
    monkeypatch.setattr(shoppingbench_scorer, "QwenEncoder", lambda _: Encoder())
    shoppingbench_scorer.main([
        "--out-dir", str(tmp_path), "--sb-dir", str(tmp_path), "--expected-cases", "1",
    ])
    report = json.loads((tmp_path / "shoppingbench_official_scores.json").read_text())
    assert scans == [docs] and encoded == [["correct title", "gold title"]]
    assert len(report["arms"]) == 5
    assert report["arms"]["a2_sft_raw"]["overall"]["success_rate"] == 0
    assert report["arms"]["a0_full_rl_raw"]["overall"]["success_rate"] == 1
    assert set(report["comparisons"]) == {
        "a0_raw_vs_a2_raw", "a0_assisted_vs_a2_assisted", "a0_assisted_vs_fast_f1_ext",
    }


def test_single_teacher_pass_and_frozen_router_split(tmp_path, monkeypatch):
    import runpy

    module = runpy.run_path(str(Path(__file__).parents[1] / "scripts/run_phase5_serving_and_external.py"))
    args = module["parse_args"]([
        "--output-dir", str(tmp_path), "--data-dir", str(tmp_path),
        "--a0-adapter", str(tmp_path), "--eval-batch-size", "4",
    ])
    (tmp_path / "adapter_model.safetensors").write_bytes(b"model")
    runner = module["Phase5Runner"](args)
    runner.services = CatalogServices(CatalogIndex([_item(f"a{i}") for i in range(6)]))
    tasks = [_task(i) for i in range(12)]
    monkeypatch.setattr(runner, "load_tasks", lambda split: tasks)
    calls = []

    def policy(prompts):
        calls.append(len(prompts))
        action = [
            '{"tool":"delegate","arguments":{"role":"retrieval"}}',
            '{"tool":"filter_catalog","arguments":{"category":"audio","top_k":5}}',
            '{"tool":"stop","arguments":{"local_ids":["C01"]}}',
        ][(len(calls) - 1) % 3]
        return [(action, 10)] * len(prompts)

    monkeypatch.setattr(runner, "get_vllm", lambda _: policy)
    runner.stage_collect_router_train()
    pairs = json.loads((tmp_path / "router_train_pairs.json").read_text())
    assert sum(calls) == 3 * len(tasks)
    assert set(pairs["teacher_selected_skus"]) == set(pairs["task_ids"])
    assert not set(pairs["fit_task_ids"]) & set(pairs["hold_task_ids"])
    _, f1_router, f2_router, meta = runner.trained_tiers
    assert f1_router is not f2_router
    for key in ("router_f1_a0", "router_f2_a0"):
        assert meta[key]["train_count"] == len(pairs["fit_task_ids"])
        assert meta[key]["calibration"]["holdout_count"] == len(pairs["hold_task_ids"])

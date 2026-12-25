import json
import runpy
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import polars as pl
import pytest

from agent_sr.agents.inner_loop import InnerLoopRunner
from agent_sr.data.sft_sampler import OpenAIAPIPolicy, SFTSampler
from agent_sr.data.task_generator import TaskGenerator
from agent_sr.environment.bundle_solver import solve_exact_bundle
from agent_sr.environment.shopping_env import ShoppingEnv
from agent_sr.schemas import CatalogItem, CouponRule, HardConstraints


def catalog(n):
    return [CatalogItem(sku_id=str(i), parent_asin=str(i // 2), title=f"Widget {i}",
                        category=f"Cat{i % 4}", brand=f"Brand{i % 13}", price_cents=100 + i,
                        attributes={"model": str(i)}, evidence_id=str(i), snapshot_version="v1")
            for i in range(n)]


@pytest.mark.parametrize("budget", [49, 50, 100, 201, 500])
@pytest.mark.parametrize("size", [1, 2])
def test_exact(budget, size):
    items = catalog(20)
    constraints = HardConstraints(required_categories=("Cat0", "Cat1")[:size],
        max_budget_cents=budget, target_slate_size=size,
        coupons=(CouponRule(coupon_id="SAVE", min_spend_cents=116, discount_cents=66),))
    # Empty scores disable dominance pruning. Remove the budget and category
    # domain reductions by comparing with exhaustive enumeration as well.
    from itertools import combinations
    prices = []
    for group in combinations(items, size):
        if len({i.parent_asin for i in group}) != size or not set(
                constraints.required_categories) <= {i.category for i in group}:
            continue
        cost = sum(i.price_cents for i in group)
        prices.append(cost - 66 if cost >= 116 else cost)
    for scores in (None, {}):
        result = solve_exact_bundle(items, constraints, scores)
        assert result.feasible == (min(prices) <= budget)
        if result.feasible:
            assert result.final_price_cents == min(prices)


def test_scale():
    items = catalog(20000)
    start = perf_counter()
    assert solve_exact_bundle(items, HardConstraints(target_slate_size=3)).feasible
    assert perf_counter() - start < .1
    start = perf_counter()
    splits = TaskGenerator(items).generate_dataset(200)
    assert perf_counter() - start < 1
    tasks = sum(splits.values(), [])
    assert len(tasks) == 200
    for task in tasks:
        assert "budget" in task.query and "Brand" in task.query
        assert all(c in task.query for c in task.hard_constraints.required_categories)
        if task.request_id.startswith("L4"):
            assert "SAVE" in task.query


def test_concurrent_resume(tmp_path, monkeypatch):
    items = catalog(24)
    tasks = TaskGenerator(items).generate_dataset(12, {"L5": 1}, (1, 0, 0))["train"]
    env = ShoppingEnv(items)
    sampler = SFTSampler(env, InnerLoopRunner(env))
    calls = []
    def create(**kwargs):
        calls.append(kwargs)
        assert kwargs["extra_body"] == {"thinking": {"type": "enabled"}, "reasoning_effort": "low"}
        if len(calls) == 1:
            raise TimeoutError()
        content = "bad" if len(calls) == 2 else '{"tool":"stop","arguments":{"abstain":true}}'
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=3,
                                  prompt_cache_hit_tokens=4, prompt_cache_miss_tokens=6))
    monkeypatch.setattr("agent_sr.data.sft_sampler.time.sleep", lambda _: None)
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    policy = OpenAIAPIPolicy("deepseek-flash", effort="low", client=client)
    assert policy.act(env.reset(tasks[0])).tool == "invalid"
    path = tmp_path / "out.jsonl"
    assert sampler.collect(tasks, policy, path, concurrency=4, target_kept=5)["kept"] == 5
    with path.open("a") as stream:
        stream.write('{"request_id":')
    assert sampler.collect(tasks, policy, path, resume=True, max_workers=4)["kept"] == 7
    assert sampler.collect(tasks, policy, path, resume=True)["total"] == 0
    assert [json.loads(line)["request_id"] for line in path.read_text().splitlines()] == [
        t.request_id for t in tasks]
    assert policy.usage == dict(api_calls=14, errors=2, prompt_tokens=130, completion_tokens=39,
                                prompt_cache_hit_tokens=52, prompt_cache_miss_tokens=78)
    usd = (52 * .003 + 78 * .15 + 39 * .60) / 1e6
    assert policy.estimate_cost()["usd"] == pytest.approx(usd)
    assert policy.estimate_cost(True)["rmb"] == pytest.approx(usd * 2 * 7.2)


def test_pipeline(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[1] / "scripts/prepare_real_datasets.py"
    external = tmp_path / "eval_external/shoppingbench"
    external.mkdir(parents=True)
    (external / "test.json").write_text("[]")
    raw = tmp_path / "raw"
    (raw / "esci").mkdir(parents=True)
    for name in ("examples", "products"):
        pl.DataFrame(dict(product_id=["x","y"], split=["train","test"], esci_label=["E","S"])
                     ).write_parquet(raw / f"esci/shopping_queries_dataset_{name}.parquet")
    meta = raw / "reviews/raw/meta_categories"
    meta.mkdir(parents=True)
    for idx, cat in enumerate(("Appliances", "Electronics", "Home_and_Kitchen")):
        folder = raw / "reviews/benchmark" / ("0core" if idx == 0 else "5core") / "rating_only"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{cat}.csv").write_text("user_id,parent_asin,timestamp,rating\n" +
            "".join(f"user,{cat},{i},5\n" for i in range(20)))
        (meta / f"meta_{cat}.jsonl").write_text(json.dumps(dict(parent_asin=cat,
            title=cat, price="$1.23", details={"Brand":"A", "Model":"B"})) + "\n")
    monkeypatch.setattr("sys.argv", [str(script), "--data-dir", str(tmp_path), "--n-tasks", "20"])
    runpy.run_path(str(script), run_name="__main__")
    out = tmp_path / "processed/track_b_reviews"
    assert pl.read_parquet(out / "catalog.parquet")["price_cents"].to_list() == [123]*3
    times = [pl.read_parquet(out / f"{name}.parquet")["timestamp"] for name in ("train","val","test")]
    assert times[0].max() < times[1].min() <= times[1].max() < times[2].min()

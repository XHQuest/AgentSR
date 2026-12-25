import json
import math
from collections import Counter

import polars as pl
import pytest

from agent_sr.agents.inner_loop import InnerLoopRunner, RuleMockPolicy, call
from agent_sr.data.cleaners import (
    clean_esci_dataframe, clean_reviews_temporal_split, load_shoppingbench_external, scan_reviews,
)
from agent_sr.data.sft_sampler import SFTSampler
from agent_sr.data.task_generator import TaskGenerator, base_task_id
from agent_sr.environment.bundle_solver import solve_exact_bundle
from agent_sr.environment.shopping_env import ShoppingEnv
from agent_sr.evaluation.gates import run_regression_gates
from agent_sr.evaluation.metrics import (
    category_entropy, evaluate_trajectories, exact_at_k, hr_at_k, mrr_at_k, ndcg_at_k,
    paired_bootstrap_ci, recall_at_k, tail_coverage,
)
from agent_sr.harness.replay import replay_environment
from agent_sr.schemas import CatalogItem, TrajectoryTrace


@pytest.fixture
def items():
    return [
        CatalogItem(sku_id=f"{c}{i}", parent_asin=f"{c}{i}", title=c, category=c,
                    price_cents=p, brand="B", attributes={"model": str(i), "color": str(i % 2)},
                    evidence_id=f"{c}{i}", snapshot_version="v1")
        for c in ("cup", "tea", "plate") for i, p in enumerate([100, 103, 108, 140])
    ]


def test_global_time_and_history(tmp_path):
    events = pl.DataFrame(dict(user_id=["a"] * 7, parent_asin=["p"] * 5 + ["q"] * 2,
                               timestamp=[5, 2, 2, 1, 4, 4, 5],
                               text=["future", "x", "y", "old", "val", "q1", "q2"]))
    items = pl.DataFrame(dict(parent_asin=["p", "q"], price=["$1,234.56", "2"],
                              rating_number=[100, 200]))
    events.write_ndjson(tmp_path / "reviews.jsonl")
    items.write_parquet(tmp_path / "items.parquet")
    result = clean_reviews_temporal_split(scan_reviews(tmp_path / "reviews.jsonl"),
                                          scan_reviews(tmp_path / "items.parquet"), 2, 4)
    assert result["catalog"]["price_cents"].to_list() == [123456]
    assert result["catalog"]["popularity"].to_list() == [3]
    assert "rating_number" not in result["catalog"]
    for split, times in [("train", [1, 2, 2]), ("val", [4]), ("test", [5])]:
        assert result[split]["timestamp"].to_list() == times
        for row in result[split].to_dicts():
            assert all(h["timestamp"] < row["timestamp"] and h["text"] != "future"
                       for h in row["history"])
    assert [len(h) for h in result["train"]["history"]] == [0, 1, 1]
    assert len(result["test"]["history"][0]) == 4


def test_esci_and_external(tmp_path, items):
    df = clean_esci_dataframe(pl.DataFrame(dict(query=["q"] * 4, product_id=list("1234"),
                              esci_label=list("ESCI"), split=["train", "test"] * 2)))
    assert df["gain"].to_list() == [1, .1, .01, 0]
    assert df["split"].to_list() == ["train", "test"] * 2
    task = TaskGenerator(items).generate_dataset(1, {"L1": 1})["train"][0]
    outside = tmp_path / "data.jsonl"
    outside.write_text(task.model_dump_json())
    with pytest.raises(ValueError):
        load_shoppingbench_external(outside)
    folder = tmp_path / "eval_external"
    folder.mkdir()
    path = folder / "tasks.jsonl"
    path.symlink_to(outside)
    with pytest.raises(ValueError):
        load_shoppingbench_external(path)
    path.unlink()
    path.write_text(task.model_dump_json())
    external = load_shoppingbench_external(path)
    env = ShoppingEnv(items)
    with pytest.raises(ValueError):
        SFTSampler(env, InnerLoopRunner(env)).collect(external, RuleMockPolicy(), tmp_path / "sft")
    path.write_text(json.dumps(dict(task.model_dump(), split="train")))
    with pytest.raises(ValueError):
        load_shoppingbench_external(path)


def test_certificates_and_groups(items):
    generator = TaskGenerator(items)
    splits = generator.generate_dataset()
    assert splits == generator.generate_dataset()
    levels = Counter()
    seen = {}
    for split, tasks in splits.items():
        for task in tasks:
            base = base_task_id(task)
            assert seen.setdefault(base, split) == split
            level = base.split(":")[0]
            levels[level] += 1
            h = task.hard_constraints
            sol = solve_exact_bundle(items, h)
            assert sol.status == "INFEASIBLE" if level == "L5" else sol.feasible
            if level == "L1":
                assert len(h.required_attributes) == 1
            if level == "L2":
                assert len(h.required_attributes) >= 2 and h.max_budget_cents is not None
            if level in {"L3", "L4"}:
                assert 2 <= h.target_slate_size == len(h.required_categories) <= 3
            if level == "L4":
                assert h.coupons and h.excluded_attributes
    assert levels == dict(L1=20, L2=20, L3=25, L4=20, L5=15)
    assert len(seen) < 100
    assert {k for group in generator.hard_negatives.values() for k in group} == {
        "same_brand_wrong_model", "over_budget_1_5_pct", "bundle_over_budget"
    }


class Reject:
    def act(self, state):
        return call("stop", local_ids=["unknown"])


@pytest.mark.parametrize("mode", ["multi_agent", "single_agent"])
def test_sft_verified_only(items, tmp_path, mode):
    tasks = TaskGenerator(items).generate_dataset(4, {"L1": .5, "L5": .5}, (1, 0, 0))["train"]
    env = ShoppingEnv(items)
    sampler = SFTSampler(env, InnerLoopRunner(env))
    path = tmp_path / "data.jsonl"
    assert sampler.collect(tasks, Reject(), path, mode)["kept"] == 0
    assert not path.read_text()
    leak = tasks[0].model_copy(update={"history_timestamps": [1]})
    assert sampler.collect(tasks + [leak], RuleMockPolicy(), path, mode)["kept"] == 4
    for line in path.read_text().splitlines():
        record = json.loads(line)
        trace = TrajectoryTrace.model_validate(record["trace"])
        assert replay_environment(trace, env).matched
        assert trace.final_state.abstained == trace.task.request_id.startswith("L5:")
        messages = record["messages"]
        assert all(m["label"] == -100 for m in messages if m["role"] != "assistant")
        roles = {m["agent_role"] for m in messages if m["role"] == "assistant"}
        assert roles == ({"single_agent"} if mode == "single_agent" else {"planner", "retrieval", "ranking"})


def test_track_c(items):
    task = TaskGenerator(items).generate_dataset(1, {"L1": 1})["train"][0]
    runner = InnerLoopRunner(ShoppingEnv(items))
    traces = [runner.run(task, policy) for policy in (RuleMockPolicy(), Reject())]
    result = evaluate_trajectories(traces, {task.request_id: task}, q_min=0)
    assert result["verified_success_rate"] == result["raw_violation_rate"] == .5
    assert result["hallucinated_sku_rate"] == .5
    assert result["post_verifier_violation_rate"] == 0
    assert evaluate_trajectories(traces, {task.request_id: task}, q_min=1)["verified_success_rate"] == 0


def test_ranking_and_paired_clusters():
    assert ndcg_at_k([0, 1], [1, 0]) == pytest.approx(1 / math.log2(3))
    assert mrr_at_k([False, True]) == exact_at_k([.1, 1]) == .5
    assert hr_at_k(["a"], "a") == 1
    assert recall_at_k(["a"], ["a", "b"]) == tail_coverage(["a"], ["a", "b"]) == .5
    assert category_entropy(["a", "b"]) == pytest.approx(math.log(2))
    args = ([1, 0, 1, 0], [0, 1, 0, 1], ["a", "a", "b", "b"])
    ci = paired_bootstrap_ci(*args)
    assert ci == paired_bootstrap_ci(*args) == dict(mean_diff=0, ci_low=0, ci_high=0, p_value=1)
    assert paired_bootstrap_ci(*args[:2])["ci_low"] < 0
    with pytest.raises(ValueError):
        paired_bootstrap_ci([1], [])


def test_gates():
    baseline = dict(ndcg=1, category_entropy=1)
    report = dict(ndcg=.995, category_entropy=.95, post_hard_violation=0,
                  post_hallucinated_sku=0, replay_pass_rate=1, leakage_count=0)
    assert run_regression_gates(report, baseline) == (True, [])
    for key, value in dict(ndcg=.994, category_entropy=.949, post_hard_violation=.1,
                           post_hallucinated_sku=.1, replay_pass_rate=.99,
                           leakage_count=1, fast_p99_ms=151).items():
        passed, failures = run_regression_gates({**report, key: value}, baseline)
        assert not passed and len(failures) == 1
    assert not run_regression_gates({}, baseline)[0]

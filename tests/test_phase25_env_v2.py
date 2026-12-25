import json
import math

import pytest

from agent_sr.agents.inner_loop import call
from agent_sr.data.hard_challenge import (
    generate_hard_challenge_slice,
    synthesize_v2_compat_sft_records,
)
from agent_sr.data.task_generator import base_task_id
from agent_sr.environment.bundle_solver import solve_exact_bundle
from agent_sr.environment.reward import composite_reward, compute_quality_components
from agent_sr.environment.shopping_env import ShoppingEnv
from agent_sr.evaluation.gates import RegressionGateConfig, run_regression_gates
from agent_sr.evaluation.metrics import evaluate_trajectories, paired_cluster_sign_test
from agent_sr.harness.replay import replay_environment, replay_observation
from agent_sr.harness.sensors import DeterministicHarness
from agent_sr.ranking.fast_path import (
    StructuredFastPathPipeline,
    evaluate_fast_path_track_c,
)
from agent_sr.retrieval import CatalogIndex
from agent_sr.retrieval.services import CatalogServices
from agent_sr.schemas import CatalogItem, HardConstraints, ShoppingTask, TrajectoryTrace
from agent_sr.training.hf_eval import evaluate_hf_policy_batched
from agent_sr.training.sft_dataset import (
    format_episode_messages,
    initial_messages,
    observation_message,
)


def item(sku, title="Studio headphones", price=1200, cat="audio", brand="Vega"):
    return CatalogItem(
        sku_id=sku,
        parent_asin=sku,
        title=title,
        category=cat,
        brand=brand,
        price_cents=price,
        attributes={"color": "blue"},
        evidence_id=sku,
        snapshot_version="v1",
    )


def task(key="train:1:0", **kwargs):
    kwargs.setdefault("hard_constraints", HardConstraints(max_budget_cents=2000))
    return ShoppingTask(request_id=key, query="Vega studio headphones", request_timestamp=1, **kwargs)


def tool(env, name, **kwargs):
    role = (
        "ranking"
        if name in {"rank_candidates", "solve_bundle", "verify_slate", "score_candidates"}
        else "retrieval"
    )
    assert not env.step(call("delegate", role=role)).terminated
    return env.step(call(name, **kwargs))


def test_split_metadata_stripped_from_reward_and_prompt():
    t = task()
    tagged = t.model_copy(update={"soft_preferences": {"split": "test", "base_task_id": "hidden"}})
    env = ShoppingEnv([item("a")])
    env.reset(t)
    tool(env, "get_items", sku_ids=["a"])
    state = env.step(call("stop", local_ids=["C01"])).state
    reward = composite_reward(state, t, env.catalog.items)
    assert reward == composite_reward(state, tagged, [item("a")])
    assert composite_reward(state, tagged, env.catalog.items, reward_mode="v2_rl") == pytest.approx(
        reward + 0.25
    )
    assert compute_quality_components([item("a")], tagged)[1]["soft"] is None
    for version in ("v1", "v2"):
        prompt = initial_messages(tagged, "multi_agent", version)
        assert prompt == initial_messages(t, "multi_agent", version)
        assert "split" not in str(prompt)


def test_relevance_solver_beats_cheapest_filler():
    items = [item("a", "Fuse", 50, "parts", "Generic"), item("b")]
    for version, expected in [("v1", "C01"), ("v2", "C02")]:
        env = ShoppingEnv(items, env_version=version)
        env.reset(task())
        tool(env, "get_items", sku_ids=["a", "b"])
        assert tool(env, "solve_bundle").state.selected_local_ids == [expected]
    h = task().hard_constraints
    assert solve_exact_bundle(items, h, {}).selected_sku_ids == ["a"]
    assert solve_exact_bundle(items, h, {"a": 1, "b": 1}).selected_sku_ids == ["a"]
    with pytest.raises(ValueError):
        solve_exact_bundle(items, h, {"a": math.inf})


def test_v2_observation_exposes_stable_local_ids_and_missing_categories():
    env = ShoppingEnv([item("a"), item("b", cat="books")], env_version="v2")
    env.reset(
        task(
            hard_constraints=HardConstraints(
                required_categories=("audio", "books"), target_slate_size=2
            )
        )
    )
    first = tool(env, "get_items", sku_ids=["a"])
    obs = first.observation
    assert obs["items"][0]["local_id"] == "C01"
    obs["items"][0]["attributes"].update(split="test", esci_label="E", ground_truth=1)
    msg = observation_message(obs, first.state.model_dump(), 1, "multi_agent", "v2")
    data = json.loads(msg["content"])
    assert data["missing_categories"] == ["books"]
    assert data["items"][0] == {
        "id": "C01",
        "title": "Studio headphones",
        "cat": "audio",
        "brand": "Vega",
        "price_cents": 1200,
        "attrs": {"color": "blue"},
        "score": 1.0,
    }
    assert tool(env, "get_items", sku_ids=["b", "a"]).state.sku_to_local_id == {"a": "C01", "b": "C02"}


def test_rank_candidates_is_permutation_sensitive():
    env = ShoppingEnv([item("a"), item("b")], env_version="v2")
    env.reset(task())
    tool(env, "get_items", sku_ids=["a", "b"])
    for first, second in [("C01", "C02"), ("C02", "C01")]:
        result = tool(env, "rank_candidates", local_ids=[first, first, second])
        assert result.observation["ranked_shortlist"] == [first, second]
        assert result.state.selected_local_ids == [first]
        assert result.state.retrieval_scores[second]["rank_candidates"] == pytest.approx(
            1 / math.log2(3)
        )


def test_terminal_stop_grace_at_zero_remaining_calls():
    env = ShoppingEnv([item("a")], env_version="v2")
    env.reset(task(max_tool_calls=1))
    last = tool(env, "lexical_search", query="studio")
    assert last.state.remaining_calls == 0 and not last.terminated
    snap = env.snapshot()
    assert env.step(call("stop", local_ids=["C01"])).state.termination_reason == "submit"
    env.restore(snap)
    invalid = env.step(call("delegate", role="ranking"))
    assert invalid.state.termination_reason == "budget"
    assert invalid.state.violations == [{"code": "BUDGET_EXHAUSTED"}]


def test_structured_fast_path_f1_and_mandatory_latency_gate():
    services = CatalogServices(CatalogIndex([item("a"), item("b", price=1900)]))
    t = task()
    state, _, post = StructuredFastPathPipeline(services).run(t)
    assert not post and state.sku_to_local_id == {"a": "C01", "b": "C02"}
    verifier = DeterministicHarness(t.hard_constraints)
    assert verifier.verify_slate(state, state.selected_local_ids).valid
    del state.sku_to_local_id["a"]
    assert not verifier.verify_slate(state, state.selected_local_ids).valid
    result = evaluate_fast_path_track_c([t], services.catalog, services=services, mode="f1_structured")
    assert result["per_task_scores"] == {t.request_id: 1.0}
    report = {
        "post_hallucinated_sku": 0,
        "post_hard_violation": 0,
        "replay_pass_rate": 1,
        "leakage_count": 0,
        "ndcg_drop_pct": 0,
        "entropy_drop_pct": 0,
    }
    for extra in ({}, {"fast_p99_ms": math.nan}, {"fast_p99_ms": math.inf}):
        passed, failures = run_regression_gates(
            report | extra, {}, RegressionGateConfig(require_fast_p99=True)
        )
        assert not passed and "fast_p99_ms required and must be within limit" in failures


def test_hard_challenge_and_compat_sft_zero_leakage():
    services = CatalogServices(
        CatalogIndex(
            [
                item(str(n), price=600 + n * 100, cat=c, brand=b)
                for n, (c, b) in enumerate(
                    (c, b) for c in ("audio", "books", "tools") for b in ("Vega", "Echo", "Sun")
                )
            ]
        )
    )
    forbidden = {base_task_id(task())}
    hard = generate_hard_challenge_slice(services, forbidden, 6, 4, 4)
    assert len(hard) == 14 and forbidden.isdisjoint(map(base_task_id, hard))
    assert len({t.query for t in hard[:6]}) == 6
    for t in hard:
        h = t.hard_constraints
        assert "split" not in t.soft_preferences
        assert services.is_globally_infeasible(h) == t.request_id.startswith("L5-Hard:")
        if t.request_id.startswith("L5-Hard:"):
            assert h.max_budget_cents >= 500
            assert solve_exact_bundle(list(services.items_map.values()), h).status == "INFEASIBLE"
        if t.request_id.startswith("L4-Hard:"):
            assert h.excluded_attributes and h.coupons[0].coupon_id == "SAVE"
    assert sum(bool(t.hard_constraints.coupons) for t in hard[-4:]) == 2
    with pytest.raises(AssertionError):
        synthesize_v2_compat_sft_records(services, [task(soft_preferences={"split": "val"})])
    with pytest.raises(AssertionError):
        synthesize_v2_compat_sft_records(services, hard)
    train = [task(), task("train:2:0", hard_constraints=HardConstraints(max_budget_cents=1))]
    records = synthesize_v2_compat_sft_records(services, train, 2)
    assert [r["request_id"] for r in records["multi_agent"]] == [
        r["request_id"] for r in records["single_agent"]
    ]
    for mode, rows in records.items():
        assert len(rows) == 2
        for row in rows:
            trace = TrajectoryTrace.model_validate(row["trace"])
            env = ShoppingEnv(services.catalog, services=services, env_version="v2")
            assert replay_environment(trace, env).matched and replay_observation(trace, env).matched
            assert (
                evaluate_trajectories([trace], {trace.task.request_id: trace.task}, 0.25)[
                    "verified_success_rate"
                ]
                == 1
            )
            messages = format_episode_messages(row, obs_version="v2")
            assert messages[1:] == row["messages"]
            if mode == "single_agent":
                assert "delegate" not in str(messages)


def test_double_replay_on_v2_retained_traces():
    outputs = iter(
        [
            call("lexical_search", query="studio"),
            call("rank_candidates", local_ids=["C01"]),
            call("verify_slate", local_ids=["C01"]),
            call("stop", local_ids=["C01"]),
        ]
    )

    def generate(prompts):
        return [next(outputs).model_dump_json(exclude={"tokens"})] * len(prompts)

    result = evaluate_hf_policy_batched(
        [task(str(n)) for n in range(4)],
        CatalogIndex([item("a")]),
        "single_agent",
        env_version="v2",
        obs_version="v2",
        retain_full_traces=4,
        generate_fn=generate,
    )
    assert result["overall"]["replay_checked"] == 4
    assert result["overall"]["replay_pass_rate"] == result["overall"]["verified_success_rate"] == 1


def test_shaping_eviction_and_cluster_flips():
    env = ShoppingEnv([item(str(i)) for i in range(65)], env_version="v2", process_shaping=True)
    env.reset(task())
    first = tool(env, "lexical_search", query="studio", top_k=100)
    assert len(first.state.candidate_pool) == 25 and first.step_shaping_reward > 0
    tool(env, "rank_candidates", local_ids=["C01"])
    result = tool(env, "get_items", sku_ids=list(env.catalog.items)[25:])
    assert len(result.state.candidate_pool) == 48 and "C01" in result.state.candidate_pool
    assert env.step(call("stop", local_ids=["C01"])).step_shaping_reward == 0
    assert paired_cluster_sign_test([1.0, 1.0, 1.0], [0.0, 0.0, 0.0], ["a", "a", "b"]) == {
        "mean_diff": 1.0,
        "nonzero_clusters": 2,
        "exact_or_mc_p_value": 0.5,
    }


def test_vllm_adapter_batch_contract(monkeypatch):
    import sys
    from types import SimpleNamespace

    from agent_sr.training.hf_eval import BatchedVLLMPolicy

    class FakeLLM:
        def __init__(self, **config):
            assert config["enable_lora"] and config["max_lora_rank"] == 32
            assert config["dtype"] == "bfloat16" and config["enforce_eager"]

        def generate(self, prompts, params, lora_request, use_tqdm):
            assert params.temperature == 0 and params.max_tokens == 90
            assert lora_request == ("policy", 1, "adapter")
            return [
                SimpleNamespace(outputs=[SimpleNamespace(text=p, token_ids=[1, 2])]) for p in prompts
            ]

    monkeypatch.setitem(
        sys.modules, "vllm", SimpleNamespace(LLM=FakeLLM, SamplingParams=SimpleNamespace)
    )
    monkeypatch.setitem(
        sys.modules, "vllm.lora.request", SimpleNamespace(LoRARequest=lambda *args: args)
    )
    policy = BatchedVLLMPolicy("model", "adapter", max_new_tokens=90)
    assert policy(["a", "b"]) == [("a", 2), ("b", 2)]


def test_compat_continues_existing_adapter(tmp_path):
    from types import SimpleNamespace

    from peft import LoraConfig, get_peft_model
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from agent_sr.training.sft_trainer import SFTConfig, train_lora_sft

    cfg = Qwen3Config(
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        intermediate_size=32,
        max_position_embeddings=32,
    )
    source = tmp_path / "source"
    base = get_peft_model(Qwen3ForCausalLM(cfg), LoraConfig(r=2, target_modules=["q_proj"]))
    base.save_pretrained(source, save_embedding_layers=False)
    rows = [{"input_ids": [1, 2, 3], "labels": [-100, 2, 3], "attention_mask": [1] * 3}] * 3
    tokenizer = SimpleNamespace(pad_token_id=0, save_pretrained=lambda path: None)
    metrics = train_lora_sft(
        rows,
        rows[:1],
        "",
        tmp_path / "result",
        SFTConfig(device="cpu", batch_size=1, grad_accum=2, gradient_checkpointing=False),
        (Qwen3ForCausalLM(cfg), tokenizer),
        adapter_dir=source,
        max_steps=3,
    )
    assert metrics["optimizer_steps"] == 3 and len(metrics["history"]) == 2
    assert json.loads((tmp_path / "result/adapter_config.json").read_text())["r"] == 2


def test_indexed_ties_dense_cache_witnesses_and_fallback():
    from types import SimpleNamespace

    import numpy as np

    rows = [item(f"s{i:03d}", "Studio" if i > 5 else "Other", 1500 - i) for i in range(80)]
    catalog = CatalogIndex(rows)
    scores = catalog.index.get_scores(["studio"])
    naive = [(k, float(v)) for k, v in zip(catalog.items, scores) if v > 0]
    assert list(catalog.search("studio", 5).items()) == sorted(naive, key=lambda x: (-x[1], x[0]))[:5]
    calls = []

    def encode(texts):
        calls.extend(texts)
        return np.array([[1.0, 0.0]])

    dense = SimpleNamespace(search=lambda q, top_k: ([["s004"]], [[0.8]]))
    service = CatalogServices(catalog, dense, encode)
    for _ in range(2):
        assert service.dense_search("studio", category="audio") == {"s004": 0.8}
    assert len(calls) == 1 and calls[0].startswith("Instruct: ")
    hits = service.structured_filter("studio", "audio", 2000, {"brand": "Vega"}, 8)
    assert set(hits) == {f"s{i:03d}" for i in (6, 7, 8, 9, 76, 77, 78, 79)}
    from agent_sr.agents.inner_loop import InnerLoopRunner

    t = task(max_steps=2)
    policy = SimpleNamespace(
        act=lambda s: (
            call("delegate", role="retrieval") if not s.step else call("lexical_search", query="studio")
        )
    )
    trace = InnerLoopRunner(ShoppingEnv(catalog, env_version="v2")).run(t, policy)
    metrics = evaluate_trajectories([trace], {t.request_id: t}, catalog_map=catalog.items)
    assert metrics["delivered_success_rate"] == 1 and metrics["verified_success_rate"] == 0
    assert metrics["unique_sku_count"] == metrics["top_bundle_repeat_rate"] == 1


def test_runner_cpu_replay_audit_and_report(tmp_path, monkeypatch):
    import importlib.util
    from pathlib import Path

    script = Path(__file__).parents[1] / "scripts/run_phase25_rebaseline.py"
    spec = importlib.util.spec_from_file_location("phase25_cli", script)
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    monkeypatch.setattr(cli, "load_catalog", lambda _: CatalogIndex([item("a")]))
    monkeypatch.setattr(
        cli,
        "BatchedHFPolicy",
        lambda *args: (
            lambda prompts: (
                [call("stop", abstain=True).model_dump_json(exclude={"tokens"})] * len(prompts)
            )
        ),
    )
    tasks = tmp_path / "track_c_tasks"
    tasks.mkdir()
    for split in cli.SPLITS:
        t = task(split, hard_constraints=HardConstraints(max_budget_cents=10))
        (tasks / f"{split}.jsonl").write_text(t.model_dump_json() + "\n")
    ref = tmp_path / "reference"
    ref.mkdir()
    (ref / "track_a.json").write_text(json.dumps({"LightGBM": {"NDCG@10": 0.9}}))
    out = tmp_path / "output"
    cli.main(
        [
            "--backend",
            "hf",
            "--data-dir",
            str(tmp_path),
            "--phase1-dir",
            str(ref),
            "--output-dir",
            str(out),
            "--stages",
            "eval_fast,eval_frozen,eval_compat,replay_audit,report",
        ]
    )
    summary = json.loads((out / "phase25_summary.json").read_text())
    assert set(summary["test"]["comparisons"]) == {"s1_frozen", "s2_v2", "f1"}
    assert summary["test"]["gates"]["a2_s1_v2"]["passed"]
    assert (out / "phase25_report.md").exists()


def test_expert_abstains_only_after_retrieval_filter_and_failed_solve(monkeypatch):
    from agent_sr.data.hard_challenge import EnvV2ExpertPolicy

    services = CatalogServices(CatalogIndex([item("a"), item("b", cat="books")]))
    negatives = [
        task("train:budget:0", hard_constraints=HardConstraints(max_budget_cents=1)),
        task(
            "train:pair:0",
            hard_constraints=HardConstraints(
                target_slate_size=2, required_categories=("audio", "books"), max_budget_cents=2000
            ),
        ),
    ]
    env = ShoppingEnv(services.catalog, services=services, env_version="v2")
    with monkeypatch.context() as patch:

        def forbidden(*args):
            pytest.fail("expert consulted the global oracle during action selection")

        patch.setattr(services, "is_globally_infeasible", forbidden)
        for t in negatives:
            expert = EnvV2ExpertPolicy(services, t)
            state = env.reset(t)
            while not state.terminated:
                state = env.step(expert.act(state)).state
            assert state.abstained

    records = synthesize_v2_compat_sft_records(services, negatives)
    for rows in records.values():
        assert len(rows) == len(negatives)
        for record in rows:
            trace = TrajectoryTrace.model_validate(record["trace"])
            assert trace.final_state.abstained and trace.final_state.tool_calls_used >= 2
            tools = [a.tool for a in trace.actions if a.tool != "delegate"]
            assert tools[0] in ("dense_search", "lexical_search")
            assert "filter_catalog" in tools[:-2]
            assert tools[-2:] == ["solve_bundle", "stop"]
            assert trace.steps[-2].observation["status"] == "INFEASIBLE"
            assert not trace.steps[-2].state.selected_local_ids


def test_faiss_and_observation_version_routing(tmp_path, monkeypatch):
    import importlib.util
    from pathlib import Path

    script = Path(__file__).parents[1] / "scripts/run_phase25_rebaseline.py"
    spec = importlib.util.spec_from_file_location("phase25_routing", script)
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    monkeypatch.setattr(cli, "load_catalog", lambda _: CatalogIndex([item("a")]))
    args = [
        "--phase1-dir",
        str(tmp_path),
        "--output-dir",
        str(tmp_path.parent / "phase25-output"),
        "--backend",
        "hf",
        "--embedding-model",
        "local-encoder",
    ]
    assert not cli.parse_args(args).use_faiss
    index = tmp_path / "faiss"
    index.mkdir()
    (index / "meta.json").write_text("{}")
    assert not cli.parse_args(args + ["--no-faiss"]).use_faiss
    monkeypatch.setattr(cli.DenseCatalogIndex, "load", lambda path: path)
    monkeypatch.setattr(cli, "QwenEncoder", lambda name: name)
    runner = cli.Runner(cli.parse_args(args))
    assert runner.services.dense_index == index
    assert runner.services.query_encoder == "local-encoder"
    seen = []
    monkeypatch.setattr(runner, "needed", lambda _: True)
    monkeypatch.setattr(runner, "tasks", lambda *_: [task()])
    monkeypatch.setattr(cli, "save", lambda *_: None)
    monkeypatch.setattr(cli, "release_memory", lambda: None)
    monkeypatch.setattr(cli, "BatchedHFPolicy", lambda *_: object())

    def evaluate(*args, **kwargs):
        seen.append((kwargs["env_version"], kwargs["obs_version"]))
        return {}

    monkeypatch.setattr(cli, "evaluate_hf_policy_batched", evaluate)
    runner.eval_frozen()
    runner.eval_compat()
    assert seen == [("v2", "v1")] * 6 + [("v2", "v2")] * 6


def test_descriptive_hard_clauses_and_price_floor():
    from agent_sr.data.hard_challenge import evaluate_clause_retrieval, product_clauses
    from agent_sr.retrieval.catalog import tokenize

    rows = []
    for cat, title in [
        ("audio", "adjustable studio stereo headphones"),
        ("gadgets", "portable battery charger travel"),
        ("lighting", "compact folding reading lamp"),
    ]:
        for n, brand in enumerate(["Budget", "Nova", "Luna", "Echo", "Vega"]):
            rows.append(
                item(cat + brand, f"{brand} {cat} {title}", 1 if not n else 950 + n * 50, cat, brand)
            )
    services = CatalogServices(CatalogIndex(rows))
    tasks = generate_hard_challenge_slice(services, set(), 8, 8, 0)
    for t in tasks:
        clauses = product_clauses(t.query)
        assert len(clauses) == len(t.hard_constraints.required_categories)
        assert clauses[0].startswith(t.soft_preferences["brand"] + " ")
        assert t.soft_preferences["brand"] != "Budget"
        for n, clause in enumerate(clauses):
            words = tokenize(clause)[int(n == 0) :]
            assert 3 <= len(words) <= 4
            assert all(len(w) >= 4 and w.isalnum() for w in words)
            assert set(words).isdisjoint(
                {i.category for i in rows} | {i.brand.casefold() for i in rows}
            )
    assert evaluate_clause_retrieval(tasks, services)["count"] == 16


def test_vllm_generation_reserves_completion_tokens(monkeypatch):
    import sys
    from types import SimpleNamespace

    from agent_sr.training.hf_eval import BatchedVLLMPolicy

    class Engine:
        def __init__(self, **config):
            assert config["max_model_len"] == 3072

        def get_tokenizer(self):
            return SimpleNamespace(encode=lambda text, **kw: list(text.encode()))

        def generate(self, prompts, params, **kwargs):
            ids = prompts[0]["prompt_token_ids"]
            assert len(ids) + params.max_tokens == 3072
            assert bytes(ids).startswith(b"task") and bytes(ids).endswith(b"newest")
            return [SimpleNamespace(outputs=[SimpleNamespace(text="ok", token_ids=[1])])]

    monkeypatch.setitem(
        sys.modules, "vllm", SimpleNamespace(LLM=Engine, SamplingParams=SimpleNamespace)
    )
    monkeypatch.setitem(sys.modules, "vllm.lora.request", SimpleNamespace(LoRARequest=None))
    assert BatchedVLLMPolicy("model")(["task<|im_start|>assistant" + "x" * 4000 + "newest"]) == [
        ("ok", 1)
    ]


def test_compat_windows_keep_every_action_and_mask_all_observations():
    from agent_sr.training.sft_dataset import (
        build_compat_windows,
        format_episode_messages,
        tokenize_masked_chat,
    )

    class ByteTokenizer:
        def encode(self, text, add_special_tokens=False):
            return list(text.encode())

    services = CatalogServices(CatalogIndex([item(str(i)) for i in range(10)]))
    records = synthesize_v2_compat_sft_records(services, [task()], 1)
    for rows in records.values():
        row = rows[0]
        messages = format_episode_messages(row, obs_version="v2")
        full = tokenize_masked_chat(messages, ByteTokenizer(), max_length=100000)
        windows = list(build_compat_windows(row, ByteTokenizer()))
        assert len(windows) > 1 and all(len(w["labels"]) <= 3072 for w in windows)
        expected = bytes(v for v in full["labels"] if v != -100)
        actual = bytes(v for w in windows for v in w["labels"] if v != -100)
        assert actual == expected and b'"stop"' in actual and b"candidate_count" not in actual

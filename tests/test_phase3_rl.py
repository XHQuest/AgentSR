import json
from pathlib import Path

import numpy as np
import pytest
import torch

from agent_sr.agents.inner_loop import call
from agent_sr.environment.shopping_env import ShoppingEnv
from agent_sr.retrieval import CatalogIndex
from agent_sr.retrieval.services import CatalogServices
from agent_sr.rl import (
    FAILURE_TAXONOMY_CODES,
    NativeGRPOTrainer,
    OuterLoopCurriculumSampler,
    RLConfig,
    StratifiedTaskSampler,
    assert_zero_eval_overlap,
    classify_trajectory_failure,
    collect_step_rollouts,
    compute_decision_anchor_hash,
    compute_gigpo_advantages,
    compute_masked_grpo_loss,
    compute_rank_grpo_loss,
    summarize_train_mining,
    tokenize_rl_trajectory,
)
from agent_sr.schemas import CatalogItem, HardConstraints, ShoppingTask
from agent_sr.training.hf_eval import truncate_chatml_prompt_whole_turns
from agent_sr.training.sft_dataset import generation_prompt, initial_messages, observation_message


class ByteTokenizer:
    pad_token_id = 0
    eos_token_id = 1
    eos_token = "\x01"

    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return list(text.encode("utf-8"))

    def save_pretrained(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)
        (Path(path) / "tokenizer_config.json").write_text("{}")


def make_item(sku: str, *, cat: str = "audio", price: int = 1200, brand: str = "Vega", title: str | None = None):
    return CatalogItem(
        sku_id=sku,
        parent_asin=sku,
        title=title or f"{brand} {cat} studio item {sku}",
        category=cat,
        brand=brand,
        price_cents=price,
        attributes={"color": "blue"},
        evidence_id=sku,
        snapshot_version="v1",
    )


def make_task(
    req_id: str = "L3:t1:0",
    *,
    cats: tuple[str, ...] = ("audio", "cables"),
    budget: int = 4000,
    size: int = 2,
):
    return ShoppingTask(
        request_id=req_id,
        query="Vega studio audio and cables bundle",
        request_timestamp=10,
        hard_constraints=HardConstraints(
            max_budget_cents=budget,
            required_categories=list(cats),
            target_slate_size=size,
        ),
    )


def test_v2_lite_observation_compact_and_sensor_masking():
    items = [
        make_item("s1", cat="audio", price=1200),
        make_item("s2", cat="cables", price=500),
        make_item("s3", cat="audio", price=1500),
    ]
    catalog = CatalogIndex(items)
    services = CatalogServices(catalog)
    env = ShoppingEnv(catalog, services=services, env_version="v2", process_shaping=True)
    t = make_task()
    env.reset(t)

    # System prompt in v2_lite matches v1 when include_rank_tool=False.
    assert initial_messages(t, "multi_agent", "v2_lite") == initial_messages(t, "multi_agent", "v1")
    assert "rank_candidates" in initial_messages(
        t, "multi_agent", "v2_lite", include_rank_tool=True
    )[0]["content"]

    # Delegate turn should NOT dump candidate items or internal shaping keys.
    res_del = env.step(call("delegate", role="retrieval"))
    msg_del = json.loads(
        observation_message(
            res_del.observation, vars(env.state), len(env.state.candidate_pool), "multi_agent", "v2_lite"
        )["content"]
    )
    assert "items" not in msg_del
    assert "process_potential" not in msg_del
    assert "step_shaping_reward" not in msg_del
    assert msg_del["missing_categories"] == ["audio", "cables"]

    # Retrieval turn includes compact items with local IDs ("id": "C01") and updates missing_categories.
    res_ret = env.step(call("filter_catalog", category="audio", top_k=5))
    msg_ret = json.loads(
        observation_message(
            res_ret.observation, vars(env.state), len(env.state.candidate_pool), "multi_agent", "v2_lite"
        )["content"]
    )
    assert len(msg_ret["items"]) == 2
    assert msg_ret["items"][0]["id"] == "C01"
    assert "attrs" not in msg_ret["items"][0]
    assert msg_ret["missing_categories"] == ["cables"]

    # Sensor ablation (sensor_feedback=False) strips missing_categories and masks violation codes.
    bad_res = env.step(call("stop", local_ids=["C01"]))
    msg_masked = json.loads(
        observation_message(
            bad_res.observation,
            vars(env.state),
            len(env.state.candidate_pool),
            "multi_agent",
            "v2_lite",
            sensor_feedback=False,
        )["content"]
    )
    assert "missing_categories" not in msg_masked
    assert msg_masked["violations"] == [{"code": "CONSTRAINT_FAILED"}]


def test_whole_turn_chatml_truncation_never_splits_tags():
    tok = ByteTokenizer()
    t = make_task()
    msgs = initial_messages(t, "multi_agent", "v2_lite")
    for idx in range(6):
        msgs.append({"role": "assistant", "content": json.dumps({"tool": "delegate", "arguments": {"role": "retrieval"}})})
        msgs.append({"role": "tool", "content": json.dumps({"status": "OK", "turn": idx, "pad": "x" * 120})})
    prompt = generation_prompt(msgs)
    full_ids = tok.encode(prompt)
    budget = int(len(full_ids) * 0.62)
    truncated_ids = truncate_chatml_prompt_whole_turns(prompt, tok.encode, budget)
    assert len(truncated_ids) <= budget
    decoded = bytes(truncated_ids).decode("utf-8")
    assert decoded.startswith("<|im_start|>system\n")
    assert decoded.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    # Every non-final <|im_start|> block must close with <|im_end|>.
    assert decoded.count("<|im_start|>") == decoded.count("<|im_end|>") + 1


def test_prewarm_queries_and_category_none_filter_and_witness_eviction():
    items = [make_item(f"a_{i:02d}", cat="audio", price=100 + i * 10, brand="Anker") for i in range(55)]
    items.append(make_item("cable_witness", cat="cables", price=200, brand="Belkin", title="plain cord"))
    catalog = CatalogIndex(items)

    calls = []

    class FakeDense:
        def search(self, vectors, top_k=20):
            n = len(vectors)
            return [["a_00", "cable_witness"][:top_k]] * n, np.ones((n, min(2, top_k)), dtype=np.float32)

    class FakeEncoder:
        def encode(self, texts):
            calls.append(list(texts))
            return np.ones((len(texts), 4), dtype=np.float32)

    services = CatalogServices(catalog, dense_index=FakeDense(), query_encoder=FakeEncoder())
    assert services.prewarm_queries(["q1", "q2", "q1"]) == 2
    assert len(calls) == 1 and len(calls[0]) == 2
    assert calls[0][0].endswith("Query: q1") and calls[0][1].endswith("Query: q2")
    assert services.prewarm_queries(["q2"]) == 0
    assert services.dense_search("q1", top_k=2)
    assert len(calls) == 1  # Hit cache without extra GPU call!

    # category=None with case-insensitive brand filter + unknown category safety.
    hits = services.structured_filter("studio", None, 5000, {"brand": "anker"}, top_k=5)
    assert hits and all(catalog.items[k].brand == "Anker" for k in hits)
    assert services.structured_filter("studio", "UnknownCat", 5000, {}, top_k=5) == {}

    # Witness-safe candidate pool eviction (>48 items): low-lexical-overlap witness in required category "cables" survives!
    t = ShoppingTask(
        request_id="L3:evict:0",
        query="Anker audio studio item",
        request_timestamp=1,
        hard_constraints=HardConstraints(
            max_budget_cents=600,
            required_categories=["audio", "cables"],
            target_slate_size=2,
        ),
    )
    env = ShoppingEnv(catalog, services=services, env_version="v2")
    env.reset(t)
    env.step(call("delegate", role="retrieval"))
    env.step(call("get_items", sku_ids=["cable_witness"]))
    for start in (0, 25):
        env.step(call("delegate", role="retrieval"))
        env.step(call("get_items", sku_ids=[f"a_{i:02d}" for i in range(start, start + 25)]))
    assert len(env.state.candidate_pool) == 48
    pool_skus = {v["sku_id"] for v in env.state.candidate_pool.values()}
    assert "cable_witness" in pool_skus
    assert env.solve().feasible


def test_upgraded_rl_math_and_tokenization():
    # 1) Episode-action balanced loss reduction & token_weights + chunked fused logprobs equivalence.
    from agent_sr.rl.grpo_trainer import _selected_token_logprobs

    raw_a = torch.randn(2, 7, 19, requires_grad=True)
    raw_b = raw_a.detach().clone().requires_grad_(True)
    t_ids = torch.randint(0, 19, (2, 6))
    lp_chunked = _selected_token_logprobs(raw_a, t_ids, chunk_size=3)
    lp_naive = torch.log_softmax(raw_b[:, :-1, :].float(), dim=-1).gather(-1, t_ids.unsqueeze(-1)).squeeze(-1)
    assert torch.allclose(lp_chunked, lp_naive, atol=1e-5)
    lp_chunked.sum().backward()
    lp_naive.sum().backward()
    assert torch.allclose(raw_a.grad, raw_b.grad, atol=1e-5)

    logits = torch.zeros(2, 6, 8, requires_grad=True)
    new_lp = logits.log_softmax(-1)[:, :, 0]
    old_lp = new_lp.detach()
    mask = torch.tensor([[True, False, False, False, False, False], [True, True, True, True, True, False]])
    adv = torch.tensor([1.0, -1.0])
    loss, stats = compute_masked_grpo_loss(
        new_lp, old_lp, old_lp, adv, mask, reduction="episode_action_mean"
    )
    loss.backward()
    assert torch.isfinite(loss)
    # Row 0 single active token should have 5x per-token gradient magnitude of Row 1's 5 active tokens.
    g0 = logits.grad[0, 0].norm().item()
    g1 = logits.grad[1, 0].norm().item()
    assert g0 == pytest.approx(5.0 * g1, rel=1e-4)
    assert (logits.grad[~mask] == 0).all()

    # 2) Decision anchor hash isolates distinct request_ids; normalize_combined bounds range.
    env = ShoppingEnv([make_item("s1"), make_item("s2", cat="cables")])
    s_a = env.reset(make_task("L3:reqA:0"))
    s_b = env.reset(make_task("L3:reqB:0"))
    assert compute_decision_anchor_hash(s_a) != compute_decision_anchor_hash(s_b)
    comb_adv, meta = compute_gigpo_advantages(
        [-1.0, 1.5, 2.0],
        [
            [{"anchor_hash": "h0", "reward": 0.0}, {"anchor_hash": "h1", "reward": -1.0}],
            [{"anchor_hash": "h0", "reward": 0.1}, {"anchor_hash": "h1", "reward": 1.4}],
            [{"anchor_hash": "h0", "reward": 0.2}, {"anchor_hash": "h2", "reward": 1.8}],
        ],
        normalize_combined=True,
    )
    assert meta["anchor_coverage"] > 0.5
    assert all(-5.0 <= v <= 5.0 for row in comb_adv for v in row)

    # 3) Group-standardized Rank-GRPO returns zero gradient on tied rewards and finite KL.
    r_new = torch.zeros((2, 6), requires_grad=True)
    r_ref = torch.ones((2, 6)) * 0.2
    tied_loss, tied_stats = compute_rank_grpo_loss(
        r_new,
        r_new.detach(),
        [[(0, 2), (3, 5)], [(0, 2), (3, 5)]],
        [[1.0, 0.5], [1.0, 0.5]],
        ref_logprobs=r_ref,
        kl_coef=0.05,
        group_standardize=True,
    )
    assert tied_stats["kl"] > 0
    tied_loss.backward()
    assert torch.isfinite(r_new.grad).all()

    # 4) tokenize_rl_trajectory masks shared branch prefix turns and locates "C01"/"C02" spans.
    tok = ByteTokenizer()
    t = make_task()
    messages = initial_messages(t, "multi_agent", "v2_lite", include_rank_tool=True)
    messages.append(
        {
            "role": "assistant",
            "content": '{"tool":"delegate","arguments":{"role":"ranking"}}',
            "trainable": False,
            "turn_idx": 0,
        }
    )
    messages.append({"role": "tool", "content": '{"status":"OK"}'})
    messages.append(
        {
            "role": "assistant",
            "content": '{"tool":"rank_candidates","arguments":{"local_ids":["C02","C01"]}}',
            "trainable": True,
            "turn_idx": 1,
            "rank_items": [("C02", 0.8), ("C01", -0.8)],
        }
    )
    ex = tokenize_rl_trajectory(
        messages, [1.5, 0.75], tok, max_length=2048, extract_rank_spans=True
    )
    assert ex is not None
    assert sum(ex["token_weights"]) == pytest.approx(1.0)
    assert len(ex["rank_spans"]) == 2
    for sp_start, sp_end in ex["rank_spans"]:
        assert all(ex["loss_mask"][sp_start:sp_end])
        target_bytes = bytes(ex["input_ids"][sp_start + 1 : sp_end + 1]).decode("utf-8")
        assert target_bytes in ("C02", "C01")


def test_native_grpo_trainer_dual_adapter_and_branching_cpu(tmp_path):
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen2Config, Qwen2ForCausalLM

    items = [
        make_item("s1", cat="audio", price=1000),
        make_item("s2", cat="cables", price=500),
        make_item("s3", cat="audio", price=1800),
    ]
    catalog = CatalogIndex(items)
    services = CatalogServices(catalog)
    tasks = [make_task(f"L3:train_{i}:0") for i in range(6)]
    sampler = StratifiedTaskSampler(tasks, seed=42)

    base_cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    torch.manual_seed(42)
    base = Qwen2ForCausalLM(base_cfg)
    lora_cfg = LoraConfig(
        r=4,
        lora_alpha=8,
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "v_proj"],
    )
    peft_model = get_peft_model(base, lora_cfg, adapter_name="default")
    init_dir = tmp_path / "init_sft"
    peft_model.save_pretrained(init_dir, selected_adapters=["default"])
    tok = ByteTokenizer()
    tok.save_pretrained(init_dir)

    peft_model.load_adapter(init_dir, adapter_name="ref_sft", is_trainable=False)
    peft_model.set_adapter("default")
    ref_before = {
        k: v.detach().clone() for k, v in peft_model.named_parameters() if "ref_sft" in k
    }
    default_before = {
        k: v.detach().clone() for k, v in peft_model.named_parameters() if "default" in k
    }
    assert ref_before and default_before

    def scripted_sample_fn(prompts: list[str], seed: int) -> list[tuple[str, int]]:
        outs = []
        for idx, p in enumerate(prompts):
            variant = (seed + idx) % 3
            if '"active_role":"retrieval"' in p:
                cat = "audio" if "audio" in p and '"candidate_count":0' in p else "cables"
                act = {"tool": "filter_catalog", "arguments": {"category": cat, "top_k": 5}}
            elif '"active_role":"ranking"' in p:
                ordered = ["C01", "C03", "C02"] if variant == 0 else ["C02", "C01"]
                act = {"tool": "solve_bundle", "arguments": {"local_ids": ordered}}
            elif '"selected_local_ids":["' in p:
                tail = p.rsplit('"selected_local_ids":', 1)[-1]
                arr = json.loads(tail.split("}", 1)[0].split(',"applied_coupon_id"')[0])
                act = (
                    {"tool": "stop", "arguments": {"local_ids": arr}}
                    if variant != 2
                    else {"tool": "stop", "arguments": {"local_ids": ["C01"]}}
                )
            elif '"candidate_count":0' in p or '"missing_categories":[' in p:
                act = {"tool": "delegate", "arguments": {"role": "retrieval"}}
            else:
                act = {"tool": "delegate", "arguments": {"role": "ranking"}}
            text = json.dumps(act, separators=(",", ":"))
            outs.append((text, len(text)))
        return outs

    rl_cfg = RLConfig(
        algorithm="rank_grpo",
        mode="multi_agent",
        include_rank_tool=True,
        steps=2,
        prompts_per_step=2,
        group_size=3,
        branch_k=2,
        micro_batch_size=4,
        max_length=2048,
        gradient_checkpointing=False,
        device="cpu",
    )
    trainer = NativeGRPOTrainer(
        "unused-tiny",
        init_dir,
        catalog,
        services,
        rl_cfg,
        custom_model_and_tokenizer=(peft_model, tok),
        custom_sample_fn=scripted_sample_fn,
    )
    out_dir = tmp_path / "r3_ckpt"
    summary = trainer.train(sampler, out_dir)

    assert summary["completed_steps"] == 2
    assert summary["last_step"]["branch_episodes"] > 0
    assert summary["last_step"]["raw_rank_spans"] > 0
    assert summary["last_step"]["rank_spans"] > 0
    assert (out_dir / "adapter_config.json").is_file()
    assert not (out_dir / "_live_lora").exists()

    # Verify ref_sft adapter remained 100% frozen while default adapter updated!
    for k, v in peft_model.named_parameters():
        if "ref_sft" in k:
            assert torch.equal(v.detach(), ref_before[k])
    changed = any(
        not torch.equal(v.detach(), default_before[k])
        for k, v in peft_model.named_parameters()
        if "default" in k
    )
    assert changed


def test_outer_loop_failure_taxonomy_and_curriculum_zero_leakage():
    items = [make_item("s1", cat="audio", price=1200), make_item("s2", cat="cables", price=600)]
    catalog = CatalogIndex(items)
    services = CatalogServices(catalog)
    train_t = [make_task(f"L3:tr_{i}:0") for i in range(10)]
    eval_t = [make_task(f"L3:ev_{i}:0") for i in range(4)]
    assert_zero_eval_overlap(train_t, eval_t)
    with pytest.raises(ValueError, match="leakage"):
        assert_zero_eval_overlap(train_t, [make_task("L3:tr_0:1")])

    # Build one failed (missing category) trace and one passing trace.
    cfg = RLConfig(device="cpu")
    from agent_sr.rl.grpo_trainer import RLRolloutEpisode

    ep_fail = RLRolloutEpisode(train_t[0], catalog, services, cfg, 42)
    ep_fail.advance(('{"tool":"delegate","arguments":{"role":"retrieval"}}', 10))
    ep_fail.advance(('{"tool":"filter_catalog","arguments":{"category":"audio","top_k":5}}', 12))
    ep_fail.advance(('{"tool":"stop","arguments":{"local_ids":["C01"]}}', 10))
    fin_fail = ep_fail.finalize()

    ep_pass = RLRolloutEpisode(train_t[1], catalog, services, cfg, 42)
    ep_pass.advance(('{"tool":"delegate","arguments":{"role":"retrieval"}}', 10))
    ep_pass.advance(('{"tool":"filter_catalog","arguments":{"category":"audio","top_k":5}}', 12))
    ep_pass.advance(('{"tool":"delegate","arguments":{"role":"retrieval"}}', 10))
    ep_pass.advance(('{"tool":"filter_catalog","arguments":{"category":"cables","top_k":5}}', 12))
    ep_pass.advance(('{"tool":"delegate","arguments":{"role":"ranking"}}', 10))
    ep_pass.advance(('{"tool":"solve_bundle","arguments":{}}', 8))
    sel = ep_pass.env.state.selected_local_ids
    ep_pass.advance((json.dumps({"tool": "stop", "arguments": {"local_ids": sel}}), 12))
    fin_pass = ep_pass.finalize()

    assert classify_trajectory_failure(fin_fail["trace"], train_t[0], services) in FAILURE_TAXONOMY_CODES
    assert classify_trajectory_failure(fin_pass["trace"], train_t[1], services) is None

    report = summarize_train_mining(
        train_t[:2],
        [fin_fail["trace"], fin_pass["trace"]],
        {train_t[0].request_id: [-1.0, 1.2, -0.5], train_t[1].request_id: [1.5, 1.5, 1.5]},
        services,
    )
    assert report["train_pass_count"] == 1 and report["train_fail_count"] == 1
    assert train_t[0].request_id in report["high_variance_task_ids"]

    curriculum = OuterLoopCurriculumSampler(
        train_t,
        [train_t[0]],
        [train_t[0]],
        [train_t[1]],
        seed=42,
    )
    batch = curriculum.sample_batch(8)
    assert len(batch) == 8


def test_phase35_audit_fixes_coupon_persistence_sd_floor_and_stratified_replay(monkeypatch):
    import sys
    from types import SimpleNamespace
    from agent_sr.schemas import CouponRule
    from agent_sr.training.hf_eval import BatchedVLLMPolicy, _stratified_replay_indices
    from agent_sr.rl.anchor_state import standardized

    # 1) Env v2 solve_bundle coupon persistence when stop omits coupon_id on the exact solved slate!
    items = [
        make_item("s1", cat="audio", price=1600),
        make_item("s2", cat="cables", price=1400),
    ]
    catalog = CatalogIndex(items)
    services = CatalogServices(catalog)
    t = ShoppingTask(
        request_id="L4:coup:0",
        query="Vega audio and cables bundle",
        request_timestamp=1,
        hard_constraints=HardConstraints(
            max_budget_cents=1200,
            required_categories=["audio", "cables"],
            target_slate_size=2,
            coupons=[CouponRule(coupon_id="SAVE", min_spend_cents=2800, discount_cents=2000)],
        ),
    )
    env = ShoppingEnv(catalog, services=services, env_version="v2")
    env.reset(t)
    env.step(call("delegate", role="retrieval"))
    env.step(call("get_items", sku_ids=["s1", "s2"]))
    env.step(call("delegate", role="ranking"))
    sol_res = env.step(call("solve_bundle"))
    assert sol_res.observation["feasible"] is True
    assert env.state.applied_coupon_id == "SAVE"
    solved_ids = list(env.state.selected_local_ids)
    # Submitting exact solved_ids with coupon_id=None in Env v2 preserves "SAVE" and succeeds!
    stop_res = env.step(call("stop", local_ids=solved_ids))
    assert stop_res.terminated and env.state.termination_reason == "submit"
    assert env.state.applied_coupon_id == "SAVE"
    assert env.reward() > 1.0

    # 2) Micro-cost variance attenuation & zero intra-trajectory repeated-anchor self-collision!
    micro_adv = standardized([1.5, 1.5, 1.5, 1.4925], sd_floor=0.10)
    assert micro_adv is not None and max(abs(x) for x in micro_adv) < 0.10
    same_rows = [
        [{"anchor_hash": "same", "turn_idx": 0, "reward": 0.0}, {"anchor_hash": "same", "turn_idx": 1, "reward": 1.0}]
        for _ in range(4)
    ]
    g_adv, g_meta = compute_gigpo_advantages(
        [1.0, 1.0, 1.0, 1.0],
        same_rows,
        gamma=0.95,
        sd_floor=0.10,
        require_cross_trajectory=True,
    )
    assert all(abs(v) < 1e-8 for row in g_adv for v in row)
    assert g_meta["anchor_coverage"] == 0.0

    # 3) Stratified replay covers all levels (L3-Hard, L4-Hard, L5-Hard).
    hard_tasks = (
        [make_task(f"L3-Hard:a{i}:0") for i in range(10)]
        + [make_task(f"L4-Hard:b{i}:0") for i in range(10)]
        + [make_task(f"L5-Hard:c{i}:0") for i in range(10)]
    )
    idxs = _stratified_replay_indices(hard_tasks, 9)
    picked_lvls = {hard_tasks[i].request_id.split(":", 1)[0] for i in idxs}
    assert picked_lvls == {"L3-Hard", "L4-Hard", "L5-Hard"}

    # 4) BatchedVLLMPolicy.sample passes distinct per-request seeds to vLLM!
    seen_seeds = []

    class FakeEngine:
        def __init__(self, **kw):
            pass

        def get_tokenizer(self):
            return SimpleNamespace(encode=lambda s, **kw: list(s.encode()))

        def generate(self, prompts, params, **kw):
            assert isinstance(params, list) and len(params) == len(prompts)
            seen_seeds.extend(p.seed for p in params)
            return [SimpleNamespace(outputs=[SimpleNamespace(text="{}", token_ids=[1, 2])]) for _ in prompts]

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=FakeEngine, SamplingParams=SimpleNamespace))
    monkeypatch.setitem(sys.modules, "vllm.lora.request", SimpleNamespace(LoRARequest=None))
    pol = BatchedVLLMPolicy("m")
    pol.sample(["p1", "p1", "p1", "p1"], seed=42)
    assert len(set(seen_seeds)) == 4


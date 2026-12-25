import json
import runpy
from pathlib import Path

import pytest
import torch
from test_schemas_and_contracts import item, task

from agent_sr.agents.inner_loop import InnerLoopRunner, RuleMockPolicy, SingleAgentWrapper
from agent_sr.data.sft_sampler import _compact_trace_dict, _messages, _SingleAgentMock
from agent_sr.environment.shopping_env import ShoppingEnv
from agent_sr.retrieval import CatalogIndex
from agent_sr.training import (SFTConfig, build_sft_example, compare_policies,
                               evaluate_hf_policy_batched, format_episode_messages,
                               split_by_base_task, tokenize_masked_chat, train_lora_sft)
from agent_sr.training.sft_dataset import generation_prompt
from agent_sr.training.sft_trainer import masked_loss


class ByteTokenizer:
    pad_token_id = 0

    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return list(text.encode())

    def save_pretrained(self, path):
        (path / "tokenizer_config.json").write_text("{}")


def demonstration(mode):
    catalog = CatalogIndex([item(str(i)) for i in range(12)])
    policy = RuleMockPolicy() if mode == "multi_agent" else SingleAgentWrapper(_SingleAgentMock())
    shopping = task().model_copy(update={"request_id": "L1:example:0"})
    trace = InnerLoopRunner(ShoppingEnv(catalog)).run(shopping, policy)
    record = dict(request_id=shopping.request_id, mode=mode, trace=_compact_trace_dict(trace),
                  messages=list(_messages(trace, mode)))
    return catalog, shopping, record


@pytest.mark.parametrize("mode", ["multi_agent", "single_agent"])
def test_every_token_and_live_prompt(mode):
    catalog, shopping, record = demonstration(mode)
    messages = format_episode_messages(record)
    assert "L1:example" not in str(messages)
    example = build_sft_example(record, ByteTokenizer(), 20000)
    ids = example["input_ids"]
    expected = [-100] * len(ids)
    turns = []
    for i, msg in enumerate(messages):
        if msg["role"] == "assistant":
            prompt = generation_prompt(messages[:i])
            turns.append((prompt, msg["content"]))
            start = len(prompt.encode())
            assert bytes(ids[:start]).decode() == prompt
            target = list((msg["content"] + "<|im_end|>").encode())
            assert ids[start:start + len(target)] == target
            expected[start:start + len(target)] = target
    assert example["labels"] == expected
    assert example["attention_mask"] == [1] * len(ids)
    assert any(json.loads(m["content"])["candidate_count"] == 10
               for m in messages if m["role"] == "tool")
    assert ("delegate" in [json.loads(t[1])["tool"] for t in turns]) == (mode == "multi_agent")
    with pytest.raises(ValueError):
        tokenize_masked_chat(messages, ByteTokenizer(), len(turns[0][0]) + 1)

    def generate(prompts):
        prompt, answer = turns.pop(0)
        assert prompts == [prompt] * 5
        return [answer] * 5

    tasks = [shopping.model_copy(update={"request_id": f"L{i}:example:0"}) for i in range(1, 6)]
    result = evaluate_hf_policy_batched(tasks, catalog, mode, generate_fn=generate)
    assert not turns
    assert result["overall"]["format_valid_rate"] == 1
    assert result["overall"]["verified_success_rate"] == 1
    assert result["overall"]["avg_steps"] == len(record["trace"]["steps"])
    assert result["overall"]["model_turns"] == 5 * (len(messages) - 2) // 2
    assert set(result["by_level"]) == {f"L{i}" for i in range(1, 6)}
    assert all(m["count"] == 1 for m in result["by_level"].values())
    other = {**result, "per_task_scores": dict.fromkeys(reversed(result["per_task_scores"]), 0)}
    assert compare_policies(result, other) == dict(mean_diff=1, ci_low=1, ci_high=1, p_value=0)
    with pytest.raises(ValueError):
        compare_policies(result, {**other, "per_task_scores": {}})


def test_group_split():
    rows = [dict(request_id=f"L1:{i}:{j}") for j in range(3) for i in range(40)]
    train, val = split_by_base_task(rows)
    assert len(val) == 6 and len(train) == 114
    assert {r["request_id"].rsplit(":", 1)[0] for r in train}.isdisjoint(
        r["request_id"].rsplit(":", 1)[0] for r in val)
    assert val[::-1] == split_by_base_task(rows[::-1])[1]


def test_invalids_and_shrinking_batch():
    tasks = [task(max_steps=i).model_copy(update={"request_id": f"L{i}:a:0"}) for i in (1, 2)]
    outputs = iter([["bad", '{"tool":"stop","arguments":{}}'],
                    ['{"tool":"solve_bundle","arguments":{}}']])
    result = evaluate_hf_policy_batched(tasks, CatalogIndex([item()]), "multi_agent",
                                        generate_fn=lambda prompts: next(outputs))
    assert result["overall"]["format_valid_rate"] == pytest.approx(1 / 3)
    assert result["overall"]["raw_action_errors"] == dict(invalid_json=1, bad_tool_args=1,
                                                          wrong_role=1)


def test_masked_next_token_gradients():
    logits = torch.randn(1, 6, 10, requires_grad=True)
    loss, _, count = masked_loss(logits, torch.tensor([[-100, -100, 3, 4, -100, -100]]))
    loss.backward()
    assert count == 2
    assert logits.grad.abs().sum(-1).ne(0).tolist() == [[False, True, True, False, False, False]]


def test_cpu_lora(tmp_path):
    from peft import PeftModel
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(7)
    cfg = Qwen3Config(vocab_size=32, hidden_size=16, num_hidden_layers=1,
                      num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                      intermediate_size=32, max_position_embeddings=32)
    base = Qwen3ForCausalLM(cfg)
    original = {k: v.clone() for k, v in base.state_dict().items()}
    rows = [dict(input_ids=[1] * n + [2, 3], labels=[-100] * n + [2, 3],
                 attention_mask=[1] * (n + 2)) for n in (1, 2, 3, 2, 1)]
    metrics = train_lora_sft(rows, rows[:2], "", tmp_path,
                             SFTConfig(device="cpu", epochs=5, grad_accum=2, lr=.01),
                             (base, ByteTokenizer()))
    assert all(p.requires_grad == ("lora_" in k) for k, p in base.named_parameters())
    assert any(p.requires_grad for p in base.parameters())
    assert metrics["optimizer_steps"] == 10
    assert metrics["train_loss"] < metrics["history"][0]["train_loss"]
    assert metrics["val_loss"] < metrics["history"][0]["val_loss"]
    assert 0 <= metrics["val_token_accuracy"] <= 1
    assert json.loads((tmp_path / "train_metrics.json").read_text()) == metrics
    assert (tmp_path / "tokenizer_config.json").exists()
    fresh = Qwen3ForCausalLM(cfg)
    fresh.load_state_dict(original)
    restored = PeftModel.from_pretrained(fresh, tmp_path).eval()
    ids = torch.tensor([[1, 2, 3]])
    torch.testing.assert_close(base.eval()(ids).logits, restored(ids).logits)


def test_runner_resume_and_report(tmp_path):
    runner = runpy.run_path(str(Path(__file__).parents[1] / "scripts/run_phase2_sft.py"))
    result = evaluate_hf_policy_batched([task()], CatalogIndex([item()]), "multi_agent",
                                        generate_fn=lambda prompts: ["bad"])
    for name in ("s1", "s2"):
        adapter = tmp_path / name
        adapter.mkdir()
        for filename in ("adapter_config.json", "adapter_model.safetensors"):
            (adapter / filename).touch()
        (tmp_path / f"eval_{name}.json").write_text(json.dumps(result))
    args = ["--output-dir", str(tmp_path)]
    runner["main"](args)
    assert json.loads((tmp_path / "phase2_summary.json").read_text())["compare"]["mean_diff"] == 0
    assert "95% CI" in (tmp_path / "phase2_report.md").read_text()
    first = (tmp_path / "compare.json").stat().st_mtime_ns
    runner["main"](args)
    assert (tmp_path / "compare.json").stat().st_mtime_ns == first


def test_local_hf_generation_left_padding(tmp_path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    from agent_sr.training import BatchedHFPolicy

    backend = Tokenizer(WordLevel({"<pad>": 0, "<eos>": 1, "cup": 2, "tea": 3},
                                  unk_token="tea"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<pad>",
                                        eos_token="<eos>")
    tokenizer.save_pretrained(tmp_path)
    model = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=4, num_hidden_layers=1, hidden_size=16, num_attention_heads=2,
        head_dim=8, num_key_value_heads=1, intermediate_size=32, eos_token_id=1,
        pad_token_id=0, bos_token_id=1))
    model.save_pretrained(tmp_path)
    policy = BatchedHFPolicy(tmp_path, device="cpu", max_new_tokens=2)
    assert policy.tokenizer.padding_side == "left"
    assert policy(["cup", "tea cup"]) == policy(["cup"]) + policy(["tea cup"])

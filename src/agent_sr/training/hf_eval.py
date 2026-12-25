"""Synchronous batches of independent, budgeted ShoppingEnv episodes."""

import json
from collections import Counter
from pathlib import Path
from typing import Any, Literal

import torch

from ..agents.inner_loop import SingleAgentWrapper
from ..data.task_generator import base_task_id
from ..environment.shopping_env import ShoppingEnv
from ..evaluation.metrics import evaluate_trajectories, paired_bootstrap_ci
from ..harness.guides import ROLE_TOOLS
from ..harness.replay import replay_environment, replay_observation
from ..retrieval import CatalogIndex
from ..retrieval.services import CatalogServices
from ..schemas import CONTRACTS, ShoppingTask, ToolCallAction, TrajectoryTrace
from .sft_dataset import ObsVersion, generation_prompt, initial_messages, observation_message
from .sft_trainer import resolve_device


def truncate_chatml_prompt_whole_turns(
    prompt: str, encode_fn, prompt_budget: int
) -> list[int]:
    """Drop oldest whole (assistant, user/tool) turns without ever splitting ChatML tags."""
    ids = encode_fn(prompt)
    if len(ids) <= prompt_budget:
        return ids
    marker = "<|im_start|>"
    if "<|im_end|>" in prompt:
        raw_blocks = [marker + part if i > 0 or prompt.startswith(marker) else part for i, part in enumerate(prompt.split(marker)) if part]
        if len(raw_blocks) > 3:
            head = raw_blocks[:2]
            tail_gen = raw_blocks[-1]
            middle = raw_blocks[2:-1]
            while len(middle) >= 2:
                middle = middle[2:]
                cand_ids = encode_fn("".join(head + middle) + tail_gen)
                if len(cand_ids) <= prompt_budget:
                    return cand_ids
            for tail_mid in (middle[-1:], []):
                cand_ids = encode_fn("".join(head + tail_mid) + tail_gen)
                if len(cand_ids) <= prompt_budget:
                    return cand_ids
    prefix = prompt.partition("<|im_start|>assistant")[0]
    keep = min(len(encode_fn(prefix)), prompt_budget // 2)
    return ids[:keep] + ids[-(prompt_budget - keep) :]


def extract_dense_queries(outputs: list[Any]) -> list[str]:
    queries = []
    for out in outputs:
        text = out if isinstance(out, str) else out[0]
        if '"dense_search"' not in text:
            continue
        try:
            raw = json.loads(text)
        except json.JSONDecodeError:
            continue
        if isinstance(raw, dict) and raw.get("tool") == "dense_search":
            args = raw.get("arguments")
            if isinstance(args, dict) and isinstance(args.get("query"), str):
                queries.append(args["query"])
    return queries


class BatchedHFPolicy:
    def __init__(self, model_path, adapter_path=None, device="auto", max_new_tokens=96):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = resolve_device(device)
        self.max_new_tokens = max_new_tokens
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side="left")
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(adapter_path or model_path, padding_side="left")
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        kwargs = {
            "dtype": torch.bfloat16 if self.device.type == "cuda" else torch.float32,
            "attn_implementation": "sdpa",
        }
        try:
            model = AutoModelForCausalLM.from_pretrained(model_path, use_kernels=False, **kwargs)
        except TypeError:
            kwargs["torch_dtype"] = kwargs.pop("dtype")
            model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
        if adapter_path:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter_path)
        self.model = model.to(self.device).eval()

    @torch.inference_mode()
    def __call__(self, prompts):
        batch = self.tokenizer(
            prompts,
            padding=True,
            add_special_tokens=False,
            return_token_type_ids=False,
            return_tensors="pt",
        ).to(self.device)
        output = self.model.generate(
            **batch,
            use_cache=True,
            do_sample=False,
            max_new_tokens=self.max_new_tokens,
            pad_token_id=self.tokenizer.pad_token_id,
            temperature=None,
            top_p=None,
            top_k=None,
        )
        generated = output[:, batch.input_ids.size(1) :].tolist()
        texts = self.tokenizer.batch_decode(generated, skip_special_tokens=True)
        return [
            (text, len(ids) - ids.count(self.tokenizer.pad_token_id))
            for text, ids in zip(texts, generated, strict=True)
        ]


class BatchedVLLMPolicy:
    def __init__(
        self,
        model_path,
        adapter_path=None,
        max_new_tokens=96,
        gpu_memory_utilization=0.45,
        max_model_len=3072,
        *,
        enable_lora: bool | None = None,
        max_loras: int = 4,
    ):
        from vllm import LLM, SamplingParams

        self._SamplingParams = SamplingParams
        self.max_new_tokens = max_new_tokens
        use_lora = bool(adapter_path) if enable_lora is None else enable_lora
        self.model = LLM(
            model=str(model_path),
            dtype="bfloat16",
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            enable_lora=use_lora,
            max_loras=max_loras,
            max_lora_rank=32,
            enforce_eager=True,
        )
        self.prompt_budget = max_model_len - max_new_tokens
        self.params = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)
        self.adapter = None
        if adapter_path is not None:
            self.set_adapter(adapter_path, lora_name="policy", lora_int_id=1)

    def set_adapter(self, adapter_path, lora_name: str = "policy", lora_int_id: int = 1):
        if adapter_path is None:
            self.adapter = None
            return
        from vllm.lora.request import LoRARequest

        self.adapter = LoRARequest(lora_name, int(lora_int_id), str(adapter_path))

    def _prepare_prompts(self, prompts):
        if hasattr(self.model, "get_tokenizer"):
            tokenizer = self.model.get_tokenizer()
            encode_fn = lambda s: tokenizer.encode(s, add_special_tokens=False)
            return [
                {"prompt_token_ids": truncate_chatml_prompt_whole_turns(p, encode_fn, self.prompt_budget)}
                for p in prompts
            ]
        return prompts

    def __call__(self, prompts):
        prepared = self._prepare_prompts(prompts)
        outputs = self.model.generate(prepared, self.params, lora_request=self.adapter, use_tqdm=False)
        return [(o.outputs[0].text, len(o.outputs[0].token_ids)) for o in outputs]

    def sample(
        self,
        prompts,
        *,
        temperature: float = 0.9,
        top_p: float = 0.95,
        max_tokens: int | None = None,
        seed: int | None = None,
    ):
        prepared = self._prepare_prompts(prompts)
        eff_top_p = top_p if temperature > 0 else 1.0
        eff_max_tok = max_tokens or self.max_new_tokens
        if seed is not None:
            base_seed = int(seed)
            params: Any = [
                self._SamplingParams(
                    temperature=temperature,
                    top_p=eff_top_p,
                    max_tokens=eff_max_tok,
                    seed=base_seed + idx * 1009,
                )
                for idx in range(len(prepared))
            ]
        else:
            params = self._SamplingParams(
                temperature=temperature,
                top_p=eff_top_p,
                max_tokens=eff_max_tok,
            )
        outputs = self.model.generate(prepared, params, lora_request=self.adapter, use_tqdm=False)
        return [(o.outputs[0].text, len(o.outputs[0].token_ids)) for o in outputs]


class _Episode:
    def __init__(
        self,
        task,
        catalog,
        mode,
        seed,
        services,
        env_version,
        obs_version,
        retain,
        *,
        sensor_feedback: bool = True,
        include_rank_tool: bool = False,
    ):
        self.env = ShoppingEnv(catalog, services=services, env_version=env_version)
        self.obs_version, self.retain = obs_version, retain
        self.sensor_feedback = sensor_feedback
        self.initial = self.env.reset(task, seed)
        self.mode = mode
        self.wrapper = SingleAgentWrapper(self) if mode == "single_agent" else None
        self.messages = initial_messages(
            task, mode, obs_version, include_rank_tool=include_rank_tool
        )
        self.actions, self.steps = [], []
        self.errors = Counter()
        self.turns = self.valid = 0

    def act(self, state):
        return self.action  # SingleAgentWrapper consumes this turn's decoded choice.

    def advance(self, output):
        text, tokens = (output, 1) if isinstance(output, str) else output
        self.turns += 1
        state = self.env.state
        self.action = ToolCallAction(tool="invalid", tokens=tokens)
        try:
            raw = json.loads(text)
            if not isinstance(raw, dict) or set(raw) != {"tool", "arguments"}:
                raise ValueError("expected exactly tool and arguments")
            choice = ToolCallAction.model_validate(raw)
            choice.validated_args()
        except json.JSONDecodeError:
            self.errors["invalid_json"] += 1
        except ValueError:
            self.errors["bad_tool_args"] += 1
        else:
            self.valid += 1
            allowed = set(CONTRACTS) - {"delegate"} if self.wrapper else ROLE_TOOLS[state.active_role]
            if choice.tool not in allowed:
                self.errors["wrong_role"] += 1
            # The environment rejects wrong-role actions itself. A single-agent
            # delegate would instead be accepted by the planner, so block it.
            if not self.wrapper or choice.tool in allowed:
                self.action = choice.model_copy(update={"tokens": tokens})

        while True:
            action = self.wrapper.act(state) if self.wrapper else self.action
            result = self.env.step(action)
            self.actions.append(action)
            # Scoring uses intermediate violations only. Avoid retaining a full
            # copy of a 10k-item pool for every step of every evaluation task.
            self.steps.append(
                result
                if self.retain
                else result.model_copy(
                    update={
                        "state": self.initial,
                        "observation": {"violations": result.observation.get("violations")},
                    }
                )
            )
            if result.terminated or not self.wrapper or self.wrapper.pending is None:
                break
        self.messages.append({"role": "assistant", "content": text})
        self.messages.append(
            observation_message(
                result.observation,
                vars(state),
                len(state.candidate_pool),
                self.mode,
                self.obs_version,
                sensor_feedback=self.sensor_feedback,
            )
        )

    def finish(self):
        state, task = self.env.state, self.env.task
        reward = self.env.reward()
        fallback, coupon = self.env.fallback()
        keep = set(state.selected_local_ids + fallback)
        pool = {k: v for k, v in state.candidate_pool.items() if k in keep}
        final = state.model_copy(
            update={
                "candidate_pool": pool,
                "last_observation": {},
                "retrieval_scores": {},
                "sku_to_local_id": {v["sku_id"]: k for k, v in pool.items()},
            }
        )
        return TrajectoryTrace(
            task=task,
            seed=self.initial.replay_seed,
            initial_state=self.initial,
            actions=self.actions,
            steps=self.steps,
            final_state=state if self.retain else final,
            raw_reward=reward,
            fallback_local_ids=fallback,
            fallback_coupon_id=coupon,
        )


def _stratified_replay_indices(tasks: list[ShoppingTask], k: int) -> set[int]:
    if k <= 0 or not tasks:
        return set()
    if k >= len(tasks):
        return set(range(len(tasks)))
    buckets: dict[str, list[int]] = {}
    for idx, t in enumerate(tasks):
        lvl = t.request_id.split(":", 1)[0]
        buckets.setdefault(lvl, []).append(idx)
    chosen: list[int] = []
    cursors = {lvl: 0 for lvl in buckets}
    ordered_lvls = sorted(buckets)
    while len(chosen) < k:
        progressed = False
        for lvl in ordered_lvls:
            c = cursors[lvl]
            if c < len(buckets[lvl]):
                chosen.append(buckets[lvl][c])
                cursors[lvl] = c + 1
                progressed = True
                if len(chosen) >= k:
                    break
        if not progressed:
            break
    return set(chosen)


def evaluate_hf_policy_batched(
    tasks: list[ShoppingTask],
    catalog: CatalogIndex,
    mode: Literal["multi_agent", "single_agent"],
    model_path: str | None = None,
    adapter_path: str | Path | None = None,
    batch_size: int = 24,
    max_new_tokens: int = 96,
    device: str = "auto",
    seed: int = 42,
    generate_fn: Any = None,
    *,
    services: CatalogServices | None = None,
    env_version: Literal["v1", "v2"] = "v1",
    obs_version: ObsVersion = "v1",
    backend: Literal["hf", "vllm"] = "hf",
    gpu_memory_utilization: float = 0.45,
    retain_full_traces: int = 0,
    sensor_feedback: bool = True,
    include_rank_tool: bool = False,
) -> dict[str, Any]:
    """generate_fn receives rendered prompt strings and returns completion strings."""
    by_id = {t.request_id: t for t in tasks}
    if not tasks or len(by_id) != len(tasks) or batch_size < 1:
        raise ValueError("need unique tasks and positive batch size")
    if generate_fn is None:
        if not model_path:
            raise ValueError("model_path required")
        torch.manual_seed(seed)
        generate_fn = (
            BatchedVLLMPolicy(model_path, adapter_path, max_new_tokens, gpu_memory_utilization)
            if backend == "vllm"
            else BatchedHFPolicy(model_path, adapter_path, device, max_new_tokens)
        )
    if env_version == "v2" and services is None:
        services = CatalogServices(catalog)
    certificates = {} if services else None

    def evaluate(group):
        return evaluate_trajectories(
            group, by_id, infeasible_map=certificates, catalog_map=catalog.items
        )

    retain_indices = _stratified_replay_indices(tasks, retain_full_traces)
    traces, stats, scores = [], {}, {}
    for start in range(0, len(tasks), batch_size):
        episodes = [
            _Episode(
                t,
                catalog,
                mode,
                seed,
                services,
                env_version,
                obs_version,
                i in retain_indices,
                sensor_feedback=sensor_feedback,
                include_rank_tool=include_rank_tool,
            )
            for i, t in enumerate(tasks[start : start + batch_size], start)
        ]
        active = episodes
        while active:
            outputs = generate_fn([generation_prompt(e.messages) for e in active])
            if services is not None:
                services.prewarm_queries(extract_dense_queries(outputs))
            for episode, output in zip(active, outputs, strict=True):
                episode.advance(output)
            active = [e for e in active if not e.env.state.terminated]
        for episode in episodes:
            trace = episode.finish()
            traces.append(trace)
            key = trace.task.request_id
            stats[key] = (episode.turns, episode.valid, episode.errors)
            if services:
                certificates[key] = (
                    False
                    if trace.final_state.termination_reason == "submit" and trace.raw_reward > 0
                    else services.is_globally_infeasible(trace.task.hard_constraints)
                )
            scores[key] = evaluate([trace])["verified_success_rate"]

    def summarize(group):
        metrics = evaluate(group)
        turns = valid = 0
        errors = Counter(invalid_json=0, bad_tool_args=0, wrong_role=0)
        for trace in group:
            n, v, counts = stats[trace.task.request_id]
            turns += n
            valid += v
            errors.update(counts)
        size = max(len(group), 1)
        return dict(
            **metrics,
            count=len(group),
            model_turns=turns,
            leakage_count=sum(t.final_state.termination_reason == "leakage" for t in group),
            avg_tool_calls=sum(t.final_state.tool_calls_used for t in group) / size,
            avg_steps=sum(len(t.steps) for t in group) / size,
            format_valid_rate=valid / max(turns, 1),
            raw_action_errors=dict(errors),
        )

    overall = summarize(traces)
    if retain_indices:
        sample = [traces[i] for i in sorted(retain_indices)]
        replay = ShoppingEnv(catalog, services=services, env_version=env_version)
        checks = [
            (replay_observation(t, replay).matched, replay_environment(t, replay).matched)
            for t in sample
        ]
        overall.update(replay_checked=len(sample), replay_pass_rate=sum(map(all, checks)) / len(sample))
    levels = sorted({f"L{i}" for i in range(1, 6)} | {k.split(":")[0] for k in by_id if ":" in k})
    return {
        "mode": mode,
        "overall": overall,
        "per_task_scores": scores,
        "base_task_ids": {k: base_task_id(t) for k, t in by_id.items()},
        "by_level": {
            level: summarize([t for t in traces if t.task.request_id.startswith(level + ":")])
            for level in levels
        },
    }


def compare_policies(s1, s2, seed=42):
    a, b = s1["per_task_scores"], s2["per_task_scores"]
    if a.keys() != b.keys() or s1["base_task_ids"] != s2["base_task_ids"]:
        raise ValueError("paired comparison requires identical task sets")
    keys = sorted(a)
    return paired_bootstrap_ci(
        [a[k] for k in keys], [b[k] for k in keys], [s1["base_task_ids"][k] for k in keys], seed=seed
    )

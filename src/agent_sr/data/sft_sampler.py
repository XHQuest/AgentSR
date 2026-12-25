from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from threading import Lock, local
import time
from copy import copy
import json
import os
from pathlib import Path
from typing import Any, Literal

from ..agents.inner_loop import BasePolicy, InnerLoopRunner, RuleMockPolicy, SingleAgentWrapper
from ..environment.bundle_solver import globally_infeasible
from ..environment.shopping_env import ShoppingEnv
from ..harness.guides import ROLE_TOOLS
from ..harness.sensors import DeterministicHarness
from ..schemas import CONTRACTS, ShoppingTask, ToolCallAction


def _compact_observation(obs: dict[str, Any], limit: int = 8) -> dict[str, Any]:
    if not isinstance(obs, dict):
        return obs
    out = dict(obs)
    items = out.get("items")
    if isinstance(items, list) and len(items) > limit:
        out["item_count"] = len(items)
        out["items"] = [
            {k: (v[:60] if k == "title" and isinstance(v, str) else v)
             for k, v in it.items() if k in ("local_id", "title", "category", "brand", "price_cents", "score")}
            if isinstance(it, dict) else it
            for it in items[:limit]
        ]
    scores = out.get("scores")
    if isinstance(scores, dict) and len(scores) > limit:
        out["scores"] = dict(islice(scores.items(), limit))
    elif isinstance(scores, list) and len(scores) > limit:
        out["scores"] = scores[:limit]
    return out


def _compact_state_dict(state_dict: dict[str, Any], keep_ids: set[str] | None = None) -> dict[str, Any]:
    out = dict(state_dict)
    keep = keep_ids or set()
    pool = out.get("candidate_pool") or {}
    kept_pool = {k: pool[k] for k in keep if k in pool}
    out["candidate_pool"] = kept_pool
    out["sku_to_local_id"] = {v["sku_id"]: k for k, v in kept_pool.items() if "sku_id" in v}
    scores = out.get("retrieval_scores") or {}
    out["retrieval_scores"] = {k: scores[k] for k in kept_pool if k in scores}
    if "last_observation" in out:
        out["last_observation"] = _compact_observation(out["last_observation"])
    return out


def _compact_trace_dict(trace) -> dict[str, Any]:
    raw = trace.model_dump() if hasattr(trace, "model_dump") else dict(trace)
    keep = set(raw.get("final_state", {}).get("selected_local_ids") or ()) | set(raw.get("fallback_local_ids") or ())
    raw["initial_state"] = _compact_state_dict(raw["initial_state"])
    raw["final_state"] = _compact_state_dict(raw["final_state"], keep_ids=keep)
    compacted_steps = []
    for st in raw.get("steps", []):
        st_copy = dict(st)
        st_copy["state"] = _compact_state_dict(st_copy["state"])
        st_copy["observation"] = _compact_observation(st_copy["observation"])
        compacted_steps.append(st_copy)
    raw["steps"] = compacted_steps
    return raw


class OpenAIAPIPolicy:
    def __init__(self, model=None, single_agent=False, provider=None,
                 effort: Literal["none", "low", "high"] = "none", max_retries=3,
                 client=None):
        from openai import OpenAI

        if effort not in ("none", "low", "high") or max_retries < 0:
            raise ValueError("invalid effort or retries")
        self.deepseek = (provider == "deepseek" or (model or "").startswith("deepseek")
                         or (not model and not provider and not os.getenv("OPENAI_API_KEY")))
        self.model = model or (os.getenv("DEEPSEEK_MODEL") or "deepseek-flash"
                               if self.deepseek else os.getenv("OPENAI_MODEL"))
        if not self.model:
            raise ValueError("provide a model name")
        if client is None:
            prefix = "DEEPSEEK" if self.deepseek else "OPENAI"
            key = os.getenv(prefix + "_API_KEY")
            if self.deepseek and not key:
                key = (Path.home() / ".config/deepseek/api_key").read_text().strip()
            client = OpenAI(api_key=key, max_retries=0, base_url=os.getenv(
                prefix + "_BASE_URL", "https://api.deepseek.com" if self.deepseek else None))
        self.client = client
        self.single_agent = single_agent
        self.effort = effort
        self.max_retries = max_retries
        self._lock = Lock()
        self._usage = dict(prompt_cache_hit_tokens=0, prompt_cache_miss_tokens=0,
                           prompt_tokens=0, completion_tokens=0, api_calls=0, errors=0)

    @property
    def usage(self):
        with self._lock:
            return self._usage.copy()

    def estimate_cost(self, peak=False, usd_to_rmb=7.2):
        u = self.usage
        usd = (3 * u["prompt_cache_hit_tokens"] + 150 * u["prompt_cache_miss_tokens"]
               + 600 * u["completion_tokens"]) * (2 if peak else 1) / 1_000_000_000
        return {"usd": usd, "rmb": usd * usd_to_rmb}

    def act(self, state):
        from openai import APITimeoutError, APIError

        tools = set(CONTRACTS) - {"delegate"} if self.single_agent else ROLE_TOOLS[state.active_role]
        schemas = {k: CONTRACTS[k].model_json_schema() for k in sorted(tools)}
        summary = state.model_dump(include={"query", "hard_constraints", "violations",
            "active_role", "remaining_calls", "selected_local_ids", "applied_coupon_id",
            "completed_subtasks", "soft_preferences"})
        summary["last_observation"] = _compact_observation(state.last_observation)
        summary["candidate_count"] = len(state.candidate_pool)
        summary["candidates"] = [
            dict(local_id=k, title=v.get("title", "")[:60],
                 **{field: v.get(field) for field in ("category", "brand", "price_cents", "attributes")})
            for k, v in islice(state.candidate_pool.items(), 10)]
        options = {}
        if self.deepseek:
            body = {"thinking": {"type": "disabled"}}
            if self.effort != "none":
                body = {"thinking": {"type": "enabled"}, "reasoning_effort": self.effort}
            options["extra_body"] = body
        if self.single_agent:
            role_guide = (
                "Workflow: (1) If candidate_count==0 call lexical_search with arguments {\"query\": <query>, \"top_k\": 20}. "
                "(2) Once candidates exist, call solve_bundle with arguments {}. "
                "(3) If solve_bundle returns status=='INFEASIBLE' and 'filter_catalog' not in completed_subtasks, "
                "call filter_catalog with arguments {\"top_k\": 10000} (no extra keys), then call solve_bundle with arguments {} again. "
                "(4) If 'filter_catalog' in completed_subtasks and (candidate_count==0 or last_observation.status=='INFEASIBLE'), call stop with arguments {\"abstain\": true}. "
                "(5) If solve_bundle succeeded (selected_local_ids non-empty), call verify_slate with arguments {\"local_ids\": selected_local_ids, \"coupon_id\": applied_coupon_id}; "
                "once last_observation.valid==true, call stop with arguments {\"local_ids\": selected_local_ids, \"coupon_id\": applied_coupon_id}. Never call clarify."
            )
        else:
            role_guide = (
                "Multi-Agent 3-Role Workflow (follow current active_role strictly; never call clarify): "
                "- planner: "
                "  (a) If last_observation.valid==true -> call stop with arguments {\"local_ids\": selected_local_ids, \"coupon_id\": applied_coupon_id}. "
                "  (b) If 'filter_catalog' in completed_subtasks and (candidate_count==0 or last_observation.status=='INFEASIBLE') -> call stop with arguments {\"abstain\": true}. "
                "  (c) If candidate_count==0 or last_observation.status=='INFEASIBLE' or violations mention missing category -> call delegate with arguments {\"role\": \"retrieval\"}. "
                "  (d) Otherwise -> call delegate with arguments {\"role\": \"ranking\"}. "
                "- retrieval: "
                "  (a) If 'lexical_search' not in completed_subtasks -> call lexical_search with arguments {\"query\": <query>, \"top_k\": 20}. "
                "  (b) Otherwise -> call filter_catalog with arguments {\"top_k\": 10000}. "
                "- ranking: "
                "  (a) If not selected_local_ids or violations or last_observation.status=='INFEASIBLE' -> call solve_bundle with arguments {}. "
                "  (b) Otherwise -> call verify_slate with arguments {\"local_ids\": selected_local_ids, \"coupon_id\": applied_coupon_id}."
            )
        messages = [
            {"role": "system", "content": (
                "You are a deterministic tool-calling policy. Output ONLY one valid JSON object of the exact shape "
                "{\"tool\": \"<tool_name>\", \"arguments\": {<args>}} with NO extra top-level keys. "
                "Use local IDs (e.g. C01). " + role_guide + " Available tools & JSON schemas: " + json.dumps(schemas)
            )},
            {"role": "user", "content": json.dumps(summary, ensure_ascii=False, separators=(",", ":"))},
        ]
        tokens = 1
        for attempt in range(self.max_retries + 1):
            with self._lock:
                self._usage["api_calls"] += 1
            try:
                response = self.client.chat.completions.create(
                    model=self.model, temperature=0, response_format={"type": "json_object"},
                    messages=messages, **options)
            except Exception as exc:
                status = getattr(exc, "status_code", None) or 0
                retry = isinstance(exc, (TimeoutError, APITimeoutError)) or status == 429 or 500 <= status < 600
                if not retry and not isinstance(exc, (APIError, ValueError)) and not status:
                    raise
                with self._lock:
                    self._usage["errors"] += 1
                if retry and attempt < self.max_retries:
                    time.sleep(2 ** attempt)
                    continue
                break
            usage = getattr(response, "usage", None)
            if usage:
                prompt = getattr(usage, "prompt_tokens", 0) or 0
                tokens = usage.completion_tokens
                hit = getattr(usage, "prompt_cache_hit_tokens", 0) or 0
                miss = getattr(usage, "prompt_cache_miss_tokens", None)
                with self._lock:
                    self._usage["prompt_tokens"] += prompt
                    self._usage["completion_tokens"] += tokens
                    self._usage["prompt_cache_hit_tokens"] += hit
                    self._usage["prompt_cache_miss_tokens"] += prompt - hit if miss is None else miss
            try:
                action = ToolCallAction.model_validate_json(response.choices[0].message.content)
                action.validated_args()
                return action.model_copy(update={"tokens": tokens})
            except (ValueError, TypeError, IndexError, AttributeError):
                with self._lock:
                    self._usage["errors"] += 1
                break
        return ToolCallAction(tool="invalid", tokens=tokens)


class _SingleAgentMock(RuleMockPolicy):
    """Choose a tool directly. The wrapper handles mandatory role transitions."""

    def act(self, state):
        action = super().act(state)
        if action.tool == "delegate":
            return super().act(state.model_copy(update={"active_role": action.arguments["role"]}))
        return action


def _messages(trace, mode):
    yield dict(role="user", content=trace.task.model_dump_json(exclude={"request_id"}), label=-100, trainable=False)
    state = trace.initial_state
    for action, step in zip(trace.actions, trace.steps, strict=True):
        if mode == "multi_agent" or action.tool != "delegate":
            yield dict(role="assistant", agent_role=state.active_role if mode == "multi_agent"
                       else "single_agent", tokens=action.tokens,
                       content=action.model_dump_json(exclude={"tokens"}), trainable=True)
            yield dict(role="tool", name=action.tool, content=json.dumps(_compact_observation(step.observation)),
                       label=-100, trainable=False)
        state = step.state


def _resume_ids(path, records=True):
    """Repair only a torn final append. Never silently skip corrupt interior rows."""
    with path.open("rb+") as stream:
        while True:
            start = stream.tell()
            line = stream.readline()
            if not line:
                return
            try:
                row = json.loads(line)
            except (ValueError, UnicodeError):
                if line.endswith(b"\n"):
                    raise
                stream.truncate(start)
                return
            if not line.endswith(b"\n"):
                stream.write(b"\n")
            yield row["request_id"] if records else row


class SFTSampler:
    def __init__(self, env: ShoppingEnv, runner: InnerLoopRunner) -> None:
        if runner.env is not env:
            raise ValueError("runner must use sampler environment")
        self.env, self.runner = env, runner

    def _verified(self, trace):
        task, state = trace.task, trace.final_state
        harness = DeterministicHarness(task.hard_constraints)
        if state.violations or harness.check_leakage(
            task.request_timestamp, task.history_timestamps, _compact_trace_dict(trace)
        ):
            return False
        if state.abstained:
            return (state.termination_reason == "abstain" and not state.selected_local_ids
                    and globally_infeasible(list(self.env.catalog.items.values()), task.hard_constraints))
        return state.termination_reason == "submit" and harness.verify_slate(
            state, state.selected_local_ids, state.applied_coupon_id,
            trace.actions[-1].arguments.get("claimed_attributes"),
        ).valid

    def collect(
        self, tasks: list[ShoppingTask], policy: BasePolicy, output_jsonl: str | Path,
        mode: Literal["multi_agent", "single_agent"] = "multi_agent", seed: int = 42,
        concurrency: int = 1, resume: bool = False, target_kept: int | None = None,
        max_workers: int | None = None, compact_trace: bool = False,
    ) -> dict[str, Any]:
        path = Path(output_jsonl)
        if mode not in ("multi_agent", "single_agent") or "eval_external" in path.resolve().parts:
            raise ValueError("invalid mode or external destination")
        if any(t.request_id.startswith("eval_external:") or
               t.soft_preferences.get("split") in ("eval_external", "external", "test", "val")
               for t in tasks):
            raise ValueError("external tasks are evaluation-only")
        if isinstance(policy, OpenAIAPIPolicy):
            policy = copy(policy)
            policy.single_agent = mode == "single_agent"
        if mode == "single_agent":
            if type(policy) is RuleMockPolicy:
                policy = _SingleAgentMock()
        workers = concurrency if max_workers is None else max_workers
        if workers < 1 or (target_kept is not None and target_kept < 0):
            raise ValueError("invalid worker count or target")
        path.parent.mkdir(parents=True, exist_ok=True)
        rejected_path = path.with_suffix(path.suffix + ".rejected")
        seen = set()
        if resume and path.exists():
            seen.update(_resume_ids(path))
        previous = len(seen)
        if resume and path.exists() and rejected_path.exists():
            seen.update(_resume_ids(rejected_path, records=False))
        thread = local()

        def process(task):
            if (any(t >= task.request_timestamp for t in task.history_timestamps)
                    or DeterministicHarness().check_leakage(
                        task.request_timestamp, [], task.model_dump())):
                return None
            if not hasattr(thread, "runner"):
                thread.runner = copy(self.runner)
                thread.runner.env = ShoppingEnv(self.env.catalog)
            actor = SingleAgentWrapper(policy) if mode == "single_agent" else policy
            trace = thread.runner.run(task, actor, seed)
            if self._verified(trace):
                tr_out = _compact_trace_dict(trace) if compact_trace else trace.model_dump()
                return dict(request_id=task.request_id, mode=mode, seed=seed,
                            messages=list(_messages(trace, mode)), trace=tr_out)
            return None

        def pending():
            for task in tasks:
                if task.request_id not in seen:
                    seen.add(task.request_id)
                    yield task

        remaining = pending()
        kept = total = 0
        access = "a" if resume and path.exists() else "w"
        with path.open(access) as out, rejected_path.open(access) as rejected, ThreadPoolExecutor(
                max_workers=workers) as pool:
            while True:
                limit = workers if target_kept is None else min(workers, target_kept - previous - kept)
                batch = list(islice(remaining, max(0, limit)))
                if not batch:
                    break
                for task, record in zip(batch, pool.map(process, batch), strict=True):
                    total += 1
                    if record is None:
                        print(json.dumps(task.request_id), file=rejected, flush=True)
                    else:
                        print(json.dumps(record), file=out, flush=True)
                        kept += 1
        return dict(total=total, kept=kept, rejected=total - kept)

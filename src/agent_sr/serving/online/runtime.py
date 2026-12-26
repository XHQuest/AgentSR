import asyncio
import json
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import aclosing
from pathlib import Path
from time import perf_counter
from typing import Any

from ...agents import BasePolicy, RuleMockPolicy
from ...environment.shopping_env import ShoppingEnv
from ...ranking.fast_path import StructuredFastPathPipeline
from ...retrieval import CatalogIndex
from ...retrieval.services import CatalogServices
from ...schemas import AgentState, CatalogItem, ShoppingTask, ToolCallAction
from ..router_and_distill import CostAwareRouter, extract_router_features, heuristic_rule_score

class TraceRecorder:
    def __init__(self, trace_path: Path | None = None):
        self.trace_path = trace_path
        self._spans: dict[str, list[dict[str, Any]]] = {}
        if trace_path is not None:
            trace_path.parent.mkdir(parents=True, exist_ok=True)

    def record_span(self, trace_id: str, span_name: str, elapsed_ms: float,
                    status: str = "OK", **meta: Any) -> dict[str, Any]:
        span = dict(trace_id=trace_id, span_name=span_name, elapsed_ms=elapsed_ms,
                    status=status, meta=meta)
        self._spans.setdefault(trace_id, []).append(span)
        if len(self._spans) > 1000:
            del self._spans[next(iter(self._spans))]
        if self.trace_path is not None:
            with self.trace_path.open("a", encoding="utf-8") as out:
                out.write(json.dumps(span, ensure_ascii=False) + "\n")
        return span

    def get_spans(self, trace_id: str) -> list[dict[str, Any]]:
        return list(self._spans.get(trace_id, []))

def _selection(state: AgentState) -> dict[str, Any]:
    return {
        "selected_local_ids": state.selected_local_ids,
        "selected_skus": [state.candidate_pool[k]["sku_id"] for k in state.selected_local_ids],
        "applied_coupon_id": state.applied_coupon_id,
    }

def _ms(start: float) -> float:
    return (perf_counter() - start) * 1000

class OnlineRuntime:
    def __init__(
        self, catalog: CatalogIndex | list[CatalogItem], *, policy: BasePolicy | None = None,
        router: CostAwareRouter | None = None, slow_score_threshold: float = 1.2,
        max_concurrency: int = 16, trace_path: Path | None = None,
        checkpointer: Any = None, tool_gateway: Any = None,
    ):
        self.catalog = catalog if isinstance(catalog, CatalogIndex) else CatalogIndex(catalog)
        self.services = CatalogServices(self.catalog)
        self.fast_pipeline = StructuredFastPathPipeline(self.services)
        self.policy = RuleMockPolicy() if policy is None else policy
        self.router, self.slow_score_threshold = router, slow_score_threshold
        self.checkpointer = checkpointer
        self.tool_gateway = tool_gateway
        self.tracer = TraceRecorder(trace_path)
        # 只限制慢路径并发，让排队的请求也能先收到预览。
        # 没有背压时，多步推理会耗尽线程池，拖慢其他会话。
        self._sem = asyncio.Semaphore(max_concurrency)
        self.active_slow_tasks = self.cancelled_sessions = 0

    def decide_route(self, task: ShoppingTask, *, force_slow: bool = False) -> tuple[bool, float]:
        if force_slow or task.hard_constraints.max_budget_cents is None:
            return True, 999.0
        if self.router is not None and self.router.gain_model is not None:
            features = extract_router_features(task, self.services)[None, :]
            gain = float(self.router.predict_net_gain(features)[0])
            return gain > self.router.positive_threshold_, gain
        score = heuristic_rule_score(task, self.services)
        return score >= self.slow_score_threshold, score

    async def stream_session(
        self, task: ShoppingTask, *, session_id: str | None = None, force_slow: bool = False,
        _states: list[AgentState] | None = None,
        is_disconnected: Callable[[], Awaitable[bool]] | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        states = [] if _states is None else _states
        sid = session_id or task.request_id
        start = perf_counter()

        def event(name, **data):
            return {"event": name, "data": {"session_id": sid, **data}}

        async def clarify(question, state):
            frame = event("clarify", question=question, status="WAITING_USER")
            states.append(state)
            if self.checkpointer is not None:
                frame["data"]["version"] = await asyncio.to_thread(
                    self.checkpointer.save_clarified, sid, task, state)
            return frame
        if task.hard_constraints.max_budget_cents is None:
            question = "请补充您的总预算上限（单位：分/元）以便为您精确凑单。"
            env = ShoppingEnv(self.catalog, services=self.services, env_version="v2")
            env.reset(task)
            action = ToolCallAction(tool="clarify", arguments={"question": question})
            result = await asyncio.to_thread(env.step, action)
            self.tracer.record_span(sid, "clarify", _ms(start))
            yield await clarify(question, result.state)
            return

        # 快路径、策略决策和环境执行都是同步调用，交给线程池处理。
        # 直接执行会阻塞事件循环，其他连接无法及时收发事件或感知断连。
        slow, score = await asyncio.to_thread(self.decide_route, task, force_slow=force_slow)
        self.tracer.record_span(sid, "router", _ms(start), need_slow=slow, route_score=score)
        start = perf_counter()
        fast, _, post_bad = await asyncio.to_thread(self.fast_pipeline.run, task)
        latency = _ms(start)
        feasible = bool(fast.selected_local_ids) and not post_bad
        self.tracer.record_span(sid, "fast_path", latency, feasible=feasible)
        preview = dict(**_selection(fast), feasible=feasible, need_slow=slow,
                       route_score=score, fast_latency_ms=latency)
        yield event("preview", **preview)
        if not slow and feasible:
            states.append(fast)
            yield event("final", **preview, source="fast_path", termination_reason="submit")
            return

        start = perf_counter()
        try:
            async with self._sem:
                self.active_slow_tasks += 1
                try:
                    env = ShoppingEnv(self.catalog, services=self.services, env_version="v2")
                    state = env.reset(task)

                    def _step_once():
                        action = self.policy.act(state.model_copy(deep=True))
                        if self.tool_gateway is not None:
                            return action, self.tool_gateway.step(env, action)
                        return action, env.step(action)

                    while not state.terminated:
                        # 每步前检查断连，避免继续消耗工具和模型配额。
                        # 取消无法强停线程，已启动的原子步骤会执行完，但不会再派发下一步。
                        # finally 释放计数，捕获取消后记录并上抛，避免泄漏或吞掉取消信号。
                        if is_disconnected is not None and await is_disconnected():
                            raise asyncio.CancelledError("client_disconnected")
                        role = state.active_role
                        tick = perf_counter()
                        action, result = await asyncio.to_thread(_step_once)
                        state = result.state
                        self.tracer.record_span(sid, "slow_step", _ms(tick), step=state.step,
                                                role=role, tool=action.tool)
                        yield event("step", step=state.step, role=role, tool=action.tool,
                                    status=result.observation.get("status"),
                                    selected_local_ids=state.selected_local_ids,
                                    violations=state.violations, remaining_calls=state.remaining_calls)
                        if state.termination_reason == "clarify":
                            yield await clarify(action.arguments["question"], state)
                            return
                    states.append(state)
                    yield event("final", source="slow_path", **_selection(state),
                                termination_reason=state.termination_reason, abstained=state.abstained)
                finally:
                    self.active_slow_tasks -= 1
        except asyncio.CancelledError:
            self.cancelled_sessions += 1
            self.tracer.record_span(sid, "cancelled", _ms(start), status="CANCELLED")
            raise

    async def resume_session(
        self, session_id: str, *, expected_version: int, max_budget_cents: int,
        force_slow: bool = False, idempotency_key: str | None = None, is_disconnected=None,
    ) -> AsyncIterator[dict[str, Any]]:
        cp = self.checkpointer
        if cp is None:
            raise RuntimeError("resume requires a checkpointer")
        start = perf_counter()
        mode, task, cached = await asyncio.to_thread(
            cp.claim_resume, session_id, expected_version, max_budget_cents, idempotency_key)
        try:
            self.tracer.record_span(session_id, "resume_claim", _ms(start),
                                    mode=mode, expected_version=expected_version)
            if mode == "REPLAYED":
                for frame in cached:
                    yield frame
                return
            states, events = [], []
            async with aclosing(self.stream_session(task, session_id=session_id, force_slow=force_slow,
                                is_disconnected=is_disconnected, _states=states)) as stream:
                async for frame in stream:
                    events.append(frame)
                    yield frame
            await asyncio.to_thread(cp.complete_resume, session_id, states[-1], events, idempotency_key)
        except (asyncio.CancelledError, GeneratorExit, Exception):
            if mode == "CLAIMED":
                await asyncio.to_thread(cp.fail_resume, session_id)
            raise

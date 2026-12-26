import asyncio
import json
from contextlib import aclosing
from time import time
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from ...schemas import CouponRule, HardConstraints, ShoppingTask
from .checkpoint import CheckpointConflictError, CheckpointNotFoundError
from .runtime import OnlineRuntime


class SessionStreamRequest(BaseModel):
    request_id: str | None = None
    session_id: str | None = None
    query: str = Field(min_length=1)
    max_budget_cents: int | None = Field(default=None, ge=0)
    required_categories: list[str] = Field(default_factory=list)
    target_slate_size: int = Field(default=1, ge=1)
    coupons: list[CouponRule] = Field(default_factory=list)
    force_slow: bool = False
    max_steps: int = Field(default=12, ge=1)
    max_tool_calls: int = Field(default=8, ge=0)

    def to_shopping_task(self) -> ShoppingTask:
        return ShoppingTask(
            request_id=self.request_id or uuid4().hex,
            request_timestamp=int(time()),
            query=self.query,
            max_steps=self.max_steps,
            max_tool_calls=self.max_tool_calls,
            hard_constraints=HardConstraints(
                max_budget_cents=self.max_budget_cents,
                required_categories=tuple(self.required_categories),
                target_slate_size=self.target_slate_size,
                coupons=tuple(self.coupons),
            ),
        )


class ResumeSessionRequest(BaseModel):
    expected_version: int = Field(ge=1)
    max_budget_cents: int = Field(ge=0)
    force_slow: bool = False


# SSE 用序号标识事件，用空行结束一帧，缺少空行会让客户端一直等待。
# 响应同时禁用缓存和代理缓冲，否则预览可能被攒到最终结果才送达。
def format_sse(seq: int, event: str, data: dict[str, Any]) -> str:
    payload = json.dumps(data, ensure_ascii=False)
    return f"id: {seq}\nevent: {event}\ndata: {payload}\n\n"


def create_app(runtime: OnlineRuntime) -> FastAPI:
    app = FastAPI()

    @app.get("/health")
    async def health():
        return {"status": "ok", "active_slow_tasks": runtime.active_slow_tasks}

    @app.post("/v1/sessions/stream")
    async def stream(body: SessionStreamRequest, request: Request):
        return response(runtime.stream_session(
            body.to_shopping_task(), session_id=body.session_id,
            force_slow=body.force_slow, is_disconnected=request.is_disconnected,
        ))

    @app.get("/v1/sessions/{session_id}")
    async def session(session_id: str):
        cp = runtime.checkpointer
        result = await asyncio.to_thread(cp.get_session, session_id) if cp is not None else None
        if result is None:
            raise HTTPException(404)
        return result

    @app.post("/v1/sessions/{session_id}/resume")
    async def resume(session_id: str, body: ResumeSessionRequest, request: Request):
        if runtime.checkpointer is None:
            raise HTTPException(404)
        events = runtime.resume_session(
            session_id, **body.model_dump(), idempotency_key=request.headers.get("Idempotency-Key"),
            is_disconnected=request.is_disconnected,
        )
        try:
            first = await anext(events, None)
        except CheckpointNotFoundError as exc:
            raise HTTPException(404) from exc
        except CheckpointConflictError as exc:
            raise HTTPException(409, str(exc)) from exc
        return response(events, first)

    def response(events, first=None):
        async def frames():
            try:
                async with aclosing(events):
                    seq = 0
                    if first is not None:
                        seq = 1
                        yield format_sse(seq, **first)
                    async for item in events:
                        seq += 1
                        yield format_sse(seq, item["event"], item["data"])
            except asyncio.CancelledError:
                return

        return StreamingResponse(
            frames(), media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/v1/traces/{session_id}")
    async def traces(session_id: str):
        return {"session_id": session_id, "spans": runtime.tracer.get_spans(session_id)}

    return app

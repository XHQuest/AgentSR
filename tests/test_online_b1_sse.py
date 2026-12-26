import asyncio
import json
import time

import pytest
from fastapi.testclient import TestClient

from agent_sr.agents import RuleMockPolicy
from agent_sr.schemas import CatalogItem
from agent_sr.serving.online import OnlineRuntime, SessionStreamRequest, TraceRecorder, create_app


@pytest.fixture
def catalog():
    return [
        CatalogItem(sku_id=sku, parent_asin=sku, title=title, category=category,
                    price_cents=1000, evidence_id=sku, snapshot_version="v1")
        for sku, title, category in [
            ("a", "Studio headphones", "audio"), ("b", "Travel case", "bags")
        ]
    ]


EASY = dict(request_id="easy", query="Studio headphones", max_budget_cents=3000,
            required_categories=["audio"])
BUNDLE = dict(session_id="bundle", query="Studio headphones and travel case",
              required_categories=["audio", "bags"], target_slate_size=2,
              max_budget_cents=1800, coupons=[
                  dict(coupon_id="save", min_spend_cents=2000, discount_cents=200)
              ])


def stream(client, payload):
    response = client.post("/v1/sessions/stream", json=payload)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["x-accel-buffering"] == "no"
    assert response.text.endswith("\n\n")
    events = []
    for seq, frame in enumerate(response.text[:-2].split("\n\n"), 1):
        identifier, event, data = frame.splitlines()
        assert identifier == f"id: {seq}"
        assert event.startswith("event: ") and data.startswith("data: ")
        events.append((event[7:], json.loads(data[6:])))
    return events


def test_fast_only(catalog):
    runtime = OnlineRuntime(catalog)
    with TestClient(create_app(runtime)) as client:
        events = stream(client, EASY)
    assert [name for name, _ in events] == ["preview", "final"]
    assert events[0][1]["feasible"] and not events[0][1]["need_slow"]
    assert events[1][1]["source"] == "fast_path"
    assert events[1][1]["selected_skus"] == ["a"]
    assert [s["span_name"] for s in runtime.tracer.get_spans("easy")] == ["router", "fast_path"]


def test_coupon_bundle_and_traces(catalog, tmp_path):
    path = tmp_path / "spans.jsonl"
    with TestClient(create_app(OnlineRuntime(catalog, trace_path=path))) as client:
        events = stream(client, BUNDLE)
        assert client.get("/health").json() == {"status": "ok", "active_slow_tasks": 0}
        trace = client.get("/v1/traces/bundle").json()
    assert events[0][0] == "preview" and events[0][1]["need_slow"]
    steps = events[1:-1]
    assert all(name == "step" for name, _ in steps)
    assert list(dict.fromkeys(data["role"] for _, data in steps)) == [
        "planner", "retrieval", "ranking"
    ]
    name, final = events[-1]
    assert name == "final" and final["source"] == "slow_path"
    assert not final["abstained"] and final["applied_coupon_id"] == "save"
    assert sorted(final["selected_skus"]) == ["a", "b"]
    assert trace["session_id"] == "bundle"
    assert trace["spans"] == [json.loads(line) for line in path.read_text().splitlines()]
    assert [s["span_name"] for s in trace["spans"]] == ["router", "fast_path"] + [
        "slow_step"
    ] * len(steps)


def test_missing_budget(catalog):
    with TestClient(create_app(OnlineRuntime(catalog))) as client:
        [(name, data)] = stream(client, {"query": "耳机", "max_budget_cents": None})
    assert name == "clarify" and data["status"] == "WAITING_USER"
    assert "预算" in data["question"]


def test_disconnect_after_two_steps(catalog):
    class SlowPolicy(RuleMockPolicy):
        calls = 0

        def act(self, state):
            self.calls += 1
            time.sleep(0.01)
            return super().act(state)

    policy = SlowPolicy()
    runtime = OnlineRuntime(catalog, policy=policy)
    task = SessionStreamRequest(**EASY).to_shopping_task()
    steps = []

    async def disconnected():
        return len(steps) >= 2

    async def consume():
        with pytest.raises(asyncio.CancelledError, match="client_disconnected"):
            async for item in runtime.stream_session(
                task, force_slow=True, is_disconnected=disconnected
            ):
                if item["event"] == "step":
                    assert runtime.active_slow_tasks == 1
                    steps.append(item["data"]["step"])

    asyncio.run(consume())
    assert steps == [1, 2] and policy.calls == 2
    assert runtime.cancelled_sessions == 1 and runtime.active_slow_tasks == 0
    assert runtime.tracer.get_spans("easy")[-1]["span_name"] == "cancelled"


def test_trace_fifo():
    tracer = TraceRecorder()
    for index in range(1001):
        tracer.record_span(str(index), "router", 1.0)
    assert not tracer.get_spans("0")
    assert tracer.get_spans("1") and tracer.get_spans("1000")

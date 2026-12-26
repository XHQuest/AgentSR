import asyncio
import json
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
from fastapi.testclient import TestClient

from agent_sr.agents import RuleMockPolicy
from agent_sr.schemas import CatalogItem
from agent_sr.serving.online import OnlineRuntime, SQLiteCheckpointer, create_app

SESSION = "/v1/sessions/cart"
RESUME = SESSION + "/resume"
BODY = {"expected_version": 1, "max_budget_cents": 2000}


class CountingPolicy(RuleMockPolicy):
    calls = 0

    def act(self, state):
        self.calls += 1
        time.sleep(0.03)
        return super().act(state)


def runtime(tmp_path):
    item = CatalogItem(sku_id="a", parent_asin="a", title="Studio headphones", category="audio",
                       price_cents=1000, evidence_id="a", snapshot_version="v1")
    return OnlineRuntime([item], policy=CountingPolicy(),
                         checkpointer=SQLiteCheckpointer(tmp_path / "data" / "sessions.db"))


def frames(response):
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    return [(event[7:], json.loads(data[6:])) for _, event, data in
            (block.splitlines() for block in response.text.strip().split("\n\n"))]


def clarify(client):
    payload = dict(session_id="cart", query="Studio headphones", required_categories=["audio"])
    [(name, data)] = frames(client.post("/v1/sessions/stream", json=payload))
    assert name == "clarify" and data["version"] == 1
    assert client.get(SESSION).json()["status"] == "WAITING_USER"


def test_restart(tmp_path):
    with TestClient(create_app(runtime(tmp_path))) as client:
        clarify(client)
    with TestClient(create_app(runtime(tmp_path))) as client:
        events = frames(client.post(RESUME, json=BODY))
        assert events[0][0] == "preview" and events[-1][0] == "final"
        result = client.get(SESSION).json()
        assert result["status"] == "COMPLETED" and result["version"] == 2
        assert result["termination_reason"] == "submit"
        assert result["selected_local_ids"] == events[-1][1]["selected_local_ids"]


def test_claim_race(tmp_path):
    rt = runtime(tmp_path)
    barrier = Barrier(2)
    with TestClient(create_app(rt)) as client:
        clarify(client)

        def resume():
            barrier.wait(timeout=5)
            return client.post(RESUME, json=dict(BODY, force_slow=True))

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(resume) for _ in range(2)]
            results = [future.result() for future in futures]
        assert sorted(r.status_code for r in results) == [200, 409]
        events = frames(next(r for r in results if r.status_code == 200))
        assert rt.policy.calls == sum(name == "step" for name, _ in events) > 0


def test_idempotency(tmp_path):
    rt = runtime(tmp_path)
    with TestClient(create_app(rt)) as client:
        clarify(client)
        kwargs = dict(json=dict(BODY, force_slow=True), headers={"Idempotency-Key": "idem-1"})
        first = client.post(RESUME, **kwargs)
        calls = rt.policy.calls
        retry = client.post(RESUME, **kwargs)
        assert first.status_code == retry.status_code == 200
        assert first.content == retry.content
        assert rt.policy.calls == calls > 0
        assert rt.tracer.get_spans("cart")[-1]["meta"]["mode"] == "REPLAYED"


def test_missing(tmp_path):
    with TestClient(create_app(runtime(tmp_path))) as client:
        assert client.post(RESUME, json=BODY).status_code == 404
        assert client.get(SESSION).status_code == 404


def test_cancel_keeps_claimed_version(tmp_path):
    rt = runtime(tmp_path)
    with TestClient(create_app(rt)) as client:
        clarify(client)

    async def cancel():
        stream = rt.resume_session("cart", **BODY, force_slow=True)
        assert (await anext(stream))["event"] == "preview"
        with pytest.raises(asyncio.CancelledError):
            await stream.athrow(asyncio.CancelledError())

    asyncio.run(cancel())
    session = rt.checkpointer.get_session("cart")
    assert session["status"] == "WAITING_USER" and session["version"] == 2

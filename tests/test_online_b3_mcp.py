import asyncio
import time

from fastapi.testclient import TestClient

from agent_sr.environment.shopping_env import ShoppingEnv
from agent_sr.schemas import ToolCallAction
from agent_sr.serving.online import (
    MCPToolGateway, OnlineRuntime, SessionStreamRequest, build_catalog_mcp_server, create_app,
)
from test_online_b1_sse import BUNDLE, catalog, stream


SEARCH = ToolCallAction(tool="lexical_search", arguments={"query": "Studio headphones"})


def retrieval_env(catalog):
    env = ShoppingEnv(catalog, env_version="v2")
    env.reset(SessionStreamRequest(**BUNDLE).to_shopping_task())
    env.step(ToolCallAction(tool="delegate", arguments={"role": "retrieval"}))
    return env


def test_discovery_and_coupon_bundle(catalog):
    runtime = OnlineRuntime(catalog)
    gw = MCPToolGateway(build_catalog_mcp_server(runtime.services))
    schemas = {t["name"]: t["inputSchema"] for t in asyncio.run(gw.list_mcp_tools())}
    assert set(schemas) == {"lexical_search", "filter_catalog", "get_items"}
    for name, schema in schemas.items():
        assert schema["type"] == "object"
        assert ("sku_ids" if name == "get_items" else "query") in schema["required"]
    with TestClient(create_app(OnlineRuntime(catalog, tool_gateway=gw))) as client:
        name, final = stream(client, BUNDLE)[-1]
    assert name == "final" and final["applied_coupon_id"] == "save"
    assert sorted(final["selected_skus"]) == ["a", "b"]
    assert gw.mcp_calls >= 1 and gw.fallback_calls == 0
    assert gw.breaker_state == "CLOSED"


def test_invalid_format_skips_mcp(catalog):
    env = retrieval_env(catalog)
    gw = MCPToolGateway(build_catalog_mcp_server(env.services))
    bad = ToolCallAction(tool="lexical_search", arguments={"top_k": 0})
    assert "INVALID_FORMAT" in str(gw.step(env, bad).observation)
    assert gw.mcp_calls == gw.retry_count == gw.fallback_calls == 0


def test_transient_retry(catalog):
    calls = []

    def fail_once(tool):
        calls.append(tool)
        if len(calls) == 1:
            raise RuntimeError("temporary failure")

    env = retrieval_env(catalog)
    gw = MCPToolGateway(build_catalog_mcp_server(env.services, fault_injector=fail_once))
    assert gw.step(env, SEARCH).observation["status"] == "OK"
    assert calls == ["lexical_search"] * 2
    assert gw.mcp_calls == 2 and gw.retry_count == 1
    assert gw.fallback_calls == 0 and gw.breaker_state == "CLOSED"


def test_timeout_and_recovery(catalog):
    now = 0
    slow = True
    states = []

    def fault(tool):
        states.append(gw.breaker_state)
        if slow:
            time.sleep(0.05)

    server = build_catalog_mcp_server(retrieval_env(catalog).services, fault_injector=fault)
    gw = MCPToolGateway(server, timeout_s=0.02, max_retries=0, failure_threshold=2,
                        recovery_timeout_s=5, clock=lambda: now)
    for i in range(1, 4):
        result = gw.step(retrieval_env(catalog), SEARCH)
        assert result.observation["status"] == "OK" and result.state.candidate_pool
        assert gw.fallback_calls == i and gw.mcp_calls == min(i, 2)
        assert gw.breaker_state == ("CLOSED" if i == 1 else "OPEN")
    now = 6
    slow = False
    assert gw.step(retrieval_env(catalog), SEARCH).observation["status"] == "OK"
    assert states[-1] == "HALF_OPEN"
    assert gw.mcp_calls == 3 and gw.fallback_calls == 3
    assert gw.breaker_state == "CLOSED" and gw.consecutive_failures == 0


def test_recorded_observations_match_local(catalog):
    env = retrieval_env(catalog)
    local = retrieval_env(catalog)
    gw = MCPToolGateway(build_catalog_mcp_server(env.services))
    for action in [
        SEARCH,
        ToolCallAction(tool="filter_catalog", arguments={"category": "bags"}),
        ToolCallAction(tool="get_items", arguments={"sku_ids": ["b", "a"]}),
    ]:
        if env.state.active_role == "planner":
            delegate = ToolCallAction(tool="delegate", arguments={"role": "retrieval"})
            env.step(delegate)
            local.step(delegate)
        assert gw.step(env, action).observation == local.step(action).observation
    assert gw.mcp_calls == 3 and gw.fallback_calls == 0


def test_bundle_completes_during_outage(catalog):
    def slow(tool):
        time.sleep(0.05)

    server = build_catalog_mcp_server(OnlineRuntime(catalog).services, fault_injector=slow)
    gw = MCPToolGateway(server, timeout_s=0.02, max_retries=0, failure_threshold=2)
    with TestClient(create_app(OnlineRuntime(catalog, tool_gateway=gw))) as client:
        for i in range(3):
            name, final = stream(client, dict(BUNDLE, session_id=f"outage-{i}"))[-1]
            assert name == "final" and final["applied_coupon_id"] == "save"
            assert sorted(final["selected_skus"]) == ["a", "b"]
    assert gw.breaker_state == "OPEN" and gw.mcp_calls == 2
    assert gw.fallback_calls >= 3 and gw.retry_count == 0

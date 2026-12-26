import asyncio
import json
import time
from collections.abc import Callable
from threading import Lock
from typing import Any, Literal

from mcp import Client
from mcp.server import MCPServer

from ...environment.bundle_solver import eligible
from ...environment.shopping_env import ShoppingEnv
from ...retrieval.services import CatalogServices
from ...schemas import StepResult, ToolCallAction


def build_catalog_mcp_server(
    services: CatalogServices, *, fault_injector: Callable[[str], None] | None = None
) -> MCPServer:
    server = MCPServer("agent-sr-catalog")

    @server.tool()
    def lexical_search(query: str, top_k: int = 10) -> dict[str, Any]:
        if fault_injector:
            fault_injector("lexical_search")
        return {"scores": services.catalog.search(query, min(top_k, 25))}

    @server.tool()
    def filter_catalog(
        query: str, category: str | None = None, max_price_cents: int | None = None,
        attributes: dict[str, Any] | None = None, top_k: int = 25,
    ) -> dict[str, Any]:
        if fault_injector:
            fault_injector("filter_catalog")
        hits = services.structured_filter(
            query, category, max_price_cents, attributes or {}, min(top_k, 25), None
        )
        return {"scores": hits}

    @server.tool()
    def get_items(sku_ids: list[str]) -> dict[str, Any]:
        if fault_injector:
            fault_injector("get_items")
        return {"scores": {sku: 1.0 for sku in sku_ids if sku in services.catalog.items}}

    return server


class MCPToolGateway:
    def __init__(
        self, server: MCPServer, *, timeout_s: float = 0.5, max_retries: int = 1,
        failure_threshold: int = 2, recovery_timeout_s: float = 5.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.server = server
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.failure_threshold = failure_threshold
        self.recovery_timeout_s = recovery_timeout_s
        self.clock = clock
        self.breaker_state: Literal["CLOSED", "OPEN", "HALF_OPEN"] = "CLOSED"
        self.consecutive_failures = 0
        self.mcp_calls = 0
        self.retry_count = 0
        self.fallback_calls = 0
        self._opened_at = 0.0
        self._generation = 0
        self._lock = Lock()

    # 官方 MCP 协议通过 list_tools 发现工具及其 JSON Schema。
    # call_tool 传递结构化参数和结果，使工具服务进程与 Agent 运行时解耦。
    async def list_mcp_tools(self) -> list[dict[str, Any]]:
        async with Client(self.server) as client:
            res = await client.list_tools()
            return [{"name": t.name, "inputSchema": t.input_schema} for t in res.tools]

    async def _call_mcp_async(self, tool: str, arguments: dict[str, Any]) -> dict[str, float]:
        async def invoke():
            async with Client(self.server, raise_exceptions=True) as client:
                res = await client.call_tool(tool, arguments)
                if getattr(res, "is_error", False):
                    raise RuntimeError("mcp tool error")
                data = getattr(res, "structured_content", None) or json.loads(res.content[0].text)
                return data["scores"]

        return await asyncio.wait_for(invoke(), timeout=self.timeout_s)

    def step(self, env: ShoppingEnv, action: ToolCallAction) -> StepResult:
        # Harness 的 validate_action 能识别 INVALID_FORMAT、WRONG_ROLE 和
        # HALLUCINATED_SKU 等确定性调用错误，重试无益，直接交给环境处理。
        # 仅对 MCP 超时、传输异常等瞬时故障最多重试 max_retries 次。
        if action.tool not in ("lexical_search", "filter_catalog", "get_items"):
            return env.step(action)
        if env.harness.validate_action(env.state, action):
            return env.step(action)

        # 连续失败使 CLOSED 转为 OPEN，在 recovery_timeout_s 内立即回退到
        # 本地 env.step（等待 0ms），避免级联超时。冷却后仅放行一次 HALF_OPEN
        # 探测，成功则关闭，失败则重新打开；旧请求的结果不能改变新一轮状态。
        with self._lock:
            if self.breaker_state == "OPEN" and self.clock() - self._opened_at >= self.recovery_timeout_s:
                self.breaker_state = "HALF_OPEN"
                attempts = 1
            elif self.breaker_state == "CLOSED":
                attempts = 1 + self.max_retries
            else:
                self.fallback_calls += 1
                attempts = 0
            generation = self._generation
        if not attempts:
            return env.step(action)

        arguments = action.validated_args().model_dump()
        if action.tool == "filter_catalog":
            arguments["query"] = env.state.query
        for attempt in range(attempts):
            with self._lock:
                self.mcp_calls += 1
                if attempt:
                    self.retry_count += 1
            try:
                hits = asyncio.run(self._call_mcp_async(action.tool, arguments))
            except Exception:
                continue
            with self._lock:
                if generation == self._generation:
                    self.consecutive_failures = 0
                    self.breaker_state = "CLOSED"
            if action.tool == "filter_catalog":
                hits = {sku: score for sku, score in hits.items()
                        if eligible(env.catalog.items[sku], env.state.hard_constraints)}
            temp_ids = env._ids.copy()
            facts = []
            for sku, score in hits.items():
                key = temp_ids.setdefault(sku, f"C{len(temp_ids) + 1:02d}")
                facts.append(dict(**env.catalog.items[sku].model_dump(), local_id=key, score=score))
            obs = {"status": "OK" if hits else "EMPTY", "items": facts, "scores": hits}
            return env.transition(action, obs)

        with self._lock:
            if generation == self._generation:
                self.consecutive_failures += 1
                if self.breaker_state == "HALF_OPEN" or self.consecutive_failures >= self.failure_threshold:
                    self.breaker_state = "OPEN"
                    self._opened_at = self.clock()
                    self._generation += 1
            self.fallback_calls += 1
        return env.step(action)

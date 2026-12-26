"""Benchmark the online SSE runtime over loopback TCP or in-process ASGI."""
import argparse, asyncio, json, socket, statistics, sys, threading
from contextlib import asynccontextmanager
from itertools import cycle, islice
from pathlib import Path
from time import perf_counter
from typing import Any
from uuid import uuid4

import httpx, uvicorn
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from agent_sr.retrieval import CatalogIndex
from agent_sr.schemas import CatalogItem
from agent_sr.serving.online import (MCPToolGateway, OnlineRuntime, SQLiteCheckpointer,
                                     build_catalog_mcp_server, create_app)

STREAM = "/v1/sessions/stream"
POLICY = "RuleMockPolicy (CPU online runtime + 250k BM25S + CP-SAT + MCP + SQLite WAL)"

def load_catalog(folder):
    reviews = folder / "track_b_reviews"
    if (reviews / "summary.json").exists():
        index = reviews / "bm25s" / json.loads((reviews / "summary.json").read_text())["version"]
        if index.is_dir():
            return CatalogIndex.load(index)
    path = reviews / "catalog_real.jsonl"
    with (path if path.exists() else folder / "catalog.jsonl").open() as rows:
        return CatalogIndex([CatalogItem.model_validate_json(row) for row in rows if row.strip()])

@asynccontextmanager
async def endpoint(app, transport):
    if transport == "asgi":
        yield dict(base_url="http://test", transport=httpx.ASGITransport(app=app))
        return
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning", loop="asyncio"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            while not server.started:
                if not thread.is_alive():
                    raise RuntimeError("uvicorn failed to start")
                await asyncio.sleep(.01)
            yield dict(base_url=f"http://127.0.0.1:{sock.getsockname()[1]}")
        finally:
            server.should_exit = True
            await asyncio.to_thread(thread.join)

async def active(client):
    return (await client.get("/health")).raise_for_status().json()["active_slow_tasks"]

async def gates(client, task):
    sid = uuid4().hex
    path = f"/v1/sessions/{sid}"
    first = await client.post(STREAM, json=dict(task, session_id=sid, max_budget_cents=None))
    body = dict(expected_version=1, max_budget_cents=task["max_budget_cents"])
    kwargs = dict(json=body, headers={"Idempotency-Key": sid})
    resumed = await client.post(path + "/resume", **kwargs)
    stale = await client.post(path + "/resume", json=body)
    replay = await client.post(path + "/resume", **kwargs)
    ok = (first.status_code == 200 and "event: clarify\n" in first.text
          and json.loads(first.text.split("data: ", 1)[1])["version"] == 1
          and resumed.status_code == 200 and "event: final\n" in resumed.text
          and (await client.get(path)).json()["status"] == "COMPLETED")
    return dict(clarify_and_resume_ok=ok, optimistic_conflict_409_ok=stale.status_code == 409,
                idempotent_replay_ok=replay.status_code == 200 and replay.content == resumed.content,
                zero_leak_health_ok=await active(client) == 0)

async def measure(client, payload):
    start, preview, event, data = perf_counter(), None, "", ""
    # client.post 会缓冲整个响应，等到 final 才返回，会把首屏耗时算成总耗时。
    # 用 stream 和 aiter_lines 逐行读取，在首个 preview 的帧尾空行立即用 perf_counter 计时。
    try:
        async with client.stream("POST", STREAM, json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if line.startswith("event: "):
                    event = line[7:]
                elif line.startswith("data: "):
                    data = line[6:]
                elif not line:
                    elapsed = (perf_counter() - start) * 1000
                    if event == "preview" and preview is None:
                        preview = elapsed
                    if event == "final" and preview is not None:
                        source = json.loads(data)["source"]
                        if source in ("fast_path", "slow_path"):
                            return preview, elapsed, source
                    event = data = ""
    except (httpx.HTTPError, ValueError, KeyError):
        return None

def stats(values):
    cuts = statistics.quantiles(values, n=100, method="inclusive") if len(values) >= 2 else values * 99
    return {k: round(v, 3) for k, v in zip(("p50", "p95", "p99", "mean"),
            (cuts[49], cuts[94], cuts[98], statistics.mean(values)))} if values else {}

async def wave(client, tasks, c):
    sem = asyncio.Semaphore(c)
    async def request(idx, task):
        async with sem:
            return await measure(client, dict(task, session_id=f"bench-c{c}-{idx}"))

    start = perf_counter()
    results = await asyncio.gather(*(request(i, task) for i, task in enumerate(tasks)))
    wall = perf_counter() - start
    good = [r for r in results if r]
    return dict(first_screen_ms=stats([r[0] for r in good]), final_delivery_ms=stats([r[1] for r in good]),
                qps=round(len(tasks) / wall, 2), error_rate=(len(tasks) - len(good)) / len(tasks),
                slow_route_rate=sum(r[2] == "slow_path" for r in good) / len(tasks),
                active_slow_tasks_after=await active(client))

async def run_benchmark(data_dir=ROOT / "data/processed", split="test", n_requests=300,
                        concurrencies=(1, 8, 32), transport="tcp",
                        output_dir=ROOT / "artifacts/online_bench") -> dict[str, Any]:
    if n_requests < 1 or not concurrencies or min(concurrencies) < 1:
        raise ValueError("request count and concurrency must be positive")
    folder = data_dir / "track_c_tasks"
    if not folder.is_dir():
        data_dir = folder = data_dir if (data_dir / "test.jsonl").exists() else ROOT / "artifacts/phase0_demo"
        split = "test"
    with (folder / f"{split}.jsonl").open() as rows:
        budgeted = (dict(t, **t["hard_constraints"]) for t in map(json.loads, rows)
                    if t["hard_constraints"].get("max_budget_cents") is not None)
        tasks = list(islice(cycle(budgeted), n_requests))
    if not tasks:
        raise ValueError("Timing preview and final requires budgeted tasks")
    output_dir.mkdir(parents=True, exist_ok=True)
    rt = OnlineRuntime(load_catalog(data_dir), checkpointer=SQLiteCheckpointer(output_dir / "bench_sessions.sqlite3"),
                       max_concurrency=16)
    rt.tool_gateway = MCPToolGateway(build_catalog_mcp_server(rt.services))
    summary = dict(transport=transport, catalog_size=len(rt.catalog.items), n_requests=n_requests, policy_backend=POLICY)
    report = ["# Online SSE benchmark", "", *(f"- {k} = {v}" for k, v in summary.items())]
    # 先预热四次，避免冷启动开销混入计时。所有波次共享连接池，容量覆盖最大并发。
    # gather 一次调度全部请求，Semaphore(c) 限制在途数，避免连接池排队干扰并发测量。
    limits = httpx.Limits(max_connections=max(64, max(concurrencies) * 2))
    async with endpoint(create_app(rt), transport) as options, httpx.AsyncClient(
            **options, limits=limits, timeout=120, trust_env=False) as client:
        summary["reliability"] = await gates(client, tasks[0])
        report.extend(f"- {k} = {v}" for k, v in summary["reliability"].items())
        for i in range(4):
            await measure(client, dict(tasks[i % len(tasks)], session_id=f"warm-{i}"))
        report += ["", "| C | QPS | Preview ms (p50/p95/p99/mean) | Final ms (same) | Slow | Errors | Active |",
                   "|---|---|---|---|---|---|---|"]
        summary["waves"] = {}
        for c in concurrencies:
            row = summary["waves"][f"c{c}"] = await wave(client, tasks, c)
            cells = [" / ".join(map(str, row[key].values())) or "N/A" for key in ("first_screen_ms", "final_delivery_ms")]
            report.append(f"| {c} | {row['qps']} | {cells[0]} | {cells[1]} | {row['slow_route_rate']:.2%} | "
                          f"{row['error_rate']:.2%} | {row['active_slow_tasks_after']} |")
    (output_dir / "online_bench_report.md").write_text("\n".join(report) + "\n")
    (output_dir / "online_bench_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--split", choices=("test", "test_hard"), default="test")
    parser.add_argument("--n-requests", type=int, default=300)
    parser.add_argument("--concurrencies", type=lambda s: tuple(map(int, s.split(","))), default="1,8,32")
    parser.add_argument("--transport", choices=("tcp", "asgi"), default="tcp")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts/online_bench")
    asyncio.run(run_benchmark(**vars(parser.parse_args())))

# Online SSE benchmark

- transport = tcp
- catalog_size = 250000
- n_requests = 10000
- policy_backend = RuleMockPolicy (CPU online runtime + 250k BM25S + CP-SAT + MCP + SQLite WAL)
- clarify_and_resume_ok = True
- optimistic_conflict_409_ok = True
- idempotent_replay_ok = True
- zero_leak_health_ok = True

| C | QPS | Preview ms (p50/p95/p99/mean) | Final ms (same) | Slow | Errors | Active |
|---|---|---|---|---|---|---|
| 1 | 61.73 | 6.873 / 15.512 / 29.063 / 8.228 | 16.759 / 31.548 / 45.489 / 16.061 | 59.00% | 0.00% | 0 |
| 8 | 81.7 | 44.15 / 79.798 / 98.308 / 50.042 | 101.673 / 173.754 / 282.324 / 96.194 | 59.00% | 0.00% | 0 |
| 32 | 64.88 | 192.614 / 320.505 / 621.941 / 210.929 | 532.191 / 963.093 / 1141.455 / 479.114 | 59.00% | 0.00% | 0 |

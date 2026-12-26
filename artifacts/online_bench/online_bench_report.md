# Online SSE benchmark

- transport = tcp
- catalog_size = 250000
- n_requests = 300
- policy_backend = RuleMockPolicy (CPU online runtime + 250k BM25S + CP-SAT + MCP + SQLite WAL)
- clarify_and_resume_ok = True
- optimistic_conflict_409_ok = True
- idempotent_replay_ok = True
- zero_leak_health_ok = True

| C | QPS | Preview ms (p50/p95/p99/mean) | Final ms (same) | Slow | Errors | Active |
|---|---|---|---|---|---|---|
| 1 | 69.45 | 6.952 / 14.428 / 27.385 / 8.02 | 13.542 / 29.351 / 50.474 / 14.275 | 53.33% | 0.00% | 0 |
| 8 | 105.28 | 36.02 / 66.79 / 74.447 / 40.398 | 77.675 / 141.459 / 161.105 / 73.966 | 53.33% | 0.00% | 0 |
| 32 | 95.24 | 151.78 / 247.052 / 345.351 / 160.156 | 311.029 / 672.047 / 809.827 / 313.675 | 53.33% | 0.00% | 0 |

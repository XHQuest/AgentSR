# Phase 2.5 rebaseline

Track A is frozen. Its Phase 1 NDCG is carried forward.

## val

| Policy | Verified success | Violations after verification |
|---|---:|---:|
| s1_frozen | 81.50% | 0.00% |
| s2_frozen | 81.30% | 0.00% |
| a2_s1_v2 | 59.90% | 0.00% |
| s2_v2 | 74.90% | 0.00% |
| f0 | 74.40% | 0.00% |
| f1 | 91.30% | 0.00% |

F1 latency was 5.3 ms at p50 and 36.3 ms at p99.
- s1_frozen double replay passed on 100.0% of 50 traces.
- s2_frozen double replay passed on 100.0% of 50 traces.
- a2_s1_v2 double replay passed on 100.0% of 50 traces.
- s2_v2 double replay passed on 100.0% of 50 traces.
- a2_s1_v2 regression gates passed
- s2_v2 regression gates passed
- A2 vs s1_frozen -21.60% (95% CI -25.40% to -17.80%, sign test p = 9.999e-05)
- A2 vs s2_v2 -15.00% (95% CI -18.80% to -11.30%, sign test p = 9.999e-05)
- A2 vs f1 -31.40% (95% CI -35.20% to -27.79%, sign test p = 9.999e-05)

## test

| Policy | Verified success | Violations after verification |
|---|---:|---:|
| s1_frozen | 82.80% | 0.00% |
| s2_frozen | 82.40% | 0.00% |
| a2_s1_v2 | 62.70% | 0.00% |
| s2_v2 | 77.70% | 0.00% |
| f0 | 76.20% | 0.00% |
| f1 | 92.00% | 0.00% |

F1 latency was 5.3 ms at p50 and 43.8 ms at p99.
- s1_frozen double replay passed on 100.0% of 50 traces.
- s2_frozen double replay passed on 100.0% of 50 traces.
- a2_s1_v2 double replay passed on 100.0% of 50 traces.
- s2_v2 double replay passed on 100.0% of 50 traces.
- a2_s1_v2 regression gates passed
- s2_v2 regression gates passed
- A2 vs s1_frozen -20.10% (95% CI -23.90% to -16.20%, sign test p = 9.999e-05)
- A2 vs s2_v2 -15.00% (95% CI -18.70% to -11.10%, sign test p = 9.999e-05)
- A2 vs f1 -29.30% (95% CI -33.30% to -25.60%, sign test p = 9.999e-05)

## test_hard

| Policy | Verified success | Violations after verification |
|---|---:|---:|
| s1_frozen | 48.33% | 0.00% |
| s2_frozen | 50.33% | 0.00% |
| a2_s1_v2 | 32.67% | 0.00% |
| s2_v2 | 11.67% | 0.00% |
| f0 | 73.67% | 0.00% |
| f1 | 65.00% | 0.00% |

F1 latency was 6.7 ms at p50 and 34.6 ms at p99.
Clause retrieval verified 98.18% of 220 feasible descriptive requests.
- s1_frozen double replay passed on 100.0% of 50 traces.
- s2_frozen double replay passed on 100.0% of 50 traces.
- a2_s1_v2 double replay passed on 100.0% of 50 traces.
- s2_v2 double replay passed on 100.0% of 50 traces.
- a2_s1_v2 regression gates passed
- s2_v2 regression gates passed
- A2 vs s1_frozen -15.67% (95% CI -23.67% to -6.67%, sign test p = 0.0005)
- A2 vs s2_v2 +21.00% (95% CI +15.33% to +27.33%, sign test p = 9.999e-05)
- A2 vs f1 -32.33% (95% CI -39.34% to -23.99%, sign test p = 9.999e-05)


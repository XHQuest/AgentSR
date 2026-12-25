# Phase 5 Industrial Serving, Cost-Aware Routing & Zero-Leakage ShoppingBench Report

## 1. Fast-Slow Distillation (`F2`) & Cost-Aware Routing (`test` & `test_hard`)

### test (F1 + A0)

Modeled First-Screen / Blocking P99 (ms)

| Routing Policy | Verified Success | Slow Route Rate | Modeled First-Screen P99 (ms) | Modeled Blocking P99 (ms) |
|---|---:|---:|---:|---:|
| Always_Fast | 92.00% | 0.0% | 5.33 | 5.33 |
| Learned_Positive_NetGain | 92.00% | 5.1% | 8.35 | 1009.76 |
| Random_Router | 91.00% | 25.0% | 5.34 | 1006.75 |
| Rule_Router | 90.90% | 25.0% | 5.48 | 1006.89 |
| Learned_Cost_Aware_Router | 92.20% | 25.0% | 8.35 | 1009.76 |
| Always_Slow | 90.30% | 100.0% | 5.33 | 1006.74 |
| Oracle_Upper_Bound | 93.40% | 1.4% | 5.33 | 1006.74 |

### test (F2 + A0)

Modeled First-Screen / Blocking P99 (ms)

| Routing Policy | Verified Success | Slow Route Rate | Modeled First-Screen P99 (ms) | Modeled Blocking P99 (ms) |
|---|---:|---:|---:|---:|
| Always_Fast | 88.10% | 0.0% | 53.90 | 53.90 |
| Learned_Positive_NetGain | 91.20% | 12.7% | 56.90 | 1009.73 |
| Random_Router | 87.70% | 25.0% | 53.91 | 1006.75 |
| Rule_Router | 90.50% | 25.0% | 54.05 | 1006.89 |
| Learned_Cost_Aware_Router | 91.40% | 25.0% | 56.90 | 1009.73 |
| Always_Slow | 90.30% | 100.0% | 53.90 | 1006.74 |
| Oracle_Upper_Bound | 92.70% | 4.6% | 53.90 | 1006.74 |

### test (F1 + R0 transfer)

Modeled First-Screen / Blocking P99 (ms)

| Routing Policy | Verified Success | Slow Route Rate | Modeled First-Screen P99 (ms) | Modeled Blocking P99 (ms) |
|---|---:|---:|---:|---:|
| Always_Fast | 92.00% | 0.0% | 5.33 | 5.33 |
| Learned_Positive_NetGain | 92.10% | 5.1% | 8.33 | 1231.50 |
| Random_Router | 92.20% | 25.0% | 5.34 | 1228.51 |
| Rule_Router | 92.70% | 25.0% | 5.48 | 1228.65 |
| Learned_Cost_Aware_Router | 92.60% | 25.0% | 8.33 | 1231.50 |
| Always_Slow | 92.80% | 100.0% | 5.33 | 1228.50 |
| Oracle_Upper_Bound | 94.70% | 2.7% | 5.33 | 1228.50 |

### test_hard (F1 + A0)

Modeled First-Screen / Blocking P99 (ms)

| Routing Policy | Verified Success | Slow Route Rate | Modeled First-Screen P99 (ms) | Modeled Blocking P99 (ms) |
|---|---:|---:|---:|---:|
| Always_Fast | 65.00% | 0.0% | 6.73 | 6.73 |
| Learned_Positive_NetGain | 65.67% | 2.3% | 8.95 | 1724.22 |
| Random_Router | 66.67% | 25.0% | 6.74 | 1722.01 |
| Rule_Router | 70.33% | 25.0% | 6.88 | 1722.15 |
| Learned_Cost_Aware_Router | 70.67% | 25.0% | 8.95 | 1724.22 |
| Always_Slow | 64.33% | 100.0% | 6.73 | 1722.00 |
| Oracle_Upper_Bound | 79.67% | 14.7% | 6.73 | 1722.00 |

### test_hard (F2 + A0)

Modeled First-Screen / Blocking P99 (ms)

| Routing Policy | Verified Success | Slow Route Rate | Modeled First-Screen P99 (ms) | Modeled Blocking P99 (ms) |
|---|---:|---:|---:|---:|
| Always_Fast | 75.33% | 0.0% | 53.94 | 53.94 |
| Learned_Positive_NetGain | 75.67% | 41.7% | 56.18 | 1724.24 |
| Random_Router | 73.67% | 25.0% | 53.95 | 1722.01 |
| Rule_Router | 76.67% | 25.0% | 54.09 | 1722.15 |
| Learned_Cost_Aware_Router | 74.33% | 25.0% | 56.18 | 1724.24 |
| Always_Slow | 64.33% | 100.0% | 53.94 | 1722.00 |
| Oracle_Upper_Bound | 84.33% | 9.0% | 53.94 | 1722.00 |

### test_hard (F1 + R0 transfer)

Modeled First-Screen / Blocking P99 (ms)

| Routing Policy | Verified Success | Slow Route Rate | Modeled First-Screen P99 (ms) | Modeled Blocking P99 (ms) |
|---|---:|---:|---:|---:|
| Always_Fast | 65.00% | 0.0% | 6.73 | 6.73 |
| Learned_Positive_NetGain | 65.67% | 2.3% | 8.97 | 1836.24 |
| Random_Router | 61.00% | 25.0% | 6.74 | 1834.01 |
| Rule_Router | 69.67% | 25.0% | 6.88 | 1834.15 |
| Learned_Cost_Aware_Router | 67.67% | 25.0% | 8.97 | 1836.24 |
| Always_Slow | 50.67% | 100.0% | 6.73 | 1834.00 |
| Oracle_Upper_Bound | 76.67% | 11.7% | 6.73 | 1834.00 |

## 2. Measured 5-Dim Real Wall-Clock Concurrency Latency (N=200)

- Fast Path `F2` Concurrency `C=1` P99: `52.78 ms` (`C=16` P99: `255.69 ms`)
- Slow Path `C=1` TTFT P99: `40.97 ms`, TPOT P99: `38.9 ms`
- Slow Path C=1, tool budget 6, P99 7916.33 ms
- Routed blocking C=1 P99 7836.79 ms
- Routed Two-Tier First-Screen `C=1` P99: `58.95 ms` (`C=16` First-Screen P99: `250.96 ms`)

## 3. External Zero-Leakage `ShoppingBench` (`750` Intents: Product / Shop / Voucher)

| Policy Arm | Overall | Product | Shop | Voucher | Rule Match |
|---|---:|---:|---:|---:|---:|
| fast_f1_ext | 26.00% | 42.80% | 22.40% | 12.80% | 0.6460 |
| a2_sft_raw | 10.40% | 26.40% | 0.40% | 4.40% | 0.4732 |
| a0_full_rl_raw | 10.53% | 26.40% | 0.40% | 4.80% | 0.4340 |
| a2_sft_assisted | 23.20% | 40.40% | 18.00% | 11.20% | 0.6056 |
| a0_full_rl_assisted | 23.73% | 40.00% | 20.40% | 10.80% | 0.6031 |

> 150 Web SimpleQA cases require live external Google Serper API (`SERPER_KEY`) and are excluded under offline zero-leakage evaluation; all 750/750 offline e-commerce intents (250 Product + 250 Shop + 250 Voucher) are evaluated.

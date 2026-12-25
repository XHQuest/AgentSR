# Phase 2 · Track C

## S1 training

Validation loss 0.00435, token accuracy 99.83%

## S1 · multi_agent

| Metric | Overall | L1 | L2 | L3 | L4 | L5 |
|---|---:|---:|---:|---:|---:|---:|
| verified_success_rate | 0.558 | 0.89806 | 1 | 0.14732 | 0.017094 | 1 |
| raw_violation_rate | 0 | 0 | 0 | 0 | 0 | 0 |
| post_verifier_violation_rate | 0 | 0 | 0 | 0 | 0 | 0 |
| post_hard_violation | 0 | 0 | 0 | 0 | 0 | 0 |
| post_hallucinated_sku | 0 | 0 | 0 | 0 | 0 | 0 |
| hallucinated_sku_rate | 0 | 0 | 0 | 0 | 0 | 0 |
| bundle_coverage | 1 | 1 | 1 | 1 | 1 | 0 |
| repair_success_rate | 0 | 0 | 0 | 0 | 0 | 0 |
| false_abstention_rate | 0 | 0 | 0 | 0 | 0 | 0 |
| infeasible_f1 | 1 | 0 | 0 | 0 | 0 | 1 |
| redundant_tool_rate | 0.077391 | 0 | 0 | 0.11028 | 0.1622 | 0.0071429 |
| cost_per_success | 0.31089 | 0.15738 | 0.14291 | 1.4315 | 12.413 | 0.13891 |
| category_entropy | 1.0675 | 0.78253 | 0.84219 | 1.0948 | 1.0936 | 0 |
| count | 1000 | 206 | 198 | 224 | 234 | 138 |
| model_turns | 5936 | 1030 | 990 | 1566 | 1652 | 698 |
| avg_tool_calls | 2.468 | 2 | 2 | 2.9955 | 3.0299 | 2.029 |
| avg_steps | 5.936 | 5 | 5 | 6.9911 | 7.0598 | 5.058 |
| format_valid_rate | 1 | 1 | 1 | 1 | 1 | 1 |
| invalid_json | 0 | 0 | 0 | 0 | 0 | 0 |
| bad_tool_args | 0 | 0 | 0 | 0 | 0 | 0 |
| wrong_role | 0 | 0 | 0 | 0 | 0 | 0 |

## S2 training

Validation loss 0.00472, token accuracy 99.85%

## S2 · single_agent

| Metric | Overall | L1 | L2 | L3 | L4 | L5 |
|---|---:|---:|---:|---:|---:|---:|
| verified_success_rate | 0.567 | 0.89806 | 1 | 0.18304 | 0.021368 | 1 |
| raw_violation_rate | 0 | 0 | 0 | 0 | 0 | 0 |
| post_verifier_violation_rate | 0 | 0 | 0 | 0 | 0 | 0 |
| post_hard_violation | 0 | 0 | 0 | 0 | 0 | 0 |
| post_hallucinated_sku | 0 | 0 | 0 | 0 | 0 | 0 |
| hallucinated_sku_rate | 0 | 0 | 0 | 0 | 0 | 0 |
| bundle_coverage | 1 | 1 | 1 | 1 | 1 | 0 |
| repair_success_rate | 0 | 0 | 0 | 0 | 0 | 0 |
| false_abstention_rate | 0 | 0 | 0 | 0 | 0 | 0 |
| infeasible_f1 | 1 | 0 | 0 | 0 | 0 | 1 |
| redundant_tool_rate | 0.071714 | 0.0032154 | 0 | 0.13636 | 0.12818 | 0.0048077 |
| cost_per_success | 0.39499 | 0.21426 | 0.1928 | 1.454 | 12.182 | 0.18569 |
| category_entropy | 1.0675 | 0.78253 | 0.84219 | 1.0948 | 1.0936 | 0 |
| count | 1000 | 206 | 198 | 224 | 234 | 138 |
| model_turns | 4500 | 828 | 792 | 1148 | 1178 | 554 |
| avg_tool_calls | 3.5 | 3.0194 | 3 | 4.125 | 4.0342 | 3.0145 |
| avg_steps | 8 | 7.0388 | 7 | 9.25 | 9.0684 | 7.029 |
| format_valid_rate | 1 | 1 | 1 | 1 | 1 | 1 |
| invalid_json | 0 | 0 | 0 | 0 | 0 | 0 |
| bad_tool_args | 0 | 0 | 0 | 0 | 0 | 0 |
| wrong_role | 0 | 0 | 0 | 0 | 0 | 0 |

S1 − S2 verified success -0.90% (paired 95% CI [-1.90%, +0.10%], p = 0.092)

# Phase 3 Agentic RL & Outer Loop Summary

## val

| Arm | Verified Success | Mean Quality | Avg Tool Calls | Unique SKUs | Format Valid | Post Violations |
|---|---:|---:|---:|---:|---:|---:|
| a2_s1_v2_lite | 81.50% | 0.3775 | 2.51 | 640 | 100.00% | 0.00% |
| r0_vanilla_grpo | 81.40% | 0.3774 | 2.38 | 639 | 100.00% | 0.00% |
| r1_gigpo_passive | 81.80% | 0.3816 | 2.50 | 656 | 100.00% | 0.00% |
| r2_gigpo_branch | 81.50% | 0.3776 | 2.36 | 640 | 100.00% | 0.00% |
| r3_rank_grpo | 80.00% | 0.3782 | 2.26 | 623 | 100.00% | 0.00% |
| r4_outer_loop | 80.90% | 0.3766 | 2.19 | 637 | 100.00% | 0.00% |
| c30 | 81.20% | 0.3772 | 2.45 | 638 | 100.00% | 0.00% |

- `r0_vanilla_grpo` vs `a2_s1_v2_lite`: -0.10% (95% CI [-0.30%, +0.00%], sign-test p=1)
- `r1_gigpo_passive` vs `r0_vanilla_grpo`: +0.40% (95% CI [-0.10%, +0.90%], sign-test p=0.2188)
- `r2_gigpo_branch` vs `r0_vanilla_grpo`: +0.10% (95% CI [+0.00%, +0.30%], sign-test p=1)
- `r2_gigpo_branch` vs `r1_gigpo_passive`: -0.30% (95% CI [-0.80%, +0.10%], sign-test p=0.375)
- `r2_gigpo_branch` vs `a2_s1_v2_lite`: +0.00% (95% CI [+0.00%, +0.00%], sign-test p=1)
- `r3_rank_grpo` vs `r2_gigpo_branch`: -1.50% (95% CI [-2.60%, -0.60%], sign-test p=0.007812)
- `r4_outer_loop` vs `r2_gigpo_branch`: -0.60% (95% CI [-1.40%, +0.00%], sign-test p=0.25)
- `r4_outer_loop` vs `r3_rank_grpo`: +0.90% (95% CI [+0.20%, +1.80%], sign-test p=0.0625)
- `r4_outer_loop` vs `r0_vanilla_grpo`: -0.50% (95% CI [-1.20%, +0.00%], sign-test p=0.25)
- `r4_outer_loop` vs `a2_s1_v2_lite`: -0.60% (95% CI [-1.40%, +0.00%], sign-test p=0.25)

## test

| Arm | Verified Success | Mean Quality | Avg Tool Calls | Unique SKUs | Format Valid | Post Violations |
|---|---:|---:|---:|---:|---:|---:|
| a2_s1_v2_lite | 82.60% | 0.3744 | 2.49 | 618 | 100.00% | 0.00% |
| r0_vanilla_grpo | 82.60% | 0.3744 | 2.35 | 618 | 100.00% | 0.00% |
| r1_gigpo_passive | 82.80% | 0.3790 | 2.46 | 636 | 99.88% | 0.00% |
| r2_gigpo_branch | 82.60% | 0.3744 | 2.33 | 618 | 100.00% | 0.00% |
| r3_rank_grpo | 81.30% | 0.3786 | 2.23 | 600 | 100.00% | 0.00% |
| r4_outer_loop | 82.00% | 0.3758 | 2.18 | 608 | 100.00% | 0.00% |

- `r0_vanilla_grpo` vs `a2_s1_v2_lite`: +0.00% (95% CI [+0.00%, +0.00%], sign-test p=1)
- `r1_gigpo_passive` vs `r0_vanilla_grpo`: +0.20% (95% CI [-0.40%, +0.80%], sign-test p=0.75)
- `r2_gigpo_branch` vs `r0_vanilla_grpo`: +0.00% (95% CI [+0.00%, +0.00%], sign-test p=1)
- `r2_gigpo_branch` vs `r1_gigpo_passive`: -0.20% (95% CI [-0.80%, +0.40%], sign-test p=0.75)
- `r2_gigpo_branch` vs `a2_s1_v2_lite`: +0.00% (95% CI [+0.00%, +0.00%], sign-test p=1)
- `r3_rank_grpo` vs `r2_gigpo_branch`: -1.30% (95% CI [-2.30%, -0.50%], sign-test p=0.007812)
- `r4_outer_loop` vs `r2_gigpo_branch`: -0.60% (95% CI [-1.30%, -0.10%], sign-test p=0.125)
- `r4_outer_loop` vs `r3_rank_grpo`: +0.70% (95% CI [+0.10%, +1.50%], sign-test p=0.125)
- `r4_outer_loop` vs `r0_vanilla_grpo`: -0.60% (95% CI [-1.30%, -0.10%], sign-test p=0.125)
- `r4_outer_loop` vs `a2_s1_v2_lite`: -0.60% (95% CI [-1.30%, -0.10%], sign-test p=0.125)

## test_hard

| Arm | Verified Success | Mean Quality | Avg Tool Calls | Unique SKUs | Format Valid | Post Violations |
|---|---:|---:|---:|---:|---:|---:|
| a2_s1_v2_lite | 44.33% | 0.1823 | 3.69 | 219 | 100.00% | 0.00% |
| r0_vanilla_grpo | 39.33% | 0.1823 | 3.51 | 219 | 99.96% | 0.00% |
| r1_gigpo_passive | 34.33% | 0.1868 | 3.42 | 217 | 99.39% | 0.00% |
| r2_gigpo_branch | 37.00% | 0.1829 | 3.48 | 219 | 100.00% | 0.00% |
| r3_rank_grpo | 45.67% | 0.2152 | 2.52 | 180 | 100.00% | 0.00% |
| r4_outer_loop | 49.00% | 0.1954 | 2.94 | 208 | 100.00% | 0.00% |

- `r0_vanilla_grpo` vs `a2_s1_v2_lite`: -5.00% (95% CI [-8.00%, -2.00%], sign-test p=0.0029)
- `r1_gigpo_passive` vs `r0_vanilla_grpo`: -5.00% (95% CI [-8.33%, -1.67%], sign-test p=0.006699)
- `r2_gigpo_branch` vs `r0_vanilla_grpo`: -2.33% (95% CI [-4.33%, -0.67%], sign-test p=0.01562)
- `r2_gigpo_branch` vs `r1_gigpo_passive`: +2.67% (95% CI [-0.33%, +5.67%], sign-test p=0.1132)
- `r2_gigpo_branch` vs `a2_s1_v2_lite`: -7.33% (95% CI [-10.67%, -4.33%], sign-test p=0.0003)
- `r3_rank_grpo` vs `r2_gigpo_branch`: +8.67% (95% CI [+4.00%, +13.33%], sign-test p=0.0005999)
- `r4_outer_loop` vs `r2_gigpo_branch`: +12.00% (95% CI [+8.00%, +16.00%], sign-test p=9.999e-05)
- `r4_outer_loop` vs `r3_rank_grpo`: +3.33% (95% CI [+1.33%, +5.33%], sign-test p=0.001953)
- `r4_outer_loop` vs `r0_vanilla_grpo`: +9.67% (95% CI [+5.67%, +13.67%], sign-test p=9.999e-05)
- `r4_outer_loop` vs `a2_s1_v2_lite`: +4.67% (95% CI [+1.67%, +7.67%], sign-test p=0.0048)


# Phase 3 Agentic RL & Outer Loop Summary

## val

| Arm | Verified Success | Mean Quality | Avg Tool Calls | Unique SKUs | Format Valid | Post Violations |
|---|---:|---:|---:|---:|---:|---:|
| a2_s1_v2_lite | 81.50% | 0.3775 | 2.51 | 640 | 100.00% | 0.00% |
| r0_vanilla_grpo | 90.60% | 0.3935 | 3.00 | 772 | 100.00% | 0.00% |
| r1_gigpo_passive | 87.50% | 0.3844 | 2.42 | 756 | 100.00% | 0.00% |
| r2_gigpo_branch | 87.60% | 0.3843 | 2.42 | 756 | 100.00% | 0.00% |
| r2_cont90 | 87.70% | 0.3835 | 2.39 | 741 | 100.00% | 0.00% |
| r3_rank_grpo | 87.50% | 0.3849 | 2.43 | 757 | 100.00% | 0.00% |
| r4_outer_loop | 87.70% | 0.3849 | 2.43 | 759 | 100.00% | 0.00% |
| c30 | 87.60% | 0.3853 | 2.47 | 753 | 99.98% | 0.00% |

- `r0_vanilla_grpo` vs `a2_s1_v2_lite`: +9.10% (95% CI [+6.40%, +12.00%], sign-test p=9.999e-05, clusters=66)
- `r1_gigpo_passive` vs `r0_vanilla_grpo`: -3.10% (95% CI [-4.80%, -1.50%], sign-test p=0.0005, clusters=23)
- `r2_gigpo_branch` vs `r0_vanilla_grpo`: -3.00% (95% CI [-4.80%, -1.30%], sign-test p=0.0007999, clusters=24)
- `r2_gigpo_branch` vs `r1_gigpo_passive`: +0.10% (95% CI [+0.00%, +0.30%], sign-test p=1, clusters=1)
- `r2_gigpo_branch` vs `a2_s1_v2_lite`: +6.10% (95% CI [+3.60%, +8.70%], sign-test p=9.999e-05, clusters=57)
- `r3_rank_grpo` vs `r2_gigpo_branch`: -0.10% (95% CI [-0.60%, +0.30%], sign-test p=1, clusters=2)
- `r2_cont90` vs `r2_gigpo_branch`: +0.10% (95% CI [-0.30%, +0.60%], sign-test p=1, clusters=2)
- `r4_outer_loop` vs `r2_cont90`: +0.00% (95% CI [-0.80%, +0.70%], sign-test p=1, clusters=5)
- `r4_outer_loop` vs `r2_gigpo_branch`: +0.10% (95% CI [-0.50%, +0.70%], sign-test p=1, clusters=3)
- `r4_outer_loop` vs `r3_rank_grpo`: +0.20% (95% CI [+0.00%, +0.50%], sign-test p=0.5, clusters=2)
- `r4_outer_loop` vs `r0_vanilla_grpo`: -2.90% (95% CI [-4.50%, -1.40%], sign-test p=0.0002, clusters=22)
- `r4_outer_loop` vs `a2_s1_v2_lite`: +6.20% (95% CI [+3.70%, +8.80%], sign-test p=9.999e-05, clusters=57)

## test

| Arm | Verified Success | Mean Quality | Avg Tool Calls | Unique SKUs | Format Valid | Post Violations |
|---|---:|---:|---:|---:|---:|---:|
| a2_s1_v2_lite | 82.60% | 0.3744 | 2.49 | 618 | 100.00% | 0.00% |
| r0_vanilla_grpo | 92.80% | 0.3856 | 2.92 | 759 | 100.00% | 0.00% |
| r1_gigpo_passive | 90.10% | 0.3801 | 2.39 | 746 | 100.00% | 0.00% |
| r2_gigpo_branch | 90.40% | 0.3799 | 2.38 | 747 | 100.00% | 0.00% |
| r2_cont90 | 90.70% | 0.3781 | 2.35 | 735 | 100.00% | 0.00% |
| r3_rank_grpo | 90.50% | 0.3800 | 2.38 | 749 | 100.00% | 0.00% |
| r4_outer_loop | 90.30% | 0.3795 | 2.40 | 756 | 100.00% | 0.00% |

- `r0_vanilla_grpo` vs `a2_s1_v2_lite`: +10.20% (95% CI [+7.50%, +13.00%], sign-test p=9.999e-05, clusters=71)
- `r1_gigpo_passive` vs `r0_vanilla_grpo`: -2.70% (95% CI [-4.30%, -1.20%], sign-test p=0.0007999, clusters=24)
- `r2_gigpo_branch` vs `r0_vanilla_grpo`: -2.40% (95% CI [-3.90%, -1.00%], sign-test p=0.0022, clusters=22)
- `r2_gigpo_branch` vs `r1_gigpo_passive`: +0.30% (95% CI [+0.00%, +0.80%], sign-test p=0.5, clusters=2)
- `r2_gigpo_branch` vs `a2_s1_v2_lite`: +7.80% (95% CI [+5.20%, +10.50%], sign-test p=9.999e-05, clusters=59)
- `r3_rank_grpo` vs `r2_gigpo_branch`: +0.10% (95% CI [+0.00%, +0.30%], sign-test p=1, clusters=1)
- `r2_cont90` vs `r2_gigpo_branch`: +0.30% (95% CI [-0.50%, +1.20%], sign-test p=0.625, clusters=5)
- `r4_outer_loop` vs `r2_cont90`: -0.40% (95% CI [-1.30%, +0.40%], sign-test p=0.5156, clusters=8)
- `r4_outer_loop` vs `r2_gigpo_branch`: -0.10% (95% CI [-0.50%, +0.20%], sign-test p=1, clusters=3)
- `r4_outer_loop` vs `r3_rank_grpo`: -0.20% (95% CI [-0.50%, +0.00%], sign-test p=0.5, clusters=2)
- `r4_outer_loop` vs `r0_vanilla_grpo`: -2.50% (95% CI [-4.00%, -1.20%], sign-test p=0.0009999, clusters=22)
- `r4_outer_loop` vs `a2_s1_v2_lite`: +7.70% (95% CI [+5.10%, +10.40%], sign-test p=9.999e-05, clusters=58)

## test_hard

| Arm | Verified Success | Mean Quality | Avg Tool Calls | Unique SKUs | Format Valid | Post Violations |
|---|---:|---:|---:|---:|---:|---:|
| a2_s1_v2_lite | 43.00% | 0.1823 | 3.68 | 219 | 99.96% | 0.00% |
| r0_vanilla_grpo | 50.67% | 0.2803 | 4.37 | 415 | 100.00% | 0.00% |
| r1_gigpo_passive | 47.67% | 0.2819 | 4.03 | 426 | 100.00% | 0.00% |
| r2_gigpo_branch | 55.67% | 0.2793 | 3.94 | 413 | 100.00% | 0.00% |
| r2_cont90 | 59.33% | 0.2746 | 3.60 | 393 | 100.00% | 0.00% |
| r3_rank_grpo | 58.00% | 0.2922 | 3.97 | 397 | 99.96% | 0.00% |
| r4_outer_loop | 64.33% | 0.2874 | 4.10 | 411 | 100.00% | 0.00% |

- `r0_vanilla_grpo` vs `a2_s1_v2_lite`: +7.67% (95% CI [+0.33%, +15.00%], sign-test p=0.05509, clusters=131)
- `r1_gigpo_passive` vs `r0_vanilla_grpo`: -3.00% (95% CI [-8.33%, +2.00%], sign-test p=0.3123, clusters=63)
- `r2_gigpo_branch` vs `r0_vanilla_grpo`: +5.00% (95% CI [-1.00%, +11.00%], sign-test p=0.1275, clusters=83)
- `r2_gigpo_branch` vs `r1_gigpo_passive`: +8.00% (95% CI [+4.33%, +11.67%], sign-test p=9.999e-05, clusters=34)
- `r2_gigpo_branch` vs `a2_s1_v2_lite`: +12.67% (95% CI [+6.33%, +18.67%], sign-test p=0.0002, clusters=96)
- `r3_rank_grpo` vs `r2_gigpo_branch`: +2.33% (95% CI [-1.00%, +5.67%], sign-test p=0.2479, clusters=27)
- `r2_cont90` vs `r2_gigpo_branch`: +3.67% (95% CI [-0.33%, +7.67%], sign-test p=0.09649, clusters=37)
- `r4_outer_loop` vs `r2_cont90`: +5.00% (95% CI [+0.00%, +10.00%], sign-test p=0.06269, clusters=57)
- `r4_outer_loop` vs `r2_gigpo_branch`: +8.67% (95% CI [+4.67%, +12.67%], sign-test p=0.0003, clusters=38)
- `r4_outer_loop` vs `r3_rank_grpo`: +6.33% (95% CI [+2.33%, +10.33%], sign-test p=0.0041, clusters=39)
- `r4_outer_loop` vs `r0_vanilla_grpo`: +13.67% (95% CI [+8.00%, +19.33%], sign-test p=9.999e-05, clusters=77)
- `r4_outer_loop` vs `a2_s1_v2_lite`: +21.33% (95% CI [+14.33%, +28.00%], sign-test p=9.999e-05, clusters=124)


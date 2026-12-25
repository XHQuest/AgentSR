# Phase 4 System Ablation Summary (Single-Seed Paired Cluster Tests)

- `A0_full_system` maps to `r4_outer_loop`; `A4_no_outer_loop_rl` maps to `r2_gigpo_branch`.

## val

| Ablation Arm | Verified Success | Mean Quality | Avg Tool Calls | Cost / Success | Unique SKUs | Post Violations |
|---|---:|---:|---:|---:|---:|---:|
| A0_full_system | 87.70% | 0.3849 | 2.43 | 0.1960 | 759 | 0.00% |
| A1_single_agent_rl | 81.50% | 0.3775 | 3.48 | 0.2710 | 639 | 0.00% |
| A2_multi_agent_sft | 81.50% | 0.3775 | 2.51 | 0.2148 | 640 | 0.00% |
| A3_no_process_sensor_rl | 84.90% | 0.3730 | 2.34 | 0.1945 | 708 | 0.00% |
| A4_no_outer_loop_rl | 87.60% | 0.3843 | 2.42 | 0.1964 | 756 | 0.00% |
| A4b_no_outer_loop_90step | 87.70% | 0.3835 | 2.39 | 0.1943 | 741 | 0.00% |
| S2_single_agent_sft | 81.30% | 0.3772 | 3.47 | 0.2713 | 638 | 0.00% |

- `A0_full_system` vs `A1_single_agent_rl`: +6.20% (95% CI [+3.70%, +8.80%], sign-test p=9.999e-05, clusters=57)
- `A0_full_system` vs `A2_multi_agent_sft`: +6.20% (95% CI [+3.70%, +8.80%], sign-test p=9.999e-05, clusters=57)
- `A0_full_system` vs `A3_no_process_sensor_rl`: +2.80% (95% CI [+0.90%, +4.80%], sign-test p=0.007899, clusters=39)
- `A0_full_system` vs `A4_no_outer_loop_rl`: +0.10% (95% CI [-0.50%, +0.70%], sign-test p=1, clusters=3)
- `A0_full_system` vs `A4b_no_outer_loop_90step`: +0.00% (95% CI [-0.80%, +0.70%], sign-test p=1, clusters=5)
- `A4_no_outer_loop_rl` vs `A1_single_agent_rl`: +6.10% (95% CI [+3.60%, +8.70%], sign-test p=9.999e-05, clusters=57)
- `A4_no_outer_loop_rl` vs `A3_no_process_sensor_rl`: +2.70% (95% CI [+0.70%, +4.70%], sign-test p=0.008599, clusters=39)
- `A4_no_outer_loop_rl` vs `A2_multi_agent_sft`: +6.10% (95% CI [+3.60%, +8.70%], sign-test p=9.999e-05, clusters=57)
- `A1_single_agent_rl` vs `S2_single_agent_sft`: +0.20% (95% CI [+0.00%, +0.60%], sign-test p=1, clusters=1)
- `A2_multi_agent_sft` vs `S2_single_agent_sft`: +0.20% (95% CI [+0.00%, +0.60%], sign-test p=1, clusters=1)

## test

| Ablation Arm | Verified Success | Mean Quality | Avg Tool Calls | Cost / Success | Unique SKUs | Post Violations |
|---|---:|---:|---:|---:|---:|---:|
| A0_full_system | 90.30% | 0.3795 | 2.40 | 0.1881 | 756 | 0.00% |
| A1_single_agent_rl | 82.40% | 0.3739 | 3.44 | 0.2652 | 616 | 0.00% |
| A2_multi_agent_sft | 82.60% | 0.3744 | 2.49 | 0.2100 | 618 | 0.00% |
| A3_no_process_sensor_rl | 85.60% | 0.3715 | 2.33 | 0.1923 | 675 | 0.00% |
| A4_no_outer_loop_rl | 90.40% | 0.3799 | 2.38 | 0.1871 | 747 | 0.00% |
| A4b_no_outer_loop_90step | 90.70% | 0.3781 | 2.35 | 0.1854 | 735 | 0.00% |
| S2_single_agent_sft | 82.40% | 0.3739 | 3.44 | 0.2651 | 616 | 0.00% |

- `A0_full_system` vs `A1_single_agent_rl`: +7.90% (95% CI [+5.30%, +10.60%], sign-test p=9.999e-05, clusters=59)
- `A0_full_system` vs `A2_multi_agent_sft`: +7.70% (95% CI [+5.10%, +10.40%], sign-test p=9.999e-05, clusters=58)
- `A0_full_system` vs `A3_no_process_sensor_rl`: +4.70% (95% CI [+2.60%, +7.00%], sign-test p=9.999e-05, clusters=44)
- `A0_full_system` vs `A4_no_outer_loop_rl`: -0.10% (95% CI [-0.50%, +0.20%], sign-test p=1, clusters=3)
- `A0_full_system` vs `A4b_no_outer_loop_90step`: -0.40% (95% CI [-1.30%, +0.40%], sign-test p=0.5156, clusters=8)
- `A4_no_outer_loop_rl` vs `A1_single_agent_rl`: +8.00% (95% CI [+5.40%, +10.70%], sign-test p=9.999e-05, clusters=60)
- `A4_no_outer_loop_rl` vs `A3_no_process_sensor_rl`: +4.80% (95% CI [+2.70%, +7.10%], sign-test p=9.999e-05, clusters=45)
- `A4_no_outer_loop_rl` vs `A2_multi_agent_sft`: +7.80% (95% CI [+5.20%, +10.50%], sign-test p=9.999e-05, clusters=59)
- `A1_single_agent_rl` vs `S2_single_agent_sft`: +0.00% (95% CI [+0.00%, +0.00%], sign-test p=1, clusters=0)
- `A2_multi_agent_sft` vs `S2_single_agent_sft`: +0.20% (95% CI [+0.00%, +0.60%], sign-test p=1, clusters=1)

## test_hard

| Ablation Arm | Verified Success | Mean Quality | Avg Tool Calls | Cost / Success | Unique SKUs | Post Violations |
|---|---:|---:|---:|---:|---:|---:|
| A0_full_system | 64.33% | 0.2874 | 4.10 | 0.4456 | 411 | 0.00% |
| A1_single_agent_rl | 50.33% | 0.1804 | 4.26 | 0.5282 | 222 | 0.00% |
| A2_multi_agent_sft | 43.00% | 0.1823 | 3.68 | 0.5795 | 219 | 0.00% |
| A3_no_process_sensor_rl | 55.00% | 0.1984 | 3.35 | 0.4189 | 236 | 0.00% |
| A4_no_outer_loop_rl | 55.67% | 0.2793 | 3.94 | 0.4941 | 413 | 0.00% |
| A4b_no_outer_loop_90step | 59.33% | 0.2746 | 3.60 | 0.4264 | 393 | 0.00% |
| S2_single_agent_sft | 50.33% | 0.1804 | 4.27 | 0.5289 | 222 | 0.00% |

- `A0_full_system` vs `A1_single_agent_rl`: +14.00% (95% CI [+7.33%, +21.00%], sign-test p=0.0002, clusters=114)
- `A0_full_system` vs `A2_multi_agent_sft`: +21.33% (95% CI [+14.33%, +28.00%], sign-test p=9.999e-05, clusters=124)
- `A0_full_system` vs `A3_no_process_sensor_rl`: +9.33% (95% CI [+3.00%, +15.67%], sign-test p=0.007599, clusters=100)
- `A0_full_system` vs `A4_no_outer_loop_rl`: +8.67% (95% CI [+4.67%, +12.67%], sign-test p=0.0003, clusters=38)
- `A0_full_system` vs `A4b_no_outer_loop_90step`: +5.00% (95% CI [+0.00%, +10.00%], sign-test p=0.06269, clusters=57)
- `A4_no_outer_loop_rl` vs `A1_single_agent_rl`: +5.33% (95% CI [-1.00%, +11.67%], sign-test p=0.1352, clusters=98)
- `A4_no_outer_loop_rl` vs `A3_no_process_sensor_rl`: +0.67% (95% CI [-5.00%, +6.67%], sign-test p=0.9123, clusters=82)
- `A4_no_outer_loop_rl` vs `A2_multi_agent_sft`: +12.67% (95% CI [+6.33%, +18.67%], sign-test p=0.0002, clusters=96)
- `A1_single_agent_rl` vs `S2_single_agent_sft`: +0.00% (95% CI [+0.00%, +0.00%], sign-test p=1, clusters=0)
- `A2_multi_agent_sft` vs `S2_single_agent_sft`: -7.33% (95% CI [-10.33%, -4.33%], sign-test p=9.999e-05, clusters=22)


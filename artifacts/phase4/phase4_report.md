# Phase 4 System Ablation Summary (Single-Seed Paired Cluster Tests)

- `A0_full_system` maps to `r2_gigpo_branch`; `A4_no_outer_loop_rl` maps to `r2_gigpo_branch`.

## val

| Ablation Arm | Verified Success | Mean Quality | Avg Tool Calls | Cost / Success | Unique SKUs | Post Violations |
|---|---:|---:|---:|---:|---:|---:|
| A0_full_system | 81.50% | 0.3776 | 2.36 | 0.2034 | 640 | 0.00% |
| A1_single_agent_rl | 81.50% | 0.3775 | 3.48 | 0.2709 | 639 | 0.00% |
| A2_multi_agent_sft | 81.50% | 0.3775 | 2.51 | 0.2147 | 640 | 0.00% |
| A3_no_process_sensor_rl | 81.50% | 0.3775 | 2.42 | 0.2076 | 639 | 0.00% |
| A4_no_outer_loop_rl | 81.50% | 0.3776 | 2.36 | 0.2034 | 640 | 0.00% |
| S2_single_agent_sft | 81.30% | 0.3772 | 3.47 | 0.2712 | 638 | 0.00% |

- `A0_full_system` vs `A1_single_agent_rl`: +0.00% (95% CI [+0.00%, +0.00%], sign-test p=1)
- `A0_full_system` vs `A2_multi_agent_sft`: +0.00% (95% CI [+0.00%, +0.00%], sign-test p=1)
- `A0_full_system` vs `A3_no_process_sensor_rl`: +0.00% (95% CI [+0.00%, +0.00%], sign-test p=1)
- `A0_full_system` vs `A4_no_outer_loop_rl`: +0.00% (95% CI [+0.00%, +0.00%], sign-test p=1)
- `A4_no_outer_loop_rl` vs `A1_single_agent_rl`: +0.00% (95% CI [+0.00%, +0.00%], sign-test p=1)
- `A4_no_outer_loop_rl` vs `A3_no_process_sensor_rl`: +0.00% (95% CI [+0.00%, +0.00%], sign-test p=1)
- `A4_no_outer_loop_rl` vs `A2_multi_agent_sft`: +0.00% (95% CI [+0.00%, +0.00%], sign-test p=1)
- `A1_single_agent_rl` vs `S2_single_agent_sft`: +0.20% (95% CI [+0.00%, +0.60%], sign-test p=1)
- `A2_multi_agent_sft` vs `S2_single_agent_sft`: +0.20% (95% CI [+0.00%, +0.60%], sign-test p=1)

## test

| Ablation Arm | Verified Success | Mean Quality | Avg Tool Calls | Cost / Success | Unique SKUs | Post Violations |
|---|---:|---:|---:|---:|---:|---:|
| A0_full_system | 82.60% | 0.3744 | 2.33 | 0.1984 | 618 | 0.00% |
| A1_single_agent_rl | 82.40% | 0.3739 | 3.44 | 0.2651 | 615 | 0.00% |
| A2_multi_agent_sft | 82.60% | 0.3744 | 2.49 | 0.2098 | 618 | 0.00% |
| A3_no_process_sensor_rl | 82.60% | 0.3744 | 2.38 | 0.2019 | 618 | 0.00% |
| A4_no_outer_loop_rl | 82.60% | 0.3744 | 2.33 | 0.1984 | 618 | 0.00% |
| S2_single_agent_sft | 82.40% | 0.3739 | 3.44 | 0.2652 | 616 | 0.00% |

- `A0_full_system` vs `A1_single_agent_rl`: +0.20% (95% CI [+0.00%, +0.60%], sign-test p=1)
- `A0_full_system` vs `A2_multi_agent_sft`: +0.00% (95% CI [+0.00%, +0.00%], sign-test p=1)
- `A0_full_system` vs `A3_no_process_sensor_rl`: +0.00% (95% CI [+0.00%, +0.00%], sign-test p=1)
- `A0_full_system` vs `A4_no_outer_loop_rl`: +0.00% (95% CI [+0.00%, +0.00%], sign-test p=1)
- `A4_no_outer_loop_rl` vs `A1_single_agent_rl`: +0.20% (95% CI [+0.00%, +0.60%], sign-test p=1)
- `A4_no_outer_loop_rl` vs `A3_no_process_sensor_rl`: +0.00% (95% CI [+0.00%, +0.00%], sign-test p=1)
- `A4_no_outer_loop_rl` vs `A2_multi_agent_sft`: +0.00% (95% CI [+0.00%, +0.00%], sign-test p=1)
- `A1_single_agent_rl` vs `S2_single_agent_sft`: +0.00% (95% CI [+0.00%, +0.00%], sign-test p=1)
- `A2_multi_agent_sft` vs `S2_single_agent_sft`: +0.20% (95% CI [+0.00%, +0.60%], sign-test p=1)

## test_hard

| Ablation Arm | Verified Success | Mean Quality | Avg Tool Calls | Cost / Success | Unique SKUs | Post Violations |
|---|---:|---:|---:|---:|---:|---:|
| A0_full_system | 37.00% | 0.1829 | 3.48 | 0.6392 | 219 | 0.00% |
| A1_single_agent_rl | 28.33% | 0.1804 | 4.27 | 0.9378 | 222 | 0.00% |
| A2_multi_agent_sft | 44.33% | 0.1823 | 3.69 | 0.5631 | 219 | 0.00% |
| A3_no_process_sensor_rl | 41.33% | 0.1879 | 3.58 | 0.5884 | 216 | 0.00% |
| A4_no_outer_loop_rl | 37.00% | 0.1829 | 3.48 | 0.6392 | 219 | 0.00% |
| S2_single_agent_sft | 50.33% | 0.1804 | 4.27 | 0.5289 | 222 | 0.00% |

- `A0_full_system` vs `A1_single_agent_rl`: +8.67% (95% CI [+5.33%, +12.00%], sign-test p=9.999e-05)
- `A0_full_system` vs `A2_multi_agent_sft`: -7.33% (95% CI [-10.67%, -4.33%], sign-test p=0.0003)
- `A0_full_system` vs `A3_no_process_sensor_rl`: -4.33% (95% CI [-7.00%, -2.00%], sign-test p=0.0009766)
- `A0_full_system` vs `A4_no_outer_loop_rl`: +0.00% (95% CI [+0.00%, +0.00%], sign-test p=1)
- `A4_no_outer_loop_rl` vs `A1_single_agent_rl`: +8.67% (95% CI [+5.33%, +12.00%], sign-test p=9.999e-05)
- `A4_no_outer_loop_rl` vs `A3_no_process_sensor_rl`: -4.33% (95% CI [-7.00%, -2.00%], sign-test p=0.0009766)
- `A4_no_outer_loop_rl` vs `A2_multi_agent_sft`: -7.33% (95% CI [-10.67%, -4.33%], sign-test p=0.0003)
- `A1_single_agent_rl` vs `S2_single_agent_sft`: -22.00% (95% CI [-26.67%, -17.33%], sign-test p=9.999e-05)
- `A2_multi_agent_sft` vs `S2_single_agent_sft`: -6.00% (95% CI [-9.00%, -3.33%], sign-test p=9.999e-05)


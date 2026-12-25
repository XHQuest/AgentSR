# AgentSR

> 面向复杂购物意图的成本感知多智能体强化学习搜推系统  
> 项目目录：`search_agent_rl`

<p align="center">
  <img src="assets/framework_overview.jpg" alt="AgentSR Multi-Agent & Deterministic Harness Architecture" width="100%"/>
</p>

## 1. 项目定位与核心问题

AgentSR 是一个面向复杂购物意图的搜推研究/工程骨架，目标是在统一环境、统一数据契约与可复现评测下，研究多智能体协作、成本感知路径路由与强化学习优化。它不是在线推荐系统成品，也不以未经验证的指标宣传为目标。

核心解决 3 个搜推问题：

1. **复杂购物意图建模与约束满足**：处理多约束、隐式偏好、澄清需求与证据不足场景，避免过早收敛或错误排序。
2. **成本感知的搜推决策**：在检索、排序、工具调用与多轮交互之间做质量—成本—时延权衡，避免对简单请求不必要地触发高成本路径。
3. **多智能体长程信用分配与可复现训练**：在共享 Backbone 下稳定训练多角色策略，控制 token 级梯度、回放与奖励，并通过 CI 门禁保证实验可复现。

## 2. 架构简述

### 2.1 四路径架构

四路径共享 `Schemas`、`ShoppingEnv`、传感器与策略接口，不是四套独立系统。

| 路径 | 职责 | 说明 |
|---|---|---|
| **Fast** | 低延迟、低预算请求处理 | 使用轻量策略/缓存/BM25S 等快速路径；由 Planner 根据预算与不确定性决定是否升级。 |
| **Slow** | 复杂意图的多轮协作处理 | 触发澄清、检索、约束校验与排序验证；成本更高，受预算状态约束。 |
| **Nearline** | 异步数据与索引更新 | 承担数据清洗、索引/特征更新、回放数据准备等准实时工作，不阻塞在线决策。 |
| **Offline** | 离线训练、评估与任务生成 | 运行 L1-L5 任务生成、RL/回放训练、评测与 CI 门禁。 |

### 2.2 最小 3-Agent 共享 Backbone 设计

最小实现采用 3 个 Agent 角色，共享统一 Backbone，各角色使用轻量 adapter/head 与独立动作空间：

| Agent | 主要职责 |
|---|---|
| **Planner** | 意图分解、澄清决策、Fast/Slow 路由、预算管理与终止判断。 |
| **Retriever** | 查询改写、BM25S/工具检索、证据收集与检索成本记录。 |
| **Ranker** | 约束满足检查、候选排序/重排、最终响应与解释生成。 |

共享 Backbone 接收会话、查询、商品/证据与预算状态，输出共享表示与 token 级隐藏状态。训练与执行时结合：

- `Harness Sensors` 记录动作、工具调用、延迟/成本与轨迹；
- `RLVR Reward` 提供可验证/规则化奖励；
- `Retrieved-Token Mask` 控制检索上下文 token 的损失与梯度；
- `Double Replay` 与 `Anchor Branch Replay` 稳定回放与分支训练；
- `Rank-GRPO Math` 承载排序场景的组相对优化数学实现。

成本感知通过将剩余预算、调用成本与终止动作纳入状态和奖励实现；具体权重由实验配置决定，不在 README 中预置数字。3-Agent 是最小可运行集合，不限制后续扩展角色。

## 3. Phase 0 与路线图

### 3.1 Phase 0 已完成模块（Mac 纯 CPU）

以下模块已纳入 Phase 0 范围，并以 Mac 纯 CPU 可运行/可测试为目标完成：

| 模块 | 作用 |
|---|---|
| `Schemas` | 数据结构、接口契约与轨迹/动作/奖励字段定义。 |
| `BM25S` | 轻量检索基线。 |
| `OR-Tools` | 约束满足与组合优化组件。 |
| `ShoppingEnv` | 购物意图交互环境。 |
| `Harness Sensors` | 采集环境、工具、成本、延迟与轨迹传感器信号。 |
| `Double Replay` | 双回放缓冲与采样机制。 |
| `Inner Loop` | 单回合/多轮内环执行与训练循环。 |
| `RLVR Reward` | 可验证/规则化奖励封装。 |
| `Retrieved-Token Mask` | 检索 token 的损失/梯度屏蔽。 |
| `Anchor Branch Replay` | 锚点分支回放。 |
| `Rank-GRPO Math` | 排序场景 GRPO 数学与损失实现。 |
| `Data Cleaners` | 数据清洗与规范化。 |
| `L1-L5 Task Generator` | 五级任务生成器。 |
| `Metrics & CI Gates` | 指标采集与 CI 门禁。 |

Phase 0 仅声明模块可运行与可测试，不声明模型效果或线上收益。

### 3.2 Phase 1-5 路线图（GPU 阶段）

| 阶段 | 目标 | 验收重点 |
|---|---|---|
| **Phase 1** | 多路向量索引与传统强基线：`Qwen3-Emb-0.6B/FAISS` + `RecBole` (ItemCF/LightGCN/SASRec) + `LightGBM` / `Qwen3-Reranker-0.6B`。 | Track A/B/C 传统基线报表与索引快照哈希。 |
| **Phase 2** | SFT Cold-Start：`Qwen3-4B-Instruct` LoRA（3-Agent 共享底座 + Single-Agent 对照）。 | 工具格式合法率 ≥ 96%，同时产出 `A2 (SFT Only)` 对照。 |
| **Phase 3** | 分层 Agentic RL：`Vanilla GRPO` → `GiGPO + Anchor Branch Replay` → `Rank-GRPO` → Outer Loop 混合回放飞轮。 | Anchor Coverage、梯度方差、NDCG@10 与 CI 门禁全通过。 |
| **Phase 4** | 精控消融与稳定性验证：`A1 Single-Agent`、`A3 无过程 Sensor`、主线多种子 + 1,000 次配对 Bootstrap 95% CI。 | 5 行系统消融与 6 组算法专项对比统计显著。 |
| **Phase 5** | 工业低延迟落地：`Learned Cost-Aware Router` + Fast-Slow 蒸馏 + vLLM 五维 P99 并发压测。 | Fast/Slow/首屏 P99 压测报表与 Quality-Cost Pareto 前沿。 |

Phase 1-5 为计划路线，非既成事实。

## 4. 本地快速运行与 pytest 验收

以下命令假定 Python 虚拟环境已创建在 `search_agent_rl/.venv`，且 `build_phase0_demo_data.py` 位于 `scripts/`；如实际路径不同，请替换脚本路径。

在项目目录内运行：

```bash
cd search_agent_rl
.venv/bin/python scripts/build_phase0_demo_data.py
.venv/bin/pytest -q
```

从仓库根目录运行：

```bash
search_agent_rl/.venv/bin/python search_agent_rl/scripts/build_phase0_demo_data.py
search_agent_rl/.venv/bin/pytest -q search_agent_rl
```

验收标准：`build_phase0_demo_data.py` 退出码为 0，`pytest` 退出码为 0。具体用例数量与运行输出以本地实际结果为准，不得手填或伪造。

## 5. 指标与声明（重要）

- **禁止在实验完成前虚构指标数字。** 在数据版本、配置、随机种子、硬件环境与评测命令固定并可复现之前，不得在 README、PR、issue、汇报、代码注释或配置中虚构、占位或推断任何指标数字。
- 本 README 不包含任何未经实验验证的性能数字；Phase 0 只声明模块可运行/可测试，不声明召回、排序、转化、延迟、成本或收益提升。
- 后续任何指标必须来自可复现实验，并附评测命令、数据版本、配置、随机种子、运行环境与原始日志/报告；否则不得写入文档。
- 未完成实验统一标注为 `TBD` 或“待测”，且不得附带推测数字。

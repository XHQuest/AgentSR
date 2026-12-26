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

## 3. Multi-Agent Tool Calling 与权限隔离

系统采用 **Hub-and-Spoke** 控制流，将 12 个 Tool 按 **3 + 5 + 4** 绑定给三个 Agent 角色，实现规划调度、多路召回与凑单核验的权限隔离。

| 所属角色 | Tool 名称 | 核心功能 | 调用场景 |
| :--- | :--- | :--- | :--- |
| **Planner**<br>*(内部控制流，不扣 Tool Quota)* | `delegate` | 将下一步执行权派发给 Retriever 或 Verifier | 开局无候选需检索补货，或候选备齐需凑单核验时 |
| **Planner** | `clarify` | 向用户发起追问并挂起当前 Session | 缺少预算等关键约束，或用户需求存在冲突时 |
| **Planner** | `stop` | 提交最终商品 Slate，或在确认全局无解时安全拒答（Abstain） | 组合通过合规校验后正式交付，或全库排查仍无可行解时 |
| **Retriever**<br>*(找货 Tool，结束自动回交 Planner)* | `lexical_search` | 基于 BM25S 倒排索引的 Keyword 稀疏检索 | 用户给出明确品名、型号或规格词时的首轮快速召回 |
| **Retriever** | `dense_search` | 基于 Qwen3-Embedding + FAISS 的 Dense Retrieval（含 LRU Cache） | 用户使用口语化、场景化或同义表达，Keyword 难以命中时 |
| **Retriever** | `cf_recall` | 基于用户历史购买序列的 Item-CF 协同过滤召回 | 结合老用户历史购买偏好，补充关联搭配商品时 |
| **Retriever** | `filter_catalog` | 按类目、最高价二分查找与属性硬过滤，并保底召回该类最低价合规 SKU | 定向补齐缺失类目，或已召回商品偏贵需捞取底价 Witness SKU 核实可行性时 |
| **Retriever** | `get_items` | 按指定 SKU ID 直查 Catalog 详情 | 需精确核验特定 SKU 的价格、库存与真实属性时 |
| **Verifier**<br>*(选货与凑单，结束自动回交 Planner)* | `score_candidates` | 调用 Cross-Encoder Reranker 对指定候选 SKU 做细粒度相关性打分 | 同类存在多款合规商品，需按用户软偏好择优时 |
| **Verifier** | `rank_candidates` | 传入高偏好候选 Shortlist 排序，并优先在该范围内尝试凑单 | 缩小候选池范围、优先围绕心仪 SKU 组合求解时 |
| **Verifier** | `solve_bundle` | 调用 OR-Tools CP-SAT 0-1 整数规划精确求解商品组合 | 综合必买类目、同款 Variant 互斥、Coupon 满减与总预算算账凑单时 |
| **Verifier** | `verify_slate` | 调用 Deterministic Harness 对候选 Slate 执行 8 项事后合规审计 | 提交最终方案前的必经校验环节 |

## 4. Deterministic Harness

系统在每一步 Tool Calling 前后嵌入纯代码 **Deterministic Harness**，通过 Action 事前拦截与 Slate 事后审计实现硬约束零违规。

| 校验阶段 | 检查项 | 作用说明 |
| :--- | :--- | :--- |
| **Action 事前拦截**<br>*(Tool 执行前)* | 防约束篡改 | 防止执行过程中放宽或篡改用户的初始硬约束条件 |
| **Action 事前拦截** | Schema 与格式校验 | 拦截未注册 Tool、多余未知参数、类型不匹配及空 Query |
| **Action 事前拦截** | Role 权限隔离 | 校验当前 Agent Role 是否具备该 Tool 的调用权限，防止越权操作 |
| **Action 事前拦截** | Runtime Quota 限制 | 限制单次任务的最大 Tool 调用次数、Token 消耗与 Latency 上限 |
| **Action 事前拦截** | 防参数 Hallucination | 拦截未在当前 Session 中真实召回的虚构 SKU 编号 |
| **Slate 事后审计**<br>*(组合核验与交付前)* | Slate 件数核验 | 核验组合商品总件数是否与目标购买件数一致 |
| **Slate 事后审计** | 必选类目覆盖 | 核验所有必买类目是否均已覆盖，并定位具体缺失类目 |
| **Slate 事后审计** | 购物金额预算校验 | 计算抵扣 Coupon 后的实际应付总额是否超过用户的预算上限 |
| **Slate 事后审计** | 单品属性合规校验 | 核验 SKU 在售状态，确保满足必选属性且未触碰排除属性 |
| **Slate 事后审计** | 防 SKU 与属性 Hallucination | 拦截虚构商品，并核对推荐描述中的属性声明与真实详情是否一致 |
| **Slate 事后审计** | 防重复 SKU 与同款 Variant | 拦截重复选购同一 SKU，或用同一父商品的不同颜色/规格 Variant 凑数 |
| **Slate 事后审计** | Catalog 快照版本校验 | 校验候选商品 Snapshot 版本与当前 Catalog 版本一致 |
| **Slate 事后审计** | Coupon 门槛核验 | 核算适用商品小计金额是否真正达到 Coupon 的满减门槛 |

- **结构化诊断与差额反馈**：Harness 不只是返回 `True` 或 `False`，而是直接反馈具体缺失类目与预算超支差额等结构化信号，引导下一步精准修正。
- **不采用 LLM-as-a-Judge**：在线校验采用纯确定性代码而非 LLM 充当裁判，避免裁判模型自身产生 Hallucination，同时消除额外的推理 Latency 与 Token 开销。

## 5. 快慢路由与回放策略

<p align="center">
  <img src="assets/routing_and_replay.jpg" alt="Cost-Aware Fast-Slow Routing and Double Replay" width="100%"/>
</p>

- **CostAwareRouter（零 LLM 预执行分流）**：在 `<0.3ms` 内基于语句复杂度、Coupon 约束复杂度、各类目全库底价与预算紧度、首轮 BM25 命中信号共 21 维特征，通过轻量 LightGBM 预测慢路径相对快路径的净收益 $\Delta U$。约 **75%** 的常规请求直接由零 LLM **结构化快路径（Fast Path）** 毫秒级完成求解与 Harness 校验；仅将约 **25%** 的高冲突难单路由至 **Multi-Agent 慢路径（Slow Path）** 做多轮子查询拆解与补召回。
- **Double Replay（双重轨迹回放）**：针对录制轨迹分别执行 **观测回放（`replay_observation`）** 与 **环境重执行（`replay_environment`）**——前者直接注入历史 Observation 校验状态机逻辑与 JSON 轨迹完整性，后者仅重放 Action 序列重新调用外部检索器、CP-SAT 求解器与商品库快照，通过双重一致性校验快速隔离状态机缺陷与外部环境漂移。

## 6. Online Streaming Runtime 与高可靠服务化

<p align="center">
  <img src="assets/online_serving_architecture.jpg" alt="AgentSR Online Streaming Runtime Architecture" width="100%"/>
</p>

面向高并发与多轮澄清场景，系统提供基于 **FastAPI + SSE + SQLite WAL + MCP 2.x** 的异步在线服务运行时，核心包含四个工程模块：

| 模块 | 核心机制 | 解决的工程问题 |
| :--- | :--- | :--- |
| **FastAPI + SSE 接入层** | 统一暴露流式会话、断点恢复、健康检查与 Trace 查询接口；在推送首帧前完成预抢锁校验，并启用 `X-Accel-Buffering: no` 禁用反向代理缓冲。 | 保证多阶段事件实时吐出，同时在 HTTP Header 发送前准确拦截并发冲突并返回标准 `404` / `409` 状态码。 |
| **OnlineRuntime 双阶段异步调度** | 通过 `asyncio.to_thread` 卸载 BM25、FAISS 与 CP-SAT 同步计算以防阻塞单线程 Event Loop；**Stage 1** 无锁快推 `preview` 首屏帧，**Stage 2** 仅对慢路径施加 `Semaphore(16)` 背压限流，并在每个 Step 边界检查客户端断连状态执行协作式取消；内置 `TraceRecorder` 持久化 JSONL Span。 | 消除高并发下慢路径对快路径首屏响应的排队挤占，并在前端中途断连时及时中止后续多轮推理，确保零后台协程泄漏。 |
| **SQLite Checkpointer (WAL)** | 开启 `WAL` 日志模式与 `busy_timeout`；当触发 `clarify` 缺预算追问时将完整 Session 状态挂起落盘，恢复时基于 `version` 字段执行单条 SQL 原子 Optimistic Locking，并支持凭 `Idempotency-Key` 原样回放历史 SSE 帧序列。 | 防止同一挂起会话被并发重复恢复导致状态覆盖，同时让客户端在弱网超时重试时零重复计算获取一致结果。 |
| **MCPToolGateway (MCP 2.x)** | 将全部购物与核验工具封装为标准 MCP 2.x Server/Client 协议调用；区分调用方参数错误（零重试，直接交还模型修正）与瞬时超时（有限重试），内置 `CLOSED / OPEN / HALF_OPEN` 三态 Circuit Breaker，熔断期间自动无缝降级至进程内本地 `ShoppingEnv` 执行。 | 避免对非法参数做无效网络重试，并在外部工具服务抖动或宕机时维持在线请求连续可用。 |

### 250k 商品库在线并发压测（Real TCP HTTP/SSE）

在 25 万真实商品规模下，基于真实 `uvicorn` TCP Socket 与 `httpx.AsyncClient.stream` 逐行解析 SSE 事件流（每档并发 `N = 10,000` 请求，三档合计 `30,000` 次流式请求，测试脚本见 `scripts/bench_online_async.py`）：

| 并发度 (`C`) | 吞吐量 (`QPS`) | 首屏 `preview` P50 | 首屏 `preview` P95 | 首屏 `preview` P99 | 终态 `final` P95 | 终态 `final` P99 | 错误率 | 协程泄漏数 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 61.73 | 6.87 ms | 15.51 ms | 29.06 ms | 31.55 ms | 45.49 ms | 0.00% | 0 |
| **8** | 81.70 | 44.15 ms | 79.80 ms | 98.31 ms | 173.75 ms | 282.32 ms | 0.00% | 0 |
| **32** | 64.88 | 192.61 ms | 320.51 ms | 621.94 ms | 963.09 ms | 1141.46 ms | 0.00% | 0 |

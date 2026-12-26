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

## 3. 结构化工具契约与角色权限矩阵（12 Tool Contracts）

所有工具参数契约统一注册于 `src/agent_sr/schemas/actions.py`（基于 Pydantic `ConfigDict(extra="forbid", strict=True, str_min_length=1)` 实施强类型校验），角色工具白名单硬绑定于 `src/agent_sr/harness/guides.py`。系统采用 **中心辐射式（Hub-and-Spoke）** 控制流：共 12 个工具按 **`3 + 5 + 4`** 严格隔离权限。

| 归属角色与调度特性 | 工具名称与核心签名 | 具体功能与底层实现 | 典型调用时机 | 配额与控制流规则 |
| :--- | :--- | :--- | :--- | :--- |
| **Planner 专属**<br>*(枚举 `"planner"`)*<br>内部控制流指令 | `delegate(role)` | 将下一步执行权限下派给 `"retrieval"` 或 `"ranking"` 子角色（禁止自我派发 `"planner"`）。 | 开局无候选或缺失必选类目时派给 `retrieval`；候选备齐需凑单或核验时派给 `ranking`。 | **不扣减**工具调用配额（`remaining_calls`）；切换 `active_role`。 |
| **Planner 专属**<br>*(枚举 `"planner"`)* | `clarify(question)` | 在关键约束缺失或条件冲突无法直接拍板时，向用户发起追问并将回合状态置为 `"clarify"` 挂起。 | 缺少预算上限或硬性偏好存在歧义，需等待用户补充信息后恢复执行。 | **不扣减**工具调用配额；触发会话挂起。 |
| **Planner 专属**<br>*(枚举 `"planner"`)* | `stop(local_ids, coupon_id, abstain)` | 终态拍板指令（含互斥校验锁）：要么提交最终合规商品组合，要么设 `abstain=True`（且禁止夹带商品/优惠券）安全拒答。 | ① `verify_slate` 核验 `valid=True` 后正式交付；② 多路扩召回后 `CP-SAT` 仍证明全局 `INFEASIBLE` 时安全拒答。 | **不扣减**工具调用配额；终止当前回合。 |
| **Retriever 专属**<br>*(枚举 `"retrieval"`)*<br>多路检索找货工具 | `lexical_search(query, top_k)` | 基于 `BM25S` 稀疏关键词倒排索引执行精确词面匹配检索，召回商品自动映射为会话短编号 `C01..` 写入 `candidate_pool`。 | 用户请求包含明确品名、型号、规格词时的首轮快速召回。 | **扣减 1 次**配额（`12ms`）；单步结束**自动切回 `planner`**。 |
| **Retriever 专属**<br>*(枚举 `"retrieval"`)* | `dense_search(query, top_k)` | 基于 `Qwen3-Embedding + FAISS` 执行稠密语义向量检索（内置 LRU 查询向量缓存）。 | 用户使用口语化描述、场景化或同义改写表达需求，纯关键词难以覆盖时补召回。 | **扣减 1 次**配额（`18ms`）；单步结束**自动切回 `planner`**。 |
| **Retriever 专属**<br>*(枚举 `"retrieval"`)* | `cf_recall(top_k)` | 基于用户历史购买序列（`user_history_summary`）的物品共现协同过滤与热度特征召回关联商品。 | 携带老用户历史交互记录、需贴合用户过往搭配习惯做个性化补充召回。 | **扣减 1 次**配额（`15ms`）；单步结束**自动切回 `planner`**。 |
| **Retriever 专属**<br>*(枚举 `"retrieval"`)* | `filter_catalog(category, max_price_cents, attributes, top_k)` | 基于按价格排序的索引执行类目过滤 + **最高价上限二分查找** + 属性硬过滤，并**自动保底塞入该类最便宜的 4 件合规见证商品**。 | ① 修复 `MISSING_CATEGORY` 定向补齐必买类目；② 已召回商品偏贵导致无解时，捞取底价合规品核实全局可行性。 | **扣减 1 次**配额（`4ms`）；单步结束**自动切回 `planner`**。 |
| **Retriever 专属**<br>*(枚举 `"retrieval"`)* | `get_items(sku_ids)` | 按精确 `sku_id` 主键列表直查商品库，提取完整属性与价格证据入池。 | 用户或上下文点名指定具体 SKU 编号，需精确核验其价格、库存与属性详情。 | **扣减 1 次**配额（`5ms`）；单步结束**自动切回 `planner`**。 |
| **Verifier / Ranker 专属**<br>*(枚举 `"ranking"`)*<br>选货、凑单与审计 | `score_candidates(local_ids)` | 调用 `Qwen3-Reranker-0.6B` 交叉注意力精排器对指定候选 `Cxx` 做深度语义打分，写入 `retrieval_scores`。 | 同一类目存在多款满足硬约束的竞品，需精细区分软偏好匹配度以供求解器择优。 | **扣减 1 次**配额（`25ms`）；单步结束**自动切回 `planner`**。 |
| **Verifier / Ranker 专属**<br>*(枚举 `"ranking"`)* | `rank_candidates(local_ids)` | 由模型传入心仪候选优先序短名单（写入位置衰减分），并优先在该短名单范围内试跑一次 `CP-SAT`（无解自动回退全候选池）。 | 缩小候选范围、优先围绕高偏好短名单尝试凑单。 | **扣减 1 次**配额（`8ms`）；单步结束**自动切回 `planner`**。 |
| **Verifier / Ranker 专属**<br>*(枚举 `"ranking"`)* | `solve_bundle(local_ids)` | 调用 **`OR-Tools CP-SAT` 0-1 整数规划求解器**，在满足件数、类目、变体互斥、满减门槛与预算上限下求字典序最优组合。 | 候选商品入池后的核心精确凑单环节，或出现超预算/件数不符违规时的重新求解。 | **扣减 1 次**配额（`20ms`）；单步结束**自动切回 `planner`**。 |
| **Verifier / Ranker 专属**<br>*(枚举 `"ranking"`)* | `verify_slate(local_ids, coupon_id, claimed_attributes)` | 调用 `DeterministicHarness.verify_slate` 执行 **8 项事后硬约束审计**，返回 `OK` 或附带精确差额的 `REPAIR` 诊断。 | 提交最终方案前的必经质检关卡；校验通过后交回 `Planner` 执行 `stop` 交付。 | **扣减 1 次**配额（`5ms`）；单步结束**自动切回 `planner`**。 |

---

## 4. 确定性护栏（Deterministic Harness）双重校验体系

确定性护栏核心实现在 `src/agent_sr/harness/sensors.py`（`DeterministicHarness`）。系统将护栏拆分为 **事前动作拦截（5 项）** 与 **事后组合审计（8 项）** 两道纯代码关卡，贯穿每一次 `ShoppingEnv.step()` 状态转移：

| 校验阶段 | 检查维度 | 异常诊断码（`Violation Code`） | 具体拦截规则与结构化反馈逻辑 |
| :--- | :--- | :--- | :--- |
| **事前动作拦截**<br>`validate_action`<br>*(工具执行前)* | **1. 防约束篡改** | `CONSTRAINT_TAMPERING` | 比对当前 `state.hard_constraints` 与回合初始冻结基线快照 `self.baseline`，并禁止工具参数夹带 `hard_constraints`。 |
| **事前动作拦截** | **2. 防格式与参数错误** | `INVALID_FORMAT` | 拦截未注册工具名、多余未定义字段（`extra="forbid"`）、类型不严格匹配（`strict=True`）、空字符串及 `Stop` 互斥冲突。 |
| **事前动作拦截** | **3. 检查角色工具权限** | `WRONG_ROLE` | 校验 `action.tool` 是否属于当前 `state.active_role` 的 `ROLE_TOOLS` 白名单（如拦截 `ranking` 越权调用 `stop`）。 |
| **事前动作拦截** | **4. 防超系统运行资源配额** | `BUDGET_EXHAUSTED` | 检查**系统执行资源预算**——剩余工具调用次数 `remaining_calls`、剩余 Token 配额 `remaining_tokens` 及超时红线 `deadline_ms`。 |
| **事前动作拦截** | **5. 防输入参数幻觉** | `HALLUCINATED_SKU` | 校验传入参数中的每个短编号 `local_ids` 是否真实存在于当前会话已召回的 `state.candidate_pool` 中（报错不扣工具配额，允许原地订正）。 |
| **事后组合审计**<br>`verify_slate`<br>*(组合核验与交卷时)* | **1. 检查商品总数量** | `WRONG_SIZE` | 校验提交的商品组合件数是否严格等于目标件数 `target_slate_size`（返回所需件数 `required`）。 |
| **事后组合审计** | **2. 检查必备类目覆盖** | `MISSING_CATEGORY` | 校验 `required_categories` 中的每个必买类目是否均已被覆盖（精确返回缺失的具体 `category` 名称）。 |
| **事后组合审计** | **3. 防超用户购物金额预算** | `OVER_BUDGET` | 计算扣除合法优惠券后的**实际应付总金额**是否超过用户钱包预算上限 `max_budget_cents`（精确返回超支金额 `excess_cents`）。 |
| **事后组合审计** | **4. 防单品属性不符** | `INELIGIBLE_ITEM` | 核验所选商品是否满足上架状态 `availability`、必选属性 `required_attributes` 且未触碰禁用属性 `excluded_attributes`。 |
| **事后组合审计** | **5. 防编造商品与虚构功能** | `HALLUCINATED_SKU` /<br>`UNSUPPORTED_CLAIM` | 既拦截未入池的虚构商品编号，也逐项核对模型宣称的商品属性 `claimed_attributes` 是否与商品真实字典证据完全一致。 |
| **事后组合审计** | **6. 防重复购买与同款变体凑数** | `DUPLICATE_SKU` /<br>`DUPLICATE_VARIANT` | 拦截重复提交同一 `sku_id`，同时通过父商品编号 `parent_asin` 拦截“买同一款商品的不同颜色/尺码变体凑件数”。 |
| **事后组合审计** | **7. 防快照与映射版本错乱** | `INVALID_EVIDENCE` | 校验候选商品的 `snapshot_version` 与环境 `catalog_version` 及 `sku_to_local_id` 双向映射的一致性，防止跨版本脏数据混入。 |
| **事后组合审计** | **8. 检查优惠券使用门槛** | `INVALID_COUPON` | 仅统计适用该券类目（`applies(item, coupon)`）的商品小计金额，未达 `min_spend_cents` 满减门槛或券 ID 不存在时严禁抵扣。 |

### 核心工程设计原则

1. **结构化病因与差额反馈（而非单纯返回 `True / False`）**：护栏在拦截违规时，不仅阻止错误结果流出，还会将精确的诊断码与数值差额（如缺失的具体类目 `category`、超支的具体分值 `excess_cents`）写入下一步观测状态，引导策略在后续轮次定向补召回或重算组合。
2. **纯代码确定性校验（摒弃 `LLM-as-a-Judge` 充当在线裁判）**：在线算账与合规校验若交给另一个大模型评判，仍面临裁判自身产生算术/属性幻觉、推理响应慢以及双倍消耗 Token 预算三大痛点；采用纯 Python 确定性护栏配合 `CP-SAT` 精确求解，可实现微秒级零延迟校验、零额外 Token 开销与 **0.00% 后验硬约束违规兜底**。

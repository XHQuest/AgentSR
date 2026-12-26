"""单步显微镜：零显卡跑通并打印 AgentSR 三智能体 + Harness 完整轨迹（共 44 行）。"""
import sys
from agent_sr.agents.inner_loop import RuleMockPolicy, call
from agent_sr.environment.shopping_env import ShoppingEnv
from agent_sr.schemas import CatalogItem, CouponRule, HardConstraints, ShoppingTask

MODE = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else "normal"
PAUSE = "--pause" in sys.argv  # 加 --pause 可按回车一步一步推进观察

items = [
    CatalogItem(sku_id="KB-11", parent_asin="P1", title="keyboard basic", category="keyboard", price_cents=1100, evidence_id="E1", snapshot_version="v1"),
    CatalogItem(sku_id="KB-12", parent_asin="P2", title="keyboard pro", category="keyboard", price_cents=1200, evidence_id="E2", snapshot_version="v1"),
    CatalogItem(sku_id="MS-11", parent_asin="P3", title="mouse basic", category="mouse", price_cents=1100, evidence_id="E3", snapshot_version="v1"),
    CatalogItem(sku_id="MS-12", parent_asin="P4", title="mouse pro", category="mouse", price_cents=1200, evidence_id="E4", snapshot_version="v1"),
]
budget = 500 if MODE == "infeasible" else 2000  # 满2300减500：选两件1100(=2200)超预算；选两件1200(=2400-500=1900)<=2000刚好达标
task = ShoppingTask(
    request_id="DEMO-01", query="keyboard mouse", request_timestamp=100,
    hard_constraints=HardConstraints(
        max_budget_cents=budget, required_categories=("keyboard", "mouse"), target_slate_size=2,
        coupons=(CouponRule(coupon_id="C_2300_500", min_spend_cents=2300, discount_cents=500),),
    ),
)
env, policy = ShoppingEnv(items, env_version="v2"), RuleMockPolicy()
state = env.reset(task)
print(f"=== 模式: {MODE} | 必选: {task.hard_constraints.required_categories} | 预算: {budget}分 | 优惠券: 满2300减500 ===")

while not state.terminated:
    role_before, action = state.active_role, policy.act(state)
    if MODE == "wrong_role" and role_before == "ranking":
        action, MODE = call("stop", local_ids=["C01", "C02"]), "normal"  # 故意让 Verifier(ranking) 越权调 stop
    elif MODE == "hallucinate" and role_before == "ranking":
        action, MODE = call("verify_slate", local_ids=["C01", "C99"]), "normal"  # 故意传入幻觉 SKU 编号 C99 看拦截与自动修复
    res = env.step(action)
    state, obs = res.state, res.observation
    print(f"\n[Step {state.step:02d}] 当前执行角色={role_before} -> 动作={action.tool}({action.arguments})")
    print(f"  ├─ Harness观测: status={obs.get('status')} | 违规拦截={state.violations}")
    print(f"  └─ 状态池更新: 下一步角色={state.active_role} | 候选池={list(state.candidate_pool)} | 已选={state.selected_local_ids}(券={state.applied_coupon_id}) | 剩余工具预算={state.remaining_calls}")
    if PAUSE and not state.terminated:
        input("  >>> 按回车继续下一步...")

selected_skus = [state.candidate_pool[k]["sku_id"] for k in state.selected_local_ids if k in state.candidate_pool]
print(f"\n=== 终态结束: reason={state.termination_reason} | 安全拒答={state.abstained} | 最终交付={state.selected_local_ids}({selected_skus}) | 奖励={env.reward():.3f} ===")

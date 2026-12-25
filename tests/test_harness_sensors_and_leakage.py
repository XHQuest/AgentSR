import pytest
from test_schemas_and_contracts import item, task

from agent_sr.agents.inner_loop import call
from agent_sr.environment.shopping_env import ShoppingEnv
from agent_sr.harness.sensors import LeakageDetector
from agent_sr.schemas import HardConstraints


def codes(errors):
    return {v["code"] for v in errors}


def test_action_sensors():
    env = ShoppingEnv([])
    s = env.reset(task())
    validate = env.harness.validate_action
    assert codes(validate(s, call("get_items", sku_ids=["a"]))) == {"WRONG_ROLE"}
    assert codes(validate(s, call("bad"))) == {"INVALID_FORMAT"}
    assert codes(validate(s, call("stop", local_ids=["C10"]))) == {"HALLUCINATED_SKU"}
    s.remaining_tokens = 0
    assert codes(validate(s, call("stop", abstain=True))) == {"BUDGET_EXHAUSTED"}
    forged = s.model_copy(update={"hard_constraints": HardConstraints(target_slate_size=4)})
    assert "CONSTRAINT_TAMPERING" in codes(validate(forged, call("stop", abstain=True)))


def test_slate_evidence_and_constraints():
    env = ShoppingEnv([item(attributes={"color": "blue"})])
    env.reset(
        task(hard_constraints=HardConstraints(required_categories=["tea"], max_budget_cents=99))
    )
    env.step(call("delegate", role="retrieval"))
    state = env.step(call("filter_catalog")).state
    result = env.harness.verify_slate(state, ["C01"], "bad", {"C01": {"color": "red"}})
    assert codes(result.violations) == {
        "OVER_BUDGET",
        "MISSING_CATEGORY",
        "INVALID_COUPON",
        "UNSUPPORTED_CLAIM",
    }
    assert result.final_price_cents == 100 and not result.valid
    state.candidate_pool["C01"]["evidence_id"] = ""
    assert "INVALID_EVIDENCE" in codes(env.harness.verify_slate(state, ["C01"]).violations)


def test_leakage():
    detect = LeakageDetector().check_leakage
    assert detect(10, [9, 10], {}) == []
    assert detect(10, [11], {"rows": [{"ESCI_label": "E", "review_timestamp": 12}]}) == [
        "FUTURE_HISTORY",
        "FUTURE_OBSERVATION",
        "HIDDEN_LABEL",
    ]
    env = ShoppingEnv([item(attributes={"esci_label": "E"})])
    with pytest.raises(ValueError):
        env.reset(task(history_timestamps=[11]))
    env.reset(task())
    env.step(call("delegate", role="retrieval"))
    blocked = env.step(call("filter_catalog"))
    assert blocked.terminated and not blocked.state.candidate_pool
    assert "esci_label" not in str(blocked.observation)

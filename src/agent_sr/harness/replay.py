from ..environment.shopping_env import ShoppingEnv
from ..schemas import ReplayReport, TrajectoryTrace


def _replay(trace, env, recorded):
    errors = []
    if env.reset(trace.task, trace.seed) != trace.initial_state:
        errors.append("initial_state")
    if len(trace.steps) != len(trace.actions):
        errors.append("length")
    for index, (action, expected) in enumerate(zip(trace.actions, trace.steps, strict=False)):
        if env.state.terminated:
            errors.append("early termination")
            break
        try:
            result = env.transition(action, expected.observation) if recorded else env.step(action)
        except (KeyError, TypeError, ValueError):
            errors.append(f"invalid step {index}")
            break
        if result != expected:
            errors.append(f"step {index}")
    if env.state != trace.final_state or not env.state.terminated:
        errors.append("final_state")
    if not recorded and not errors:
        if env.reward() != trace.raw_reward:
            errors.append("reward")
        if env.fallback() != (trace.fallback_local_ids, trace.fallback_coupon_id):
            errors.append("fallback")
    return ReplayReport(matched=not errors, mismatches=errors)


def replay_observation(trace: TrajectoryTrace, env: ShoppingEnv) -> ReplayReport:
    return _replay(trace, env, True)


def replay_environment(trace: TrajectoryTrace, env: ShoppingEnv) -> ReplayReport:
    return _replay(trace, env, False)

"""Shared Qwen3 chat serialization for demonstrations and live trajectories."""

import json
import math
import random
from typing import Any, Literal

from ..harness.guides import ROLE_TOOLS
from ..schemas import CONTRACTS, ShoppingTask, ToolCallAction
from ..schemas.state import RESERVED_PREF_KEYS


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


ObsVersion = Literal["v1", "v2", "v2_lite"]
_INTERNAL_OBS_KEYS = frozenset({"process_potential", "step_shaping_reward"})


def initial_messages(
    task: ShoppingTask,
    mode: str,
    obs_version: ObsVersion = "v1",
    *,
    include_rank_tool: bool = False,
):
    if mode == "single_agent":
        tools = {"single_agent": sorted(set(CONTRACTS) - {"delegate"})}
    elif mode == "multi_agent":
        tools = ROLE_TOOLS
    else:
        raise ValueError(f"unknown mode {mode}")
    if obs_version in ("v1", "v2_lite") and not include_rank_tool:
        tools = {
            role: [t for t in choices if t != "rank_candidates"] for role, choices in tools.items()
        }
    system = (
        'Return one JSON action {"tool":"name","arguments":{}}. Use local IDs. '
        "Start as "
        + ("single_agent" if mode == "single_agent" else "planner")
        + ". Allowed tools by role: "
        + _json(tools)
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": task.public_task_json()}]


def _public(value):
    if isinstance(value, dict):
        return {
            k: _public(v)
            for k, v in value.items()
            if k.lower()
            not in RESERVED_PREF_KEYS | {"ground_truth", "label", "labels", "relevance_label"}
            and "esci" not in k.lower()
            and "reward" not in k.lower()
        }
    if isinstance(value, (list, tuple)):
        return [_public(v) for v in value]
    return value


def _v2_observation(obs, state):
    fields = ("status", "feasible", "valid", "violations", "final_price_cents", "ranked_shortlist")
    data = {k: obs[k] for k in fields if k in obs}
    pool = state.get("candidate_pool", {})
    h = state.get("hard_constraints") or {}
    required = set(h.get("required_categories", ()) if isinstance(h, dict) else h.required_categories)
    data["missing_categories"] = sorted(required - {i["category"] for i in pool.values()})
    candidates = {}
    for item in obs.get("items", []):
        key = item.get("local_id") or state.get("sku_to_local_id", {}).get(item.get("sku_id"))
        if key and (not pool or key in pool):
            candidates[key] = item
    for key, item in pool.items():
        candidates.setdefault(key, item)
    groups = {}
    for key, item in candidates.items():
        groups.setdefault(item["category"], []).append(key)
    order = []
    while len(order) < 10:
        batch = [keys.pop(0) for cat, keys in groups.items() if cat in required and keys]
        if not batch:
            break
        order.extend(batch)
    order.extend(k for k in candidates if k not in order)
    data["items"] = []
    for key in order[:10]:
        i = candidates[key]
        scores = state.get("retrieval_scores", {}).get(key, {})
        score = i.get(
            "score",
            obs.get("scores", {}).get(
                key, scores.get("score_candidates", max(scores.values(), default=0.0))
            ),
        )
        data["items"].append(
            {
                "id": key,
                "title": i["title"][:48],
                "cat": i["category"],
                "brand": i["brand"],
                "price_cents": i["price_cents"],
                "attrs": i["attributes"],
                "score": round(float(score), 3),
            }
        )
    return _public(data)


def _v2_lite_observation(obs, state, *, sensor_feedback: bool = True):
    """Compact backward-compatible v2 observation: local IDs on recall turns only."""
    skip = {"items", "scores", "item_count"} | _INTERNAL_OBS_KEYS
    data = {k: v for k, v in obs.items() if k not in skip}
    pool = state.get("candidate_pool", {})
    h = state.get("hard_constraints") or {}
    required = set(
        h.get("required_categories", ()) if isinstance(h, dict) else h.required_categories
    )
    if sensor_feedback:
        missing = sorted(required - {i["category"] for i in pool.values()})
        if missing:
            data["missing_categories"] = missing
    elif data.get("violations"):
        data["violations"] = [{"code": "CONSTRAINT_FAILED"}]

    if "items" in obs:
        raw_items = list(obs["items"])
        groups: dict[str, list[dict[str, Any]]] = {}
        for item in raw_items:
            groups.setdefault(item["category"], []).append(item)
        ordered: list[dict[str, Any]] = []
        while len(ordered) < 5:
            batch = [
                groups[cat].pop(0)
                for cat in sorted(groups)
                if cat in required and groups[cat]
            ]
            if not batch:
                break
            ordered.extend(batch)
        seen_ids = {id(x) for x in ordered}
        ordered.extend(x for x in raw_items if id(x) not in seen_ids)
        sku_map = state.get("sku_to_local_id", {})
        compact_items = []
        for item in ordered[:5]:
            key = item.get("local_id") or sku_map.get(item.get("sku_id"))
            entry = {}
            if key:
                entry["id"] = key
            entry.update(
                title=item["title"][:56],
                category=item["category"],
                brand=item["brand"],
                price_cents=item["price_cents"],
            )
            compact_items.append(entry)
        data["items"] = compact_items
    elif "scores" in obs:
        data["scores"] = {
            k: round(float(v), 3) for k, v in list(obs["scores"].items())[:8]
        }
    return _public(data)


def observation_message(
    obs,
    state,
    count,
    mode,
    obs_version: ObsVersion = "v1",
    *,
    sensor_feedback: bool = True,
):
    if obs_version == "v2":
        data = _v2_observation(obs, state)
        if not sensor_feedback:
            data.pop("missing_categories", None)
            if data.get("violations"):
                data["violations"] = [{"code": "CONSTRAINT_FAILED"}]
    elif obs_version == "v2_lite":
        data = _v2_lite_observation(obs, state, sensor_feedback=sensor_feedback)
    else:
        data = _v1_observation(obs)
        if not sensor_feedback and data.get("violations"):
            data["violations"] = [{"code": "CONSTRAINT_FAILED"}]
    data.update(
        active_role="single_agent" if mode == "single_agent" else state["active_role"],
        remaining_calls=state["remaining_calls"],
        candidate_count=count,
        selected_local_ids=state["selected_local_ids"],
        applied_coupon_id=state["applied_coupon_id"],
    )
    return {"role": "tool", "content": _json(data)}


def _v1_observation(obs):
    # Project full and sampler-compacted observations onto the same fields.
    skip = {"items", "scores", "item_count"} | _INTERNAL_OBS_KEYS
    data = {k: v for k, v in obs.items() if k not in skip}
    if "items" in obs:
        data["items"] = [
            {
                "title": item["title"][:60],
                "category": item["category"],
                "brand": item["brand"],
                "price_cents": item["price_cents"],
            }
            for item in obs["items"][:3]
        ]
    if "scores" in obs and "items" not in obs:
        data["scores"] = dict(list(obs["scores"].items())[:8])
    return data


def format_episode_messages(
    record: dict[str, Any], obs_version: ObsVersion = "v1"
) -> list[dict[str, Any]]:
    trace, mode = record["trace"], record["mode"]
    task = ShoppingTask.model_validate(trace["task"])
    messages = initial_messages(task, mode, obs_version)
    turns = iter(record["messages"])
    if next(turns)["role"] != "user":
        raise ValueError("missing task")
    count = 0
    for action, step in zip(trace["actions"], trace["steps"], strict=True):
        if mode == "single_agent" and action["tool"] == "delegate":
            continue
        response, tool = next(turns), next(turns)
        if response["role"] != "assistant" or tool["role"] != "tool":
            raise ValueError("misaligned demonstration")
        expected = ToolCallAction.model_validate(action)
        if json.loads(response["content"]) != expected.model_dump(exclude={"tokens"}):
            raise ValueError("action disagrees with trace")
        obs, state = step["observation"], step["state"]
        # Compact traces strip the pool. For overlapping recalls the loader
        # restores exact union sizes using the original catalog.
        count = state.get(
            "candidate_count",
            len(state["candidate_pool"])
            or max(count, obs.get("item_count", len(obs.get("items", [])))),
        )
        messages.append({"role": "assistant", "content": response["content"]})
        messages.append(observation_message(obs, state, count, mode, obs_version))
    if next(turns, None) is not None:
        raise ValueError("extra demonstration turns")
    return messages


def restore_counts(record, catalog):
    """Replay only retrieval when multiple compact result sets can overlap."""
    trace = record["trace"]
    if sum("items" in s["observation"] for s in trace["steps"]) < 2:
        return
    seen = set()
    for raw, step in zip(trace["actions"], trace["steps"], strict=True):
        obs = step["observation"]
        if "items" in obs:
            action = ToolCallAction.model_validate(raw)
            hits = catalog.recall(
                action.tool, action.validated_args(), trace["task"]["user_history_summary"]
            )
            if len(hits) != obs.get("item_count", len(obs["items"])):
                raise ValueError("catalog disagrees with demonstration")
            seen.update(hits)
        step["state"]["candidate_count"] = len(seen)


# Explicit Qwen3 ChatML keeps the non-thinking generation prefix on every
# historical turn, even when a template would strip past thinking blocks.
ASSISTANT = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
END = "<|im_end|>"


def _segments_with_turn(messages):
    turn_counter = 0
    for msg in messages:
        role, content = msg["role"], msg["content"]
        if role == "assistant":
            if not content.strip():
                raise ValueError("empty assistant response")
            turn_idx = msg.get("turn_idx", turn_counter)
            turn_counter += 1
            yield ASSISTANT, False, -1
            yield content + END, msg.get("trainable", True), turn_idx
            yield "\n", False, -1
        else:
            if role == "tool":
                role, content = "user", f"<tool_response>\n{content}\n</tool_response>"
            yield f"<|im_start|>{role}\n{content}{END}\n", False, -1


def _segments(messages):
    for text, trainable, _ in _segments_with_turn(messages):
        yield text, trainable


def generation_prompt(messages):
    return "".join(text for text, _ in _segments(messages)) + ASSISTANT


def tokenize_masked_chat(
    messages: list[dict[str, Any]], tokenizer: Any, max_length: int = 2048
) -> dict[str, list[int]]:
    ids, labels = [], []
    for text, trainable in _segments(messages):
        tokens = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) + len(tokens) > max_length:
            break  # Never supervise a partial JSON action.
        ids.extend(tokens)
        labels.extend(tokens if trainable else [-100] * len(tokens))
    if not any(x != -100 for x in labels):
        raise ValueError("no complete assistant response fits max_length")
    return {"input_ids": ids, "labels": labels, "attention_mask": [1] * len(ids)}


def build_sft_example(record, tokenizer, max_length=2048, obs_version: ObsVersion = "v1"):
    return tokenize_masked_chat(format_episode_messages(record, obs_version), tokenizer, max_length)


def build_compat_windows(record, tokenizer, max_length=3072):
    """Pack whole v2 actions, repeating the task and preceding tool result on overflow."""
    messages = format_episode_messages(record, obs_version="v2")
    head = messages[:2]

    def length(turn):
        return sum(len(tokenizer.encode(text, add_special_tokens=False)) for text, _ in _segments(turn))

    prefix_len = length(head)
    window, used = head.copy(), prefix_len
    for n in range(2, len(messages), 2):
        # Carry the result of the previous action into the next training turn.
        turn = messages[n - 1 : n + 1] if n > 2 else messages[n : n + 1]
        size = length(turn)
        if prefix_len + size > max_length:
            raise ValueError("task, observation and complete action exceed compatibility context")
        if used + size > max_length:
            yield tokenize_masked_chat(window, tokenizer, max_length)
            window, used = head.copy(), prefix_len
        window.extend(turn)
        used += size
    yield tokenize_masked_chat(window, tokenizer, max_length)


def split_by_base_task(records, val_fraction=0.05, seed=42):
    def group(row):
        return row.get("base_task_id") or row["request_id"].rsplit(":", 1)[0]

    groups = sorted({group(r) for r in records})
    if len(groups) < 2 or not 0 < val_fraction < 1:
        raise ValueError("need at least two task groups and a fractional validation size")
    random.Random(seed).shuffle(groups)
    held = set(groups[-min(len(groups) - 1, math.ceil(len(groups) * val_fraction)) :])
    train, val = [], []
    for record in records:
        (val if group(record) in held else train).append(record)
    return train, val

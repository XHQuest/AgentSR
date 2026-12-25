import math
from copy import deepcopy
from typing import Any, Literal

from ..harness.sensors import DeterministicHarness
from ..retrieval import CatalogIndex
from ..retrieval.catalog import document, tokenize
from ..retrieval.dense_index import item_text
from ..retrieval.services import CatalogServices
from ..schemas import AgentState, CatalogItem, ShoppingTask, StepResult, ToolCallAction
from ..schemas.actions import LATENCY_MS
from .bundle_solver import eligible, solve_exact_bundle


class ShoppingEnv:
    def __init__(
        self,
        catalog: CatalogIndex | list[CatalogItem],
        *,
        services: CatalogServices | None = None,
        env_version: Literal["v1", "v2"] = "v1",
        process_shaping: bool = False,
        reward_mode: Literal["v1_corrected", "v2_rl"] = "v1_corrected",
    ):
        self.catalog = catalog if isinstance(catalog, CatalogIndex) else CatalogIndex(catalog)

        self.env_version = env_version
        self.services = services or (CatalogServices(self.catalog) if env_version == "v2" else None)
        self.process_shaping = process_shaping
        self.reward_mode = reward_mode

    def reset(self, task: ShoppingTask, seed: int = 42) -> AgentState:
        self._ids = {}
        self.harness = DeterministicHarness(task.hard_constraints, env_version=self.env_version)
        if self.harness.check_leakage(
            task.request_timestamp, task.history_timestamps, task.soft_preferences
        ):
            raise ValueError("task leakage")
        self.task = task.model_copy(deep=True)
        self.state = AgentState(
            **task.model_dump(include=set(AgentState.model_fields)),
            replay_seed=seed,
            remaining_calls=task.max_tool_calls,
            remaining_tokens=task.max_total_tokens,
            catalog_version=self.catalog.catalog_version,
            index_version=self.catalog.index_version,
        )
        return self.state.model_copy(deep=True)

    def snapshot(self) -> dict[str, Any]:
        snap = {"state": self.state.model_dump(), "task": self.task.model_dump()}
        if self.env_version == "v2":
            snap["ids"] = self._ids.copy()
        return deepcopy(snap)

    def restore(self, snap: dict[str, Any]) -> AgentState:
        state = AgentState.model_validate(deepcopy(snap["state"]))
        task = ShoppingTask.model_validate(deepcopy(snap["task"]))
        if (
            state.catalog_version != self.catalog.catalog_version
            or state.index_version != self.catalog.index_version
            or state.hard_constraints != task.hard_constraints
        ):
            raise ValueError("incompatible snapshot")
        self.reset(task, state.replay_seed)
        self._ids = snap.get("ids", state.sku_to_local_id).copy()
        self.state = state
        return state.model_copy(deep=True)

    def _utility(self, key):
        s = self.state
        return self.services.trusted_item_utility(
            CatalogItem.model_validate(s.candidate_pool[key]),
            self.task,
            s.retrieval_scores.get(key, {}),
        )

    def _potential(self):
        s = self.state
        cats = set(s.hard_constraints.required_categories)
        covered = {i["category"] for i in s.candidate_pool.values()}
        coverage = len(cats & covered) / len(cats) if cats else float(bool(covered))
        valid = self.harness.verify_slate(s, s.selected_local_ids, s.applied_coupon_id).valid
        best = max((self._utility(k) for k in s.candidate_pool), default=0.0)
        return 0.45 * coverage + 0.35 * valid + 0.20 * min(1.0, best / 1.5)

    def reward(self, reward_mode: Literal["v1_corrected", "v2_rl"] | None = None):
        from .reward import composite_reward

        certificate = (
            self.services.is_globally_infeasible(self.task.hard_constraints)
            if self.state.abstained and self.services
            else None
        )
        return composite_reward(
            self.state,
            self.task,
            self.catalog.items,
            is_infeasible=certificate,
            reward_mode=reward_mode or self.reward_mode,
        )

    def solve(self, ids=None):
        s = self.state
        keys = list(s.candidate_pool) if ids is None else ids
        if self.env_version == "v2":
            items = [CatalogItem.model_validate(s.candidate_pool[k]) for k in keys]
            scores = {
                i.sku_id: self.services.trusted_item_utility(
                    i, self.task, s.retrieval_scores.get(k, {})
                )
                for k, i in zip(keys, items, strict=True)
            }
            return solve_exact_bundle(items, s.hard_constraints, item_scores=scores, time_limit_s=0.1)
        return solve_exact_bundle(
            [CatalogItem.model_validate(s.candidate_pool[k]) for k in keys], s.hard_constraints
        )

    def fallback(self) -> tuple[list[str], str | None]:
        """Compute a recovery slate separately, without changing the policy outcome."""
        if self.state.termination_reason not in ("budget", "stall"):
            return [], None
        solution = self.solve()
        return [
            self.state.sku_to_local_id[sku] for sku in solution.selected_sku_ids
        ], solution.applied_coupon_id

    def _rank(self, ordered):
        for scores in self.state.retrieval_scores.values():
            scores.pop("rank_candidates", None)
        for rank, key in enumerate(ordered, 1):
            self.state.retrieval_scores.setdefault(key, {})["rank_candidates"] = 1 / math.log2(rank + 1)

    def _effective_coupon(self, args) -> str | None:
        if args.coupon_id is not None:
            return args.coupon_id
        s = self.state
        if (
            self.env_version == "v2"
            and not getattr(args, "abstain", False)
            and s.applied_coupon_id is not None
            and args.local_ids
            and sorted(args.local_ids) == sorted(s.selected_local_ids)
        ):
            return s.applied_coupon_id
        return None

    def _observe(self, tool, args):
        s = self.state
        if tool == "rank_candidates":
            ordered = list(dict.fromkeys(args.local_ids))
            sol = self.solve(ordered)
            if not sol.feasible:
                sol = self.solve()
            return dict(
                **sol.model_dump(),
                local_ids=[s.sku_to_local_id[k] for k in sol.selected_sku_ids],
                ranked_shortlist=ordered,
            )
        if tool == "score_candidates" and self.env_version == "v2":
            if self.services.reranker is None:
                scores = {k: self._utility(k) for k in args.local_ids}
            else:
                pairs = [
                    (s.query, item_text(CatalogItem.model_validate(s.candidate_pool[k])))
                    for k in args.local_ids
                ]
                values = self.services.reranker.score_pairs(pairs)
                scores = {k: float(v) for k, v in zip(args.local_ids, values, strict=True)}
            return {"status": "OK", "scores": scores}
        if tool == "score_candidates":
            query = set(tokenize(s.query))
            scores = {
                k: len(query.intersection(document(CatalogItem.model_validate(s.candidate_pool[k]))))
                / max(len(query), 1)
                for k in args.local_ids
            }
            return {"status": "OK", "scores": scores}
        if tool == "solve_bundle":
            sol = self.solve(args.local_ids)
            return dict(
                **sol.model_dump(), local_ids=[s.sku_to_local_id[i] for i in sol.selected_sku_ids]
            )
        if tool in ("verify_slate", "stop") and args.local_ids:
            eff_coupon = self._effective_coupon(args)
            check = self.harness.verify_slate(
                s, args.local_ids, eff_coupon, args.claimed_attributes
            )
            return dict(status="OK" if check.valid else "REPAIR", **check.model_dump())
        if tool in LATENCY_MS:
            if self.env_version == "v2":
                limit = min(getattr(args, "top_k", 25), 25)
                if tool == "filter_catalog":
                    hits = self.services.structured_filter(
                        s.query,
                        args.category,
                        args.max_price_cents,
                        args.attributes,
                        limit,
                        s.hard_constraints,
                    )
                elif tool == "dense_search":
                    hits = self.services.dense_search(args.query, limit)
                elif tool == "cf_recall" and not self.catalog.item_neighbors:
                    hits = self.catalog.search(" ".join(s.user_history_summary) or s.query, limit)
                else:
                    hits = self.catalog.recall(
                        tool,
                        args.model_copy(update={"top_k": limit}) if hasattr(args, "top_k") else args,
                        s.user_history_summary,
                    )
                facts = []
                for sku, score in hits.items():
                    key = self._ids.setdefault(sku, f"C{len(self._ids) + 1:02d}")
                    facts.append(
                        dict(**self.catalog.items[sku].model_dump(), local_id=key, score=score)
                    )
                return {"status": "OK" if hits else "EMPTY", "items": facts, "scores": hits}
            hits = self.catalog.recall(tool, args, s.user_history_summary)
            facts = [self.catalog.items[k].model_dump() for k in hits]
            return {"status": "OK" if hits else "EMPTY", "items": facts, "scores": hits}
        return dict(status="OK", **args.model_dump())

    def step(self, action: ToolCallAction) -> StepResult:
        return self.transition(action, None)

    def transition(self, action, recorded):
        """Apply a recorded observation without executing its retrieval or solver call."""
        s, tool = self.state, action.tool
        if s.terminated:
            raise RuntimeError("episode ended")
        errors = self.harness.validate_action(s, action)
        if self.process_shaping:
            if self.services is None:
                self.services = CatalogServices(self.catalog)
            phi_before = self._potential()
        before = (len(s.candidate_pool), tuple(s.selected_local_ids), len(s.completed_subtasks))
        s.step += 1
        used = min(action.tokens, s.remaining_tokens)
        s.tokens_used += used
        s.remaining_tokens -= used
        if errors:
            obs = {"status": "INVALID", "violations": errors}
            if tool == "stop" or any(e["code"] == "BUDGET_EXHAUSTED" for e in errors):
                s.termination_reason = "invalid" if tool == "stop" else "budget"
        else:
            args = action.validated_args()
            if tool == "rank_candidates":
                self._rank(list(dict.fromkeys(args.local_ids)))
            obs = deepcopy(recorded) if recorded is not None else self._observe(tool, args)
            issues = self.harness.check_leakage(s.request_timestamp, [], obs)
            if issues:
                obs = {"status": "BLOCKED", "violations": [{"code": code} for code in issues]}
                s.termination_reason = "leakage"
            if tool in LATENCY_MS:
                s.tool_calls_used += 1
                s.remaining_calls -= 1
                s.proxy_latency_ms += LATENCY_MS[tool]
                s.active_role = "planner"
            if not issues:
                self._apply(tool, args, obs)
        if tool != "delegate" or errors:
            s.violations = obs.get("violations", [])
        s.last_observation = obs
        after = (len(s.candidate_pool), tuple(s.selected_local_ids), len(s.completed_subtasks))
        if tool != "delegate" or errors:
            s.stall_rounds = s.stall_rounds + 1 if before == after else 0
        if not s.termination_reason:
            if (
                s.step >= self.task.max_steps
                or s.remaining_tokens <= 0
                or (s.remaining_calls <= 0 and self.env_version == "v1")
                or (
                    s.proxy_latency_ms >= s.deadline_ms
                    and not (self.env_version == "v2" and s.remaining_calls == 0)
                )
            ):
                s.termination_reason = "budget"
            elif s.remaining_calls and s.stall_rounds >= self.task.max_stall_rounds:
                s.termination_reason = "stall"
        s.terminated = s.termination_reason is not None
        if self.process_shaping:
            phi = self._potential()
            obs["process_potential"] = round(phi, 4)
            obs["step_shaping_reward"] = 0.0 if s.terminated else 0.15 * (phi - phi_before)
        return StepResult(
            state=s.model_copy(deep=True), observation=deepcopy(obs), terminated=s.terminated
        )

    def _apply(self, tool, args, obs):
        s = self.state
        if tool == "delegate":
            s.active_role = args.role
            return
        if tool == "clarify":
            s.termination_reason = "clarify"
            return
        if "items" in obs and s.violations:
            # A repaired pool invalidates the previously rejected selection.
            s.selected_local_ids = []
            s.applied_coupon_id = None
        for item in obs.get("items", []):
            sku = item["sku_id"]
            if self.env_version == "v2":
                key = self._ids.setdefault(sku, f"C{len(self._ids) + 1:02d}")
                if item["local_id"] != key or item["score"] != obs["scores"][sku]:
                    raise ValueError("inconsistent recall")
                s.sku_to_local_id[sku] = key
                item = {k: v for k, v in item.items() if k not in ("local_id", "score")}
            else:
                key = s.sku_to_local_id.setdefault(sku, f"C{len(s.candidate_pool) + 1:02d}")
            s.candidate_pool[key] = item
            s.retrieval_scores.setdefault(key, {})[tool] = obs["scores"][sku]
        if self.env_version == "v2" and len(s.candidate_pool) > 48:
            protected = set(s.selected_local_ids)
            for cat in set(s.hard_constraints.required_categories):
                witnesses = [
                    k
                    for k, v in s.candidate_pool.items()
                    if v["category"] == cat
                    and eligible(CatalogItem.model_validate(v), s.hard_constraints)
                ]
                witnesses.sort(key=lambda k: (s.candidate_pool[k]["price_cents"], -self._utility(k)))
                protected.update(witnesses[:2])
            candidates = sorted(
                (k for k in s.candidate_pool if k not in protected), key=self._utility
            )
            need = len(s.candidate_pool) - 48
            if len(candidates) < need:
                extra = sorted(
                    (
                        k
                        for k in s.candidate_pool
                        if k not in s.selected_local_ids and k not in protected
                    ),
                    key=self._utility,
                )
                if len(candidates) + len(extra) < need:
                    fallback = sorted(
                        (
                            k
                            for k in protected
                            if k not in s.selected_local_ids
                        ),
                        key=self._utility,
                    )
                    candidates.extend(fallback)
                else:
                    candidates.extend(extra)
            for key in candidates[:need]:
                del s.sku_to_local_id[s.candidate_pool.pop(key)["sku_id"]]
                s.retrieval_scores.pop(key, None)
        if tool == "score_candidates":
            for key, score in obs["scores"].items():
                s.retrieval_scores.setdefault(key, {})[tool] = score
        if tool in ("solve_bundle", "rank_candidates"):
            s.selected_local_ids = obs["local_ids"]
            s.applied_coupon_id = obs["applied_coupon_id"]
        if tool in ("verify_slate", "stop"):
            eff_coupon = self._effective_coupon(args)
            s.selected_local_ids = args.local_ids
            s.applied_coupon_id = eff_coupon
        if tool == "stop":
            s.abstained = args.abstain
            s.termination_reason = "abstain" if args.abstain else "submit"
        if obs["status"] in ("OK", "OPTIMAL", "FEASIBLE", "EMPTY") and tool not in s.completed_subtasks:
            s.completed_subtasks.append(tool)

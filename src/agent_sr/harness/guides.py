ROLE_TOOLS = {
    "planner": ("delegate", "clarify", "stop"),
    "retrieval": ("lexical_search", "dense_search", "cf_recall", "filter_catalog", "get_items"),
    "ranking": ("score_candidates", "rank_candidates", "solve_bundle", "verify_slate"),
}


def repair_guide(violations):
    codes = {v["code"] for v in violations}
    if "MISSING_CATEGORY" in codes:
        return "filter_catalog"
    if "OVER_BUDGET" in codes or "WRONG_SIZE" in codes:
        return "solve_bundle"
    return "verify_slate" if codes else "stop"

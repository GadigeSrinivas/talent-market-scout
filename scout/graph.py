from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from .nodes import (BATCH_SIZE, MIN_POSTINGS, analyse_batch, analyse_market, ask_user,
                    broaden_search, check_request, fetch_postings, merge_analysis,
                    plan_search, write_brief)
from .state import ScoutState


def route_after_check(state):            # decision 1: clarify or skip
    return "ask_user" if state.get("needs_clarification") else "plan_search"


def route_after_fetch(state):            # decision 2: enough postings, or broaden and fetch again (max 2 retries)
    if len(state["postings"]) < MIN_POSTINGS and state["fetch_attempts"] <= 2:
        return "broaden_search"
    return "analyse_market"


def fan_out(state):                      # one parallel analyse_batch per chunk (Send API)
    posts = state.get("analysis_postings", [])
    if not posts:
        return "merge_analysis"
    return [Send("analyse_batch", {"batch": posts[k:k + BATCH_SIZE], "role": state["role"]})
            for k in range(0, len(posts), BATCH_SIZE)]


def build_graph():
    g = StateGraph(ScoutState)
    for name, fn in [("check_request", check_request), ("ask_user", ask_user),
                     ("plan_search", plan_search), ("fetch_postings", fetch_postings),
                     ("broaden_search", broaden_search), ("analyse_market", analyse_market),
                     ("analyse_batch", analyse_batch), ("merge_analysis", merge_analysis),
                     ("write_brief", write_brief)]:
        g.add_node(name, fn)

    g.add_edge(START, "check_request")
    g.add_conditional_edges("check_request", route_after_check, ["ask_user", "plan_search"])
    g.add_edge("ask_user", "check_request")
    g.add_edge("plan_search", "fetch_postings")
    g.add_conditional_edges("fetch_postings", route_after_fetch, ["broaden_search", "analyse_market"])
    g.add_edge("broaden_search", "fetch_postings")
    g.add_conditional_edges("analyse_market", fan_out)
    g.add_edge("analyse_batch", "merge_analysis")
    g.add_edge("merge_analysis", "write_brief")
    g.add_edge("write_brief", END)
    return g.compile(checkpointer=MemorySaver())
from langgraph.graph import END, START, StateGraph

from .nodes import agent, evidence, finalize, retrieval
from .state import Ranked, Run, State


def compile_graph():
    # A separate branch graph lets RRF and reranking advance while Jev is
    # still in flight. Sibling nodes in a single superstep would wait for it.
    search = StateGraph(State, context_schema=Run, output_schema=Ranked)
    for name, fn in [
        ("dense", retrieval.dense),
        ("bm25", retrieval.sparse),
        ("rrf", retrieval.fusion),
        ("rerank", retrieval.rerank),
    ]:
        search.add_node(name, fn)
    search.add_edge(START, "dense")
    search.add_edge(START, "bm25")
    search.add_edge(["dense", "bm25"], "rrf")
    search.add_edge("rrf", "rerank")
    search.add_edge("rerank", END)

    graph = StateGraph(State, context_schema=Run)
    graph.add_node("memory", retrieval.memory)
    graph.add_node("resolve_query", retrieval.query)
    graph.add_node("search", search.compile())
    graph.add_node("intent", retrieval.classify)
    graph.add_node("policy", retrieval.plan)
    graph.add_node("expand", retrieval.expand)
    graph.add_node("prepare_evidence", evidence.prepare)
    graph.add_node("generate", agent.answer)
    graph.add_node("tools", agent.tools)
    graph.add_node("finalize", finalize.finalize)
    graph.add_edge(START, "memory")
    graph.add_edge("memory", "resolve_query")
    graph.add_edge("resolve_query", "search")
    graph.add_edge("resolve_query", "intent")
    graph.add_edge(["search", "intent"], "policy")
    graph.add_edge("policy", "expand")
    graph.add_edge("expand", "prepare_evidence")
    graph.add_edge("prepare_evidence", "generate")
    graph.add_conditional_edges(
        "generate",
        lambda state: "tools" if state["repeat"] else "finalize",
        ["tools", "finalize"],
    )
    graph.add_edge("tools", "generate")
    graph.add_edge("finalize", END)
    return graph.compile()

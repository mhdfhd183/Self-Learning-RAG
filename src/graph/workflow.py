from functools import partial
from langgraph.graph import StateGraph, END
from src.graph.state import GraphState
from src.graph.nodes import (
    retrieve_node,
    grade_documents_node,
    rewrite_query_node,
    web_search_node,
    generate_node,
    hallucination_check_node,
)
from config.settings import settings

MAX_VERIFICATION_RETRIES = 1

def decide_after_grading(state: GraphState) -> str:
    # If no local docs or docs aren't relevant, go straight to web search
    if state.get("needs_web_search", False):
        if state.get("rewrite_count", 0) < settings.MAX_REWRITE_RETRIES:
            return "transform_query"
        return "web_search"
    return "generate"

def decide_after_hallucination(state: GraphState) -> str:
    # If it is grounded, we are done
    if state.get("is_grounded", True):
        return END

    # If it was already a web search, DO NOT re-search (avoids 429 rate limits)
    if state.get("needs_web_search", False):
        return END

    # Only retry if it came from local docs
    if state.get("verification_retry_count", 0) < MAX_VERIFICATION_RETRIES:
        return "retry_web_search"

    return END

def increment_verification_retry(state: GraphState) -> dict:
    return {
        "verification_retry_count": state.get("verification_retry_count", 0) + 1,
        "trace_logs": state.get("trace_logs", []) + ["Answer not fully grounded; retrying with web fallback"],
    }

def create_adaptive_rag_graph(retriever):
    workflow = StateGraph(GraphState)

    workflow.add_node("retrieve", partial(retrieve_node, retriever=retriever))
    workflow.add_node("grade_documents", grade_documents_node)
    workflow.add_node("transform_query", rewrite_query_node)
    workflow.add_node("web_search", web_search_node)
    workflow.add_node("generate", generate_node)
    # workflow.add_node("hallucination_check", hallucination_check_node)
    workflow.add_node("retry_web_search", increment_verification_retry)
    workflow.add_node(
        "hallucination_check",
        partial(hallucination_check_node, retriever=retriever)
    )

    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "grade_documents")

    workflow.add_conditional_edges(
        "grade_documents",
        decide_after_grading,
        {
            "transform_query": "transform_query",
            "web_search": "web_search",
            "generate": "generate",
        },
    )

    workflow.add_edge("transform_query", "web_search")
    workflow.add_edge("web_search", "generate")
    workflow.add_edge("generate", "hallucination_check")

    workflow.add_conditional_edges(
        "hallucination_check",
        decide_after_hallucination,
        {
            "retry_web_search": "retry_web_search",
            END: END,
        },
    )

    workflow.add_edge("retry_web_search", "web_search")

    return workflow.compile()
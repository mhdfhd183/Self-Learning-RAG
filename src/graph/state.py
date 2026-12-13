from typing import List, TypedDict


class GraphState(TypedDict):
    question: str
    original_question: str
    search_query: str
    generation: str
    documents: List[str]
    rewrite_count: int
    verification_retry_count: int
    needs_web_search: bool
    is_grounded: bool
    trace_logs: List[str]
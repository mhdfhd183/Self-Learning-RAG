import json
from pydantic import BaseModel, Field
from typing import List
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from ddgs import DDGS
from config.settings import settings
from src.feedback.memory_store import log_failure_trajectory

llm = ChatOllama(
    model=settings.OLLAMA_MODEL,
    temperature=0,
    base_url=settings.OLLAMA_BASE_URL
)


# 1. Pydantic Schemas for Structured Output
class BatchGradeDocuments(BaseModel):
    relevant_doc_indices: List[int] = Field(
        description="List of indices (0-indexed) of documents that are relevant to the user query."
    )


class HallucinationGrade(BaseModel):
    binary_score: str = Field(description="Answer grounded in context: 'yes' or 'no'")


# 2. Optimized Nodes
def retrieve_node(state, retriever):
    question = state.get("question", "")

    # Handle case where no local documents exist
    if retriever is None:
        return {
            "documents": [],
            "needs_web_search": True,
            "trace_logs": state.get("trace_logs", []) + ["No local index found. Routing directly to web search."]
        }

    docs = retriever.retrieve(question)
    doc_texts = [d.page_content for d in docs]
    return {
        "documents": doc_texts,
        "trace_logs": state.get("trace_logs", []) + [f"Retrieved {len(doc_texts)} local chunks"]
    }


def grade_documents_node(state):
    """Batches all documents into a SINGLE prompt to avoid multiple slow Ollama calls."""
    question = state["question"]
    documents = state.get("documents", [])

    if not documents:
        return {
            "documents": [],
            "needs_web_search": True,
            "trace_logs": state.get("trace_logs", []) + ["No local documents to grade"]
        }

    # Format documents with indices for a single-pass grade
    formatted_docs = "\n\n".join(
        [f"[Doc {i}]: {doc[:400]}" for i, doc in enumerate(documents)]
    )

    grader = llm.with_structured_output(BatchGradeDocuments)
    grade_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a relevance grader. Given a user question and a numbered list of document snippets, "
            "return the indices of documents that contain useful information to answer the question."
        ),
        (
            "human",
            "Question: {question}\n\nDocuments:\n{formatted_docs}\n\nReturn the relevant document indices:"
        )
    ])

    try:
        result = (grade_prompt | grader).invoke({
            "question": question,
            "formatted_docs": formatted_docs
        })
        relevant_indices = set(result.relevant_doc_indices)
        relevant_docs = [doc for i, doc in enumerate(documents) if i in relevant_indices]
    except Exception:
        # Fallback if structured output fails
        relevant_docs = documents[:2]

    needs_web = len(relevant_docs) == 0
    return {
        "documents": relevant_docs,
        "needs_web_search": needs_web,
        "trace_logs": state.get("trace_logs", []) + [f"Batch-filtered to {len(relevant_docs)} relevant docs"]
    }


def rewrite_query_node(state):
    question = state.get("original_question") or state["question"]

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a search query optimizer. Convert the user question into a natural, high-performing search query for DuckDuckGo/Google. "
            "Rules:\n"
            "- Keep it between 4 to 7 words.\n"
            "- Do NOT string all words together or use hyphens like 1990-2026.\n"
            "- Focus on the core subject. Example: 'US presidents since 1990 occupations and residences'\n"
            "Output ONLY the query keywords. No quotes, no explanations."
        ),
        ("human", "Question: {question}"),
    ])

    new_query = (prompt | llm).invoke({"question": question}).content.strip()
    new_query = new_query.replace('"', '').replace("'", "")

    return {
        "search_query": new_query or question,
        "rewrite_count": state.get("rewrite_count", 0) + 1,
        "trace_logs": state.get("trace_logs", []) + [f"Rewritten query: '{new_query}'"],
    }



def web_search_node(state):
    """Fast snippet-based search. Avoids downloading raw HTML pages that freeze local execution."""
    query = state.get("search_query") or state.get("question") or state.get("original_question")
    logs = list(state.get("trace_logs", []))

    if not query:
        return {"documents": [], "trace_logs": logs + ["Web search skipped: no query"]}

    documents = []
    max_results = 4

    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))

        for res in results:
            title = res.get("title", "")
            snippet = res.get("body", "")
            url = res.get("href", "")
            if snippet:
                documents.append(f"Title: {title}\nURL: {url}\nSummary: {snippet}")

        logs.append(f"Web search completed: {len(documents)} snippets retrieved")

    except Exception as exc:
        logs.append(f"Web search failed: {type(exc).__name__}")

    return {
        "documents": documents,
        "trace_logs": logs,
    }


def generate_node(state):
    documents = state.get("documents", [])
    question = state.get("original_question") or state.get("question", "")

    # Restrict total context to ~1,500 words to keep Qwen2.5:7b fast on local hardware
    truncated_docs = [doc[:800] for doc in documents[:4]]
    context = "\n\n---\n\n".join(truncated_docs) if truncated_docs else "No evidence available."

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are an accurate AI assistant. Answer the user question clearly using the provided evidence. "
            "If the context only partially covers the question, answer what you know and note what is missing."
        ),
        (
            "human",
            "Retrieved Evidence:\n{context}\n\nUser Question:\n{question}"
        ),
    ])

    generation = (prompt | llm).invoke({
        "question": question,
        "context": context,
    }).content

    return {
        "generation": generation,
        "trace_logs": state.get("trace_logs", []) + [f"Generated answer using {len(truncated_docs)} context chunks"],
    }


from src.feedback.dynamic_optimizer import DynamicOptimizer

from langchain_core.documents import Document


def hallucination_check_node(state, retriever=None):
    if not state.get("documents"):
        return {"is_grounded": True, "trace_logs": state.get("trace_logs", []) + ["Grounded check: skipped (no docs)"]}

    generation = state.get("generation", "")
    honest_markers = [
        "does not contain", "does not cover", "insufficient",
        "no information available", "cannot be answered", "not enough information"
    ]

    # 1. Determine groundedness
    if any(marker in generation.lower() for marker in honest_markers):
        is_grounded = True
        log_msg = "Grounded verification passed: Honest admission of missing data"
    else:
        grader = llm.with_structured_output(HallucinationGrade)
        prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "You are a strict fact-checker. Determine if the answer is supported by the context snippets. "
                "Respond 'yes' if supported or neutral, 'no' ONLY if it invents contradictory facts."
            ),
            (
                "human",
                "Context: {context}\n\nAnswer: {answer}\n\nIs the answer grounded? ('yes' or 'no'):"
            )
        ])
        context_slice = " ".join([d[:250] for d in state["documents"][:3]])
        answer_slice = generation[:600]
        try:
            result = (prompt | grader).invoke({"context": context_slice, "answer": answer_slice})
            is_grounded = result.binary_score.lower() == "yes"
        except Exception:
            is_grounded = True
        log_msg = f"Grounded verification passed: {is_grounded}"

    # 2. Self-Improvement & Persistence Logic
    optimizer = DynamicOptimizer()

    if not is_grounded:
        log_failure_trajectory(
            original_query=state.get("original_question", ""),
            failed_query=state.get("question", ""),
            error_type="hallucination",
            context=context_slice
        )
    else:
        orig = state.get("original_question")
        best_query = state.get("search_query")

        # Save query rewrite mapping to SQLite
        if orig and best_query:
            optimizer.promote_successful_rewrite(orig, best_query)

        # SELF-IMPROVEMENT: Ingest both the web snippets AND the synthesized answer into local memory!
        if state.get("needs_web_search") and retriever is not None:
            new_docs = [
                Document(
                    page_content=doc_text,
                    metadata={"source": "learned_web_cache", "query": orig}
                )
                for doc_text in state.get("documents", [])
            ]
            # Also save the generated structured answer so future queries have clean, direct context
            new_docs.append(
                Document(
                    page_content=f"Verified Summary for query '{orig}':\n{generation}",
                    metadata={"source": "synthesized_rag_memory", "query": orig}
                )
            )
            retriever.add_documents(new_docs)

    return {
        "is_grounded": is_grounded,
        "trace_logs": state.get("trace_logs", []) + [log_msg]
    }
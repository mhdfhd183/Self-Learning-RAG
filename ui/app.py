import streamlit as st
from src.retrieval.hybrid_retriever import HybridRetriever
from src.graph.workflow import create_adaptive_rag_graph
from langchain_core.documents import Document

st.set_page_config(page_title="Self-Improving Adaptive RAG", layout="wide")
st.title("🧠 Self-Improving Adaptive RAG (Qwen-2.5:7b)")

# Sample documents for sandbox demonstration
sample_docs = [
    Document(page_content="LangGraph is a library for building stateful, multi-actor applications with LLMs."),
    Document(page_content="RAGAS is an evaluation framework for Retrieval Augmented Generation systems."),
    Document(page_content="FlashRank provides sub-millisecond local cross-encoder reranking on CPU.")
]


@st.cache_resource
def get_pipeline():
    retriever = HybridRetriever(sample_docs)
    return create_adaptive_rag_graph(retriever)


app = get_pipeline()

query = st.text_input("Enter your question:", placeholder="What is FlashRank used for?")

if st.button("Run Adaptive Pipeline"):
    if query:
        with st.spinner("Processing through LangGraph state machine..."):
            initial_state = {
                "question": query,
                "original_question": query,
                "rewrite_count": 0,
                "trace_logs": []
            }
            result = app.invoke(initial_state)

            col1, col2 = st.columns([2, 1])
            with col1:
                st.subheader("Final Response")
                st.markdown(result["generation"])

                with st.expander("Retrieved Context Chunks"):
                    for idx, doc in enumerate(result["documents"]):
                        st.info(f"**Chunk {idx + 1}:** {doc}")

            with col2:
                st.subheader("Graph Execution Traces")
                for log in result["trace_logs"]:
                    st.code(log, language="markdown")
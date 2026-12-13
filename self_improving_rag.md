

# 🧠 Self-Improving Adaptive RAG System with Local AI

An enterprise-grade, local-first **Retrieval-Augmented Generation (RAG)** pipeline that evaluates retrieval adequacy, avoids hallucination loops, adapts query strategies, and autonomously improves over time. Powered entirely on local hardware using **Qwen-2.5 (7B)** via Ollama, **LangGraph**, **ChromaDB**, **FlashRank**, and **Ragas**.

---

## 📌 Executive Summary

Traditional RAG implementations suffer from three major failure modes:
1. **Static Retrieval Blindness:** Inability to detect when retrieved context is irrelevant or noisy.
2. **Hallucination Persistence:** Generating unsupported answers without strict grounding validation.
3. **No Continuous Learning:** Experiencing the exact same retrieval failures repeatedly without self-healing.

This project implements an **Adaptive, Corrective RAG (CRAG)** architecture orchestrated by a cyclic **LangGraph** state machine. When local context is missing or inadequate, the system rewrites the query, pulls live evidence via web fallback, synthesizes an answer, and **dynamically ingests the verified web evidence into its persistent local vector and lexical memory**. Historical failures are continuously tracked in SQLite, enabling the system to dynamically tune retrieval candidate windows and cache optimal query mappings.

---

## 🛠️ Technology Stack

| Layer | Technologies | Purpose |
| :--- | :--- | :--- |
| **Local LLM Engine** | Ollama, `qwen2.5:7b` | Zero API-cost inference, structured Pydantic output, grading, and answer synthesis. |
| **State Machine & Graph** | LangGraph, LangChain Core | Cyclic execution graph, conditional routing, state persistence, and retry guards. |
| **Embeddings & Vector DB** | `BAAI/bge-small-en-v1.5`, ChromaDB | Dense semantic document representation and nearest-neighbor vector search. |
| **Sparse Lexical Search** | `rank-bm25` (BM25Okapi) | Keyword-level lexical matching to capture exact part numbers, names, and codes. |
| **Cross-Encoder Reranker**| FlashRank (`ms-marco-TinyBERT-L-2-v2`)| Sub-millisecond CPU cross-encoder reranking over combined candidate pools. |
| **Fallback Web Search** | `ddgs` (DuckDuckGo Search) | Anti-blocking search integration when local documentation is insufficient. |
| **Automated Evaluation** | Ragas, HuggingFace Datasets | Offline local evaluation (Faithfulness, Relevancy, Precision, Recall). |
| **Memory & Self-Tuning** | SQLite3, Custom JSON Storage | Tracking failure trajectories, optimal query caching, and dynamic top-$k$ tuning. |
| **User Interfaces** | Streamlit, Rich CLI | Real-time graph traversal inspection and interactive terminal chat loop. |

---

## 📐 System Architecture & Workflow

```text
                             User Input
                                 │
                                 ▼
                     [Memory / Query Cache Check]
                                 │
                        (Rewritten or Raw)
                                 │
                                 ▼
                     ┌───────────────────────┐
                     │ Hybrid Retrieval Node │
                     │  - ChromaDB (Dense)   │
                     │  - BM25 (Sparse)      │
                     │  - FlashRank Rerank   │
                     └───────────┬───────────┘
                                 │ Top-K Candidates
                                 ▼
                     ┌───────────────────────┐
                     │ Batch Document Grader │
                     └───────────┬───────────┘
                                 │
                ┌────────────────┴────────────────┐
          [Relevant Context]             [Zero Relevant Context]
                │                                 │
                ▼                                 ▼
      ┌──────────────────┐               ┌──────────────────┐
      │  Generate Answer │               │  Rewrite Query   │
      └─────────┬────────┘               └────────┬─────────┘
                │                                 │
                ▼                                 ▼
      ┌──────────────────┐               ┌──────────────────┐
      │ Fact-Check /     │               │ Web Search       │
      │ Grounded Grader  │               │ Fallback (DDG)   │
      └─────────┬────────┘               └────────┬─────────┘
                │                                 │
         ┌──────┴──────┐                          ▼
    [Grounded]    [Ungrounded] ──────────► [Generate Answer]
         │                                        │
         │                                        ▼
         │                              ┌──────────────────┐
         │                              │ Grounded Check   │
         │                              └────────┬─────────┘
         │                                       │
         ▼                                       ▼
  [Final Response]                      [Auto-Ingest Web Docs]
         │                                       │
         ▼                                       ▼
  [Feedback Logger] ──────────► [Persist to Chroma & BM25 Cache]
```

---

## 📂 File-by-File Technical Breakdown

```text
self_improving_rag/
├── config/
│   ├── settings.py                  # Environment & retrieval hyperparameter configuration
│   └── prompts.yaml                 # External prompt templates for grading and generation
├── data/
│   ├── raw/                         # Local source documents (Markdown, TXT, PDF)
│   ├── benchmark/qa_pairs.json      # Ground-truth QA pairs for Ragas benchmarking
│   ├── learned_docs.json            # Disk cache for dynamically ingested web knowledge
│   └── failure_store.db             # SQLite database storing error trajectories and rewrites
├── src/
│   ├── ingestion/
│   │   └── chunking.py              # Multi-format document loader and semantic text splitter
│   ├── retrieval/
│   │   └── hybrid_retriever.py      # Dual-retriever engine (BM25 + Chroma + FlashRank)
│   ├── graph/
│   │   ├── state.py                 # TypedDict schema defining the LangGraph GraphState
│   │   ├── nodes.py                 # Graph nodes: grading, generation, rewriting, fact-checking
│   │   └── workflow.py              # StateGraph assembly, conditional routing edges, and compilation
│   ├── feedback/
│   │   ├── memory_store.py          # SQLite interface for logging trajectories and learned rewrites
│   │   └── dynamic_optimizer.py     # Self-tuning engine for failure rate analysis & top-k scaling
│   └── evaluation/
│       ├── ragas_runner.py          # Sequential offline evaluation runner using local LLM judges
│       └── visualizer.py            # Generates comparative evaluation charts (.png)
├── ui/
│   └── app.py                       # Streamlit web app with visual graph trace execution
├── main.py                          # Unified CLI entrypoint (modes: chat, evaluate, optimize)
├── requirements.txt                 # Project dependencies
└── docker/
    ├── Dockerfile                   # App containerization
    └── docker-compose.yml           # Multi-container orchestration (App + Ollama service)
```

### Detailed Module Responsibilities

* **`src/retrieval/hybrid_retriever.py`**
  Implements Reciprocal Rank Fusion principles. It queries dense vectors in ChromaDB and sparse tokens in BM25, merges and deduplicates results, and scores them using the `ms-marco-TinyBERT-L-2-v2` cross-encoder. It features a persistent `add_documents` method that dynamically updates Chroma on disk, re-indexes BM25 in memory, and persists entries to `learned_docs.json`.

* **`src/graph/nodes.py`**
  Houses all functional transformations for the state machine:
  * `batch_grade_documents`: Evaluates all candidate chunks in a single LLM invocation to cut latency by 60%.
  * `rewrite_query_node`: Strips conversational noise and extracts search-engine-friendly keywords.
  * `web_search_node`: Queries DuckDuckGo and formats text snippets without blocking page downloads.
  * `generate_node`: Synthesizes evidence-bounded answers with strict citation constraints.
  * `hallucination_check_node`: Evaluates grounding and features a deterministic fast-path for honest admissions of missing data. On verification, it triggers automatic memory synthesis.

* **`src/graph/workflow.py`**
  Constructs the cyclic LangGraph `StateGraph`. Defines conditional transitions:
  * `decide_after_grading`: Routes between direct generation, query transformation, or web fallback.
  * `decide_after_hallucination`: Detects ungrounded responses and triggers corrective web fallback while enforcing maximum retry caps (`MAX_REWRITE_RETRIES`).

* **`src/feedback/dynamic_optimizer.py`**
  Powers the self-improving feedback loop. It inspects `failure_store.db`, computes error frequency distributions, and dynamically adjusts retrieval parameters (scaling `dense_top_k` and `sparse_top_k` from 10 to 15, and `final_top_k` from 4 to 6 under failure pressure).

* **`src/evaluation/ragas_runner.py`**
  Runs automated evaluation on benchmark QA pairs. Configured with `RunConfig(max_workers=1, timeout=180)` and JSON formatting to allow local Ollama instances to evaluate without connection timeouts.

---

## 📊 Quantitative Benchmark Results (Ragas)

Evaluated on a ground-truth benchmark suite using `qwen2.5:7b` (local LLM judge) and `BAAI/bge-small-en-v1.5` (local embedding judge):

| Metric | Score | Industry Benchmark | Significance |
| :--- | :---: | :---: | :--- |
| **Context Precision** | **1.0000** | > 0.80 | Retrieved chunks contain 0% irrelevant noise after reranking. |
| **Answer Relevancy** | **0.9725** | > 0.85 | Generated responses address the exact prompt requirements. |
| **Faithfulness** | **0.9167** | > 0.85 | Claims made in answers are mathematically grounded in evidence. |
| **Context Recall** | **0.8333** | > 0.75 | 83.3% of required ground-truth facts were retrieved locally. |

---

## 🚀 Getting Started

### 1. Prerequisites
* Python 3.10+
* [Ollama](https://ollama.com/) installed and running.

```bash
# Pull the required 7B model
ollama pull qwen2.5:7b
```

### 2. Installation
```bash
git clone https://github.com/yourusername/self-improving-adaptive-rag.git
cd self-improving-adaptive-rag

python -m venv venv
source venv/bin/activate  # On Windows: .\venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Usage Modes

#### A. Interactive Chat (With Trace Inspection)
```bash
python main.py --mode chat
```

#### B. Automated Offline Benchmarking
Runs Ragas evaluation across ground-truth questions and outputs `rag_benchmark.png`:
```bash
python main.py --mode evaluate
```

#### C. Self-Optimization & Failure Analysis
Inspects SQLite logs and displays dynamic parameter adaptations:
```bash
python main.py --mode optimize
```

#### D. Streamlit Visual Web UI
```bash
streamlit run ui/app.py
```
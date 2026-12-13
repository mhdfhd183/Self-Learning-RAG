# Self-Improving Adaptive RAG Architecture Documentation

## Hybrid Retrieval & Reranking
The retrieval pipeline uses a Hybrid Search strategy combining dense vector retrieval (ChromaDB with BAAI/bge-small-en-v1.5 embeddings) and sparse lexical retrieval (BM25Okapi). Candidates from both retrievers are merged and deduplicated.
The primary role of the Cross-Encoder (FlashRank with ms-marco-TinyBERT-L-2-v2) is to serve as a precision re-ranker that scores query-document pairs together using deep token interactions to produce the final top-k context.

## Loop Prevention and Search Routing
When retrieved local documents are deemed irrelevant by the document grader, the query is rewritten into an optimized search query. 
To prevent infinite query rewrite loops, the system enforces a maximum retry threshold via MAX_REWRITE_RETRIES (default 2). Once this threshold is exceeded, the pipeline terminates rewrite cycles and immediately routes to fallback search.

## Hallucination Checking and Self-Improvement
After answer generation, the response is evaluated against the retrieved context chunks using a structured hallucination checker. 
If a generated response fails the hallucination check:
1. The trajectory (original query, failed query, error type, and retrieved context) is logged to the failure SQLite store in the failure_traces table.
2. The pipeline triggers an adaptive retry using web fallback evidence.
3. Historical failures are later analyzed by the DynamicOptimizer to scale top-k candidate windows and prevent future retrieval bottlenecks.
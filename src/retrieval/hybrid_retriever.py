import os
import json
import numpy as np
from typing import List
from pathlib import Path
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from rank_bm25 import BM25Okapi
from flashrank import Ranker, RerankRequest
from config.settings import settings

LEARNED_CACHE_PATH = "./data/learned_docs.json"


class HybridRetriever:
    def __init__(self, documents: List[Document]):
        self.embeddings = HuggingFaceEmbeddings(model_name=settings.EMBEDDING_MODEL)

        # Load any previously learned web chunks from disk
        all_docs = list(documents)
        if os.path.exists(LEARNED_CACHE_PATH):
            try:
                with open(LEARNED_CACHE_PATH, "r", encoding="utf-8") as f:
                    cached_data = json.load(f)
                    for item in cached_data:
                        all_docs.append(Document(page_content=item["page_content"], metadata=item.get("metadata", {})))
                print(f"[Memory Init] Loaded {len(cached_data)} previously learned chunks from cache.")
            except Exception as e:
                print(f"[Memory Init Warning] Could not read learned cache: {e}")

        self.documents = all_docs

        # Vector Store (Chroma)
        self.vector_store = Chroma.from_documents(
            documents=self.documents,
            embedding=self.embeddings,
            persist_directory=settings.CHROMA_PERSIST_DIR
        )

        # BM25 Sparse Index
        self._refresh_bm25()

        # Local FlashRank Reranker
        self.reranker = Ranker(model_name="ms-marco-TinyBERT-L-2-v2", cache_dir="./data/cache")

    def _refresh_bm25(self):
        self.corpus_tokens = [doc.page_content.lower().split() for doc in self.documents]
        self.bm25 = BM25Okapi(self.corpus_tokens)

    def retrieve(self, query: str, top_k: int = settings.FINAL_TOP_K) -> List[Document]:
        dense_results = self.vector_store.similarity_search(query, k=settings.DENSE_TOP_K)

        tokenized_query = query.lower().split()
        bm25_scores = self.bm25.get_scores(tokenized_query)
        bm25_top_indices = np.argsort(bm25_scores)[::-1][:settings.SPARSE_TOP_K]
        sparse_results = [self.documents[i] for i in bm25_top_indices if bm25_scores[i] > 0]

        seen_texts = set()
        candidates = []
        for doc in dense_results + sparse_results:
            if doc.page_content not in seen_texts:
                candidates.append(doc)
                seen_texts.add(doc.page_content)

        if not candidates:
            return []

        passages = [{"id": i, "text": d.page_content, "meta": d.metadata} for i, d in enumerate(candidates)]
        rerank_req = RerankRequest(query=query, passages=passages)
        ranked = self.reranker.rerank(rerank_req)

        return [
            Document(page_content=item["text"], metadata=item["meta"])
            for item in ranked[:top_k]
        ]

    def add_documents(self, new_docs: List[Document]):
        """Persists learned chunks both in-memory and to disk."""
        if not new_docs:
            return

        self.vector_store.add_documents(new_docs)
        self.documents.extend(new_docs)
        self._refresh_bm25()

        # Persist to disk JSON cache so it survives script restarts
        os.makedirs("./data", exist_ok=True)
        cached = []
        if os.path.exists(LEARNED_CACHE_PATH):
            try:
                with open(LEARNED_CACHE_PATH, "r", encoding="utf-8") as f:
                    cached = json.load(f)
            except Exception:
                cached = []

        for d in new_docs:
            cached.append({"page_content": d.page_content, "metadata": d.metadata})

        with open(LEARNED_CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(cached, f, indent=2)

        print(f"\n[Self-Improvement] Persisted {len(new_docs)} new chunks to disk. Memory updated permanently!")
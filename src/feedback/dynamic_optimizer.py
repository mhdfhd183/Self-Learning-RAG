import sqlite3
from typing import Dict, Any
from config.settings import settings


class DynamicOptimizer:
    """
    Self-improving engine that analyzes historical query failures
    and automatically updates retrieval hyperparameters and query mappings.
    """

    def __init__(self, db_path: str = settings.SQLITE_DB_PATH):
        self.db_path = db_path

    def analyze_failure_rates(self) -> Dict[str, Any]:
        """Calculates system bottlenecks across historical sessions."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("SELECT COUNT(*) FROM failure_traces")
        total_failures = cursor.fetchone()[0]

        cursor.execute("SELECT error_type, COUNT(*) FROM failure_traces GROUP BY error_type")
        error_breakdown = dict(cursor.fetchall())
        conn.close()

        return {
            "total_logged_failures": total_failures,
            "error_breakdown": error_breakdown,
        }

    def compute_adaptive_retrieval_params(self) -> Dict[str, int]:
        """
        Dynamically adjusts retrieval parameters.
        If hallucination or zero-context rates exceed thresholds, scales up the search window.
        """
        stats = self.analyze_failure_rates()
        failures = stats["total_logged_failures"]

        # Defaults
        dense_k = settings.DENSE_TOP_K
        sparse_k = settings.SPARSE_TOP_K
        final_k = settings.FINAL_TOP_K

        # Adaptive scaling based on failure pressure
        if failures > 10:
            dense_k = min(20, dense_k + 5)
            sparse_k = min(20, sparse_k + 5)
            final_k = min(8, final_k + 2)
            print(
                f"[Self-Optimizer] High failure pressure detected ({failures}). Scaling candidate top-k to {dense_k}.")

        return {
            "dense_top_k": dense_k,
            "sparse_top_k": sparse_k,
            "final_top_k": final_k
        }

    def promote_successful_rewrite(self, original_query: str, successful_query: str):
        """Persists verified queries into fast-path memory to prevent repeated failure loops."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("""
            INSERT OR REPLACE INTO successful_rewrites (original_query, optimal_query)
            VALUES (?, ?)
        """, (original_query.strip().lower(), successful_query.strip().lower()))
        conn.commit()
        conn.close()
        print(f"[Self-Optimizer] Saved query mapping: '{original_query}' -> '{successful_query}'")
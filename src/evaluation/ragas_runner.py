import os
import json
import pandas as pd
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)
from ragas.run_config import RunConfig
from langchain_ollama import ChatOllama
from langchain_huggingface import HuggingFaceEmbeddings
from config.settings import settings


def run_ragas_evaluation(rag_app, benchmark_json_path: str):
    if not os.path.exists(benchmark_json_path):
        raise FileNotFoundError(f"Benchmark file not found at: {benchmark_json_path}")

    with open(benchmark_json_path, "r", encoding="utf-8") as f:
        qa_data = json.load(f)

    samples = []
    print(f"\n[Ragas Eval] Generating answers for {len(qa_data)} benchmark items...")

    for idx, item in enumerate(qa_data):
        print(f"  -> Processing question {idx + 1}/{len(qa_data)}: {item['question']}")

        # Complete state payload matching GraphState schema
        inputs = {
            "question": item["question"],
            "original_question": item["question"],
            "search_query": item["question"],
            "generation": "",
            "documents": [],
            "rewrite_count": 0,
            "verification_retry_count": 0,
            "needs_web_search": False,
            "is_grounded": False,
            "trace_logs": [],
        }

        output = rag_app.invoke(inputs)

        # Contexts must be a list of non-empty strings
        retrieved_contexts = output.get("documents", [])
        if not retrieved_contexts:
            retrieved_contexts = ["No evidence found."]

        samples.append({
            "question": item["question"],
            "ground_truth": item["ground_truth"],
            "answer": output.get("generation", "No answer generated."),
            "contexts": retrieved_contexts,
        })

    dataset = Dataset.from_pandas(pd.DataFrame(samples))

    print("\n[Ragas Eval] Initializing local judges (Qwen2.5:7b + BGE)...")
    judge_llm = ChatOllama(
        model=settings.OLLAMA_MODEL,
        base_url=settings.OLLAMA_BASE_URL,
        temperature=0,
        format="json"
    )
    judge_embeddings = HuggingFaceEmbeddings(model_name=settings.EMBEDDING_MODEL)

    # CRITICAL: Restrict concurrency to 1 worker so local Ollama does not time out
    local_run_config = RunConfig(
        max_workers=1,
        timeout=180,
        max_retries=2
    )

    print("[Ragas Eval] Running evaluation metrics (this evaluates sequentially to avoid timeouts)...")
    score = evaluate(
        dataset=dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=judge_llm,
        embeddings=judge_embeddings,
        run_config=local_run_config,
    )

    # Save outputs
    os.makedirs("./data", exist_ok=True)
    df_scores = score.to_pandas()
    output_csv = "./data/benchmark_results.csv"
    df_scores.to_csv(output_csv, index=False)

    print("\n--- Evaluation Complete ---")
    print(f"Results saved to: {output_csv}")
    print(df_scores.mean(numeric_only=True))

    return score
import os
import pandas as pd
import matplotlib.pyplot as plt

def generate_comparison_charts(results_csv: str = "./data/benchmark_results.csv", output_png: str = "./data/rag_benchmark.png"):
    """Reads Ragas evaluation metrics and generates comparison charts for README."""
    if not os.path.exists(results_csv):
        print("No evaluation CSV found to visualize.")
        return

    df = pd.read_csv(results_csv)
    mean_scores = df.mean(numeric_only=True)

    metrics = list(mean_scores.index)
    scores = list(mean_scores.values)

    plt.style.use("ggplot")
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(metrics, scores, color="#2563EB", height=0.55)

    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Score (0.0 to 1.0)", fontsize=11, fontweight="bold")
    ax.set_title("Ragas Evaluation: Adaptive RAG Performance", fontsize=13, fontweight="bold")

    for bar in bars:
        width = bar.get_width()
        ax.text(width + 0.02, bar.get_y() + bar.get_height()/2, f"{width:.2f}",
                ha="left", va="center", fontsize=10, fontweight="bold")

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_png), exist_ok=True)
    plt.savefig(output_png, dpi=300)
    plt.close()
    print(f"Benchmark chart exported to {output_png}")
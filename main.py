import argparse
import sys
from rich.console import Console
from rich.panel import Panel

from config.settings import settings
from src.ingestion.chunking import DocumentIngestionPipeline
from src.retrieval.hybrid_retriever import HybridRetriever
from src.graph.workflow import create_adaptive_rag_graph
from src.feedback.memory_store import init_db, check_learned_rewrite
from src.feedback.dynamic_optimizer import DynamicOptimizer
from src.evaluation.ragas_runner import run_ragas_evaluation
from src.evaluation.visualizer import generate_comparison_charts

console = Console()


def run_chat_loop(app):
    console.print(Panel.fit("[bold green]Adaptive Self-Improving RAG Ready[/bold green]\nType 'exit' to quit.",
                            border_style="green"))
    while True:
        try:
            query = console.input("[bold cyan]User Query>[/bold cyan] ").strip()
            if query.lower() in ("exit", "quit", "q"):
                break
            if not query:
                continue

            # Check learned query memory
            optimized_query = check_learned_rewrite(query)
            if optimized_query != query:
                console.print(f"[dim yellow]Memory Hit: using optimized query '{optimized_query}'[/dim yellow]")

            inputs = {
                "question": query,
                "original_question": query,
                "search_query": optimized_query,
                "generation": "",
                "documents": [],
                "rewrite_count": 0,
                "verification_retry_count": 0,
                "needs_web_search": False,
                "is_grounded": False,
                "trace_logs": [],
            }

            with console.status("[bold yellow]Executing LangGraph pipeline...[/bold yellow]"):
                state = app.invoke(inputs, config={"recursion_limit": 15})

            console.print("\n[bold magenta]Execution Steps:[/bold magenta]")
            for step in state["trace_logs"]:
                console.print(f"  [dim]• {step}[/dim]")

            console.print(Panel(state["generation"], title="Final Answer", border_style="blue"))

        except KeyboardInterrupt:
            break


def main():
    parser = argparse.ArgumentParser(description="Self-Improving Adaptive RAG System")
    parser.add_argument("--mode", choices=["chat", "ingest", "evaluate", "optimize"], default="chat")
    parser.add_argument("--docs", type=str, default="./data/raw", help="Folder containing source documents")
    parser.add_argument("--bench", type=str, default="./data/benchmark/qa_pairs.json", help="Path to QA pairs")
    args = parser.parse_args()

    # Initialize SQLite database
    init_db()

    # Load or ingest documents
    ingestor = DocumentIngestionPipeline()
    docs = ingestor.process_directory(args.docs)

    if not docs:
        console.print(
            "[yellow]No local documents found. "
            "The system will rely on web search when needed.[/yellow]"
        )
        retriever = None
    else:
        retriever = HybridRetriever(docs)

    app = create_adaptive_rag_graph(retriever)

    if args.mode == "chat":
        run_chat_loop(app)
    elif args.mode == "evaluate":
        console.print("[yellow]Running local RAGAS evaluation suite...[/yellow]")
        run_ragas_evaluation(app, args.bench)
        generate_comparison_charts()
    elif args.mode == "optimize":
        optimizer = DynamicOptimizer()
        stats = optimizer.analyze_failure_rates()
        params = optimizer.compute_adaptive_retrieval_params()
        console.print(Panel.fit(
            f"[bold]Optimization Report[/bold]\nFailures Logged: {stats['total_logged_failures']}\nBreakdown: {stats['error_breakdown']}\nTuned Parameters: {params}"))


if __name__ == "__main__":
    main()
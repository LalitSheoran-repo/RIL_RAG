"""
Runs the full evaluation suite against the 17 golden queries.

4 evaluation layers: retrieval quality, answer faithfulness, citation accuracy,
classification accuracy.

Limitations:
- Small test set (17 queries) — not statistically significant
- LLM-as-judge is approximate and may miss subtle hallucinations
- Golden sources are manually defined and may not cover all valid retrieval paths
- No human evaluation loop
- Single-run evaluation — no variance measurement across runs
"""

import json
import time
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from agents.llm import LLMClient
from agents.orchestrator import Orchestrator
from evaluation.eval_metrics import (
    citation_accuracy,
    classification_accuracy,
    faithfulness_check,
    mean_reciprocal_rank,
    retrieval_precision_at_k,
    retrieval_recall_at_k,
)
from evaluation.golden_dataset import GOLDEN_DATASET

console = Console()


def run_evaluation():
    """Run all 17 golden queries through the system and score the results."""
    console.print(Panel("Legal Contract RAG — Evaluation Suite"))
    console.print()

    with console.status("Initializing orchestrator and judge LLM..."):
        orchestrator = Orchestrator()
        judge_llm = LLMClient()

    results = []
    total = len(GOLDEN_DATASET)

    for i, entry in enumerate(GOLDEN_DATASET, start=1):
        query = entry["query"]
        console.print(f"[{i}/{total}] {query[:60]}...")

        response = orchestrator.process(query)

        is_oos = entry["expected_category"] == "OUT_OF_SCOPE"

        cls_acc = classification_accuracy(response["category"], entry["expected_category"])

        if is_oos:
            row = {
                "query": query,
                "description": entry["description"],
                "expected_category": entry["expected_category"],
                "actual_category": response["category"],
                "classification_accuracy": cls_acc,
                "precision": None,
                "recall": None,
                "mrr": None,
                "citation_accuracy": None,
                "faithfulness_score": None,
                "has_hallucination": None,
                "completeness_score": None,
            }
        else:
            prec = retrieval_precision_at_k(response["sources"], entry["expected_sources"])
            rec = retrieval_recall_at_k(response["sources"], entry["expected_sources"])
            mrr = mean_reciprocal_rank(response["sources"], entry["expected_sources"])
            cit_acc = citation_accuracy(response["answer"], response["sources"])

            faith = {"faithfulness_score": None, "has_hallucination": None, "completeness_score": None}
            context = response.get("context", "")
            if context and context != "No relevant contract excerpts were found for this query.":
                faith = faithfulness_check(response["answer"], context, judge_llm)

            row = {
                "query": query,
                "description": entry["description"],
                "expected_category": entry["expected_category"],
                "actual_category": response["category"],
                "classification_accuracy": cls_acc,
                "precision": prec,
                "recall": rec,
                "mrr": mrr,
                "citation_accuracy": cit_acc,
                "faithfulness_score": faith.get("faithfulness_score"),
                "has_hallucination": faith.get("has_hallucination"),
                "completeness_score": faith.get("completeness_score"),
            }

            console.print(
                f"  Cls: {'✓' if cls_acc else '✗'} | "
                f"Prec: {prec:.2f} | Recall: {rec:.2f} | "
                f"Faith: {faith.get('faithfulness_score', 'N/A')}"
            )

        results.append(row)
        time.sleep(1)

    # Aggregate
    retrieval_rows = [r for r in results if r["precision"] is not None]

    avg_cls = sum(r["classification_accuracy"] for r in results) / len(results)
    avg_prec = sum(r["precision"] for r in retrieval_rows) / len(retrieval_rows) if retrieval_rows else 0
    avg_rec = sum(r["recall"] for r in retrieval_rows) / len(retrieval_rows) if retrieval_rows else 0
    avg_mrr = sum(r["mrr"] for r in retrieval_rows) / len(retrieval_rows) if retrieval_rows else 0
    avg_cit = sum(r["citation_accuracy"] for r in retrieval_rows) / len(retrieval_rows) if retrieval_rows else 0

    faith_rows = [r for r in retrieval_rows if r["faithfulness_score"] is not None]
    avg_faith = sum(r["faithfulness_score"] for r in faith_rows) / len(faith_rows) if faith_rows else 0
    avg_comp = sum(r["completeness_score"] for r in faith_rows) / len(faith_rows) if faith_rows else 0
    halluc_count = sum(1 for r in faith_rows if r["has_hallucination"])
    halluc_rate = (halluc_count / len(faith_rows) * 100) if faith_rows else 0

    # Summary table
    console.print()
    summary_table = Table(title="Evaluation Summary")
    summary_table.add_column("Metric")
    summary_table.add_column("Score", justify="right")

    summary_table.add_row("Classification Accuracy", f"{avg_cls:.2f}")
    summary_table.add_row("Retrieval Precision@k", f"{avg_prec:.2f}")
    summary_table.add_row("Retrieval Recall@k", f"{avg_rec:.2f}")
    summary_table.add_row("Mean Reciprocal Rank", f"{avg_mrr:.2f}")
    summary_table.add_row("Citation Accuracy", f"{avg_cit:.2f}")
    summary_table.add_row("Faithfulness Score", f"{avg_faith:.2f}")
    summary_table.add_row("Hallucination Rate", f"{halluc_rate:.1f}%")
    summary_table.add_row("Completeness Score", f"{avg_comp:.2f}")
    console.print(summary_table)

    # Per-query table
    console.print()
    detail_table = Table(title="Per-Query Breakdown")
    detail_table.add_column("Query", max_width=40)
    detail_table.add_column("Category")
    detail_table.add_column("Prec", justify="right")
    detail_table.add_column("Recall", justify="right")
    detail_table.add_column("Faith", justify="right")

    for r in results:
        cls_mark = "✓" if r["classification_accuracy"] else "✗"
        cat_str = f"{cls_mark} {r['actual_category']}"
        prec_str = f"{r['precision']:.2f}" if r["precision"] is not None else "—"
        rec_str = f"{r['recall']:.2f}" if r["recall"] is not None else "—"
        faith_str = f"{r['faithfulness_score']:.2f}" if r["faithfulness_score"] is not None else "—"
        detail_table.add_row(r["query"][:40], cat_str, prec_str, rec_str, faith_str)

    console.print(detail_table)

    # Save results
    output_path = Path(__file__).parent / "eval_results.json"
    output = {
        "summary": {
            "classification_accuracy": round(avg_cls, 4),
            "retrieval_precision": round(avg_prec, 4),
            "retrieval_recall": round(avg_rec, 4),
            "mrr": round(avg_mrr, 4),
            "citation_accuracy": round(avg_cit, 4),
            "faithfulness_score": round(avg_faith, 4),
            "hallucination_rate": round(halluc_rate, 2),
            "completeness_score": round(avg_comp, 4),
        },
        "per_query": results,
    }
    output_path.write_text(json.dumps(output, indent=2, default=str))
    console.print(f"\nResults saved to {output_path}")


def main():
    start = time.time()
    try:
        run_evaluation()
    except Exception as e:
        console.print(f"[red]Evaluation failed: {e}[/red]")
        raise
    console.print(f"\nTotal time: {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()

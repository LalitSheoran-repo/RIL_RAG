"""
CLI entry point for the Legal Contract Analysis System.
Multi-turn interactive console: ask questions, get grounded answers with citations.
"""

from rich.console import Console
from rich.panel import Panel

from rag.vector_store import VectorStore


def display_welcome(console: Console):
    console.print(Panel(
        "Multi-Agent RAG powered by GPT-4o-mini\n"
        "\n"
        "Ask questions about:\n"
        "• NDA, Vendor Services Agreement, SLA, DPA\n"
        "• Clause analysis, risk assessment, comparisons\n"
        "\n"
        "Type 'quit' or 'exit' to end the session.",
        title="Legal Contract Analysis System",
        border_style="blue",
    ))
    console.print()


def check_vector_store(console: Console) -> bool:
    """Check if ChromaDB has ingested data. Returns False if empty."""
    store = VectorStore()
    if store.count > 0:
        return True
    console.print("[yellow]No documents found in the vector store.[/yellow]")
    console.print("[yellow]Run 'python ingest.py' first to ingest the contract documents.[/yellow]")
    return False


def display_response(response: dict, console: Console):
    """Format and display the orchestrator's response."""

    # Answer
    console.print(Panel(
        response["answer"],
        title="Answer",
        border_style="green",
    ))

    # Sources
    if response["sources"]:
        lines = []
        for src in response["sources"]:
            meta = src["metadata"]
            score = src.get("rerank_score", src.get("score", 0))
            lines.append(
                f"• {meta['doc_name']}, Section {meta['section_number']} "
                f"— {meta['section_title']} ({score:.2f})"
            )
        console.print(Panel("\n".join(lines), title="Sources", border_style="blue"))

    # Risk flags
    if response.get("risk_flags"):
        console.print(Panel(
            response["risk_flags"],
            title="Risk Assessment",
            border_style="red",
        ))

    # Debug classification
    doc = response.get("category", "")
    doc_filter = response.get("doc_filter", "None")
    reasoning = response.get("reasoning", "")
    console.print(
        f"[dim]Classification: {doc} | Doc filter: {doc_filter} | Reasoning: {reasoning}[/dim]"
    )


def main():
    console = Console()
    display_welcome(console)

    if not check_vector_store(console):
        return

    try:
        with console.status("Initializing agents..."):
            from agents.orchestrator import Orchestrator
            orchestrator = Orchestrator()
    except Exception as e:
        console.print(f"[red]Failed to initialize: {e}[/red]")
        return

    console.print("[green]System ready. Ask your questions![/green]\n")

    try:
        while True:
            query = console.input("[bold cyan]You:[/bold cyan] ").strip()

            if query.lower() in ("quit", "exit", "q"):
                console.print("\n[dim]Goodbye! Session ended.[/dim]")
                break

            if not query:
                continue

            with console.status("Analyzing contracts...", spinner="dots"):
                response = orchestrator.process(query)

            console.print()
            display_response(response, console)
            console.print()

    except KeyboardInterrupt:
        console.print("\n[dim]Session interrupted. Goodbye![/dim]")


if __name__ == "__main__":
    main()

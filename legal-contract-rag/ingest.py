"""
One-time ingestion script for the Legal Contract RAG system.
"""

import sys
import time

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from config import settings
from rag.chunker import chunk_all_documents
from rag.embedder import Embedder
from rag.vector_store import VectorStore

console = Console()


def run_ingestion(clear: bool = False) -> None:
    """Run the full ingestion pipeline: chunk -> embed -> store."""

    console.print(Panel("Legal Contract RAG — Document Ingestion"))
    console.print()

    # Step 1: Embedder
    console.print("[bold]Step 1:[/bold] Initializing embedder...")
    t = time.time()
    embedder = Embedder()
    console.print(f"  Model: {embedder.model} ({embedder.dimension}-dim)")
    console.print(f"  Loaded in {time.time() - t:.1f}s")
    console.print()

    # Step 2: Vector store
    console.print("[bold]Step 2:[/bold] Initializing vector store...")
    store = VectorStore()
    if clear:
        store.clear()
        console.print("  [yellow]Cleared existing data.[/yellow]")
    elif store.count > 0:
        console.print(f"  Store already has {store.count} chunks. Use --clear to re-ingest.")
        return
    console.print(f"  Persist dir: {settings.CHROMA_PERSIST_DIR}")
    console.print()

    # Step 3: Chunk documents
    console.print("[bold]Step 3:[/bold] Loading and chunking documents...")
    t = time.time()
    chunks = chunk_all_documents()
    chunk_time = time.time() - t

    doc_stats = {}
    for c in chunks:
        if c.doc_name not in doc_stats:
            doc_stats[c.doc_name] = {"sections": set(), "chunks": 0}
        doc_stats[c.doc_name]["sections"].add(c.section_number)
        doc_stats[c.doc_name]["chunks"] += 1

    table = Table(title="Chunking Summary")
    table.add_column("Document")
    table.add_column("Sections", justify="right")
    table.add_column("Chunks", justify="right")
    for doc_name, stats in doc_stats.items():
        table.add_row(doc_name, str(len(stats["sections"])), str(stats["chunks"]))
    table.add_section()
    table.add_row("Total", "", str(len(chunks)), style="bold")
    console.print(table)
    console.print(f"  Chunked in {chunk_time:.2f}s")
    console.print()

    # Step 4: Embed
    console.print("[bold]Step 4:[/bold] Generating embeddings...")
    t = time.time()
    texts = [c.text for c in chunks]
    embeddings = embedder.embed_texts(texts)
    console.print(f"  Embedded {len(chunks)} chunks in {time.time() - t:.1f}s")
    console.print()

    # Step 5: Store
    console.print("[bold]Step 5:[/bold] Storing in ChromaDB...")
    t = time.time()
    store.add_chunks(chunks, embeddings)
    console.print(f"  Stored {len(chunks)} chunks in {time.time() - t:.2f}s")
    console.print()

    num_docs = len(doc_stats)
    console.print(Panel(
        f"Ingestion complete! Documents: {num_docs} | Chunks: {len(chunks)} | Embedding dim: {embedder.dimension}",
        style="green",
    ))


if __name__ == "__main__":
    clear_flag = "--clear" in sys.argv
    run_ingestion(clear=clear_flag)

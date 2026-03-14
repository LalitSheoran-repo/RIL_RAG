"""
Retrieval agent: bridge between the vector store and LLM agents.

Runs two-stage retrieval:
1. Bi-encoder embedding search for top-K candidates (recall-oriented)
2. Cross-encoder reranking to narrow down to the most relevant chunks (precision-oriented)

Returns both a formatted context string (for LLM prompt injection) and raw result
dicts (for console source display).
"""

from config import settings
from prompts.templates import CONTEXT_FORMAT_TEMPLATE
from rag.reranker import Reranker
from rag.vector_store import VectorStore


class RetrievalAgent:
    """Retrieves and ranks relevant contract chunks for a given query."""

    def __init__(self):
        self.vector_store = VectorStore()
        self.reranker = Reranker() if settings.RERANKING_ENABLED else None

    def retrieve(self, query: str, doc_filter: str = None) -> dict:
        """
        Search for relevant chunks and return formatted context + raw results.

        Args:
            query: user query or reformulated query from orchestrator
            doc_filter: optional document name to restrict search (e.g. "NDA")

        Returns:
            dict with "context" (formatted string for LLM) and "results" (raw dicts)
        """
        results = self.vector_store.search(query=query, doc_filter=doc_filter)

        if not results:
            return {
                "context": "No relevant contract excerpts were found for this query.",
                "results": [],
            }

        if self.reranker is not None:
            results = self.reranker.rerank(query, results)

        return {
            "context": self._format_context(results),
            "results": results,
        }

    def _format_context(self, results: list[dict]) -> str:
        """Format result dicts into a single string for prompt injection."""
        chunks = []
        for r in results:
            meta = r["metadata"]
            chunks.append(CONTEXT_FORMAT_TEMPLATE.format(
                doc_name=meta["doc_name"],
                section_number=meta["section_number"],
                section_title=meta["section_title"],
                text=r["text"],
            ))
        return "\n\n".join(chunks)

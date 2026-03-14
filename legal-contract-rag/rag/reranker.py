"""
Cross-encoder reranker for two-stage retrieval.

Stage 1 (bi-encoder): embedding similarity retrieves top-K candidates fast,
but query and documents are encoded independently — similarity is approximate.

Stage 2 (cross-encoder): scores each (query, candidate) pair jointly, catching
semantic nuances that independent embeddings miss. E.g., "Is liability capped?"
and "limitation of liability" may score low on embedding similarity but the
cross-encoder recognizes high relevance.
"""

from config import settings


class Reranker:
    """Cross-encoder reranker that refines bi-encoder retrieval results."""

    def __init__(self, model_name: str = None):
        self.model_name = model_name or settings.RERANKER_MODEL
        self._model = None  # lazy-loaded on first use

    @property
    def model(self):
        """Lazy-load the CrossEncoder model (~100MB) only when first needed."""
        if self._model is None:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(self, query: str, results: list[dict], top_k: int = None) -> list[dict]:
        """
        Rerank retrieval results using cross-encoder relevance scores.

        The original embedding "score" is preserved; a "rerank_score" is added
        alongside it so downstream agents can see both.
        """
        if not results:
            return []

        top_k = top_k or settings.RERANK_TOP_K

        pairs = [(query, r["text"]) for r in results]
        scores = self.model.predict(pairs)

        for result, score in zip(results, scores):
            result["rerank_score"] = float(score)

        results.sort(key=lambda x: x["rerank_score"], reverse=True)
        return results[:top_k]

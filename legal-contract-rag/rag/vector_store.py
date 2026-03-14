import chromadb
from chromadb.config import Settings as ChromaSettings

from config import settings
from rag.chunker import Chunk
from rag.embedder import Embedder


class VectorStore:
    """Manages storage and retrieval of document chunks in ChromaDB."""

    def __init__(self):
        self.embedder = Embedder()
        self._client = chromadb.PersistentClient(
            path=str(settings.CHROMA_PERSIST_DIR),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=settings.CHROMA_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    @property
    def count(self) -> int:
        return self._collection.count()

    def add_chunks(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        """Add pre-embedded chunks to the collection in one batch call."""
        if not chunks:
            return

        self._collection.add(
            ids=[c.chunk_id for c in chunks],
            documents=[c.text for c in chunks],
            metadatas=[c.to_metadata() for c in chunks],
            embeddings=embeddings,
        )

    def search(self, query: str, top_k: int = None, doc_filter: str = None) -> list[dict]:
        """
        Retrieve the most relevant chunks for a natural language query.

        Args:
            query: user's question
            top_k: number of results (defaults to RETRIEVAL_TOP_K)
            doc_filter: if provided, restrict search to chunks from this document name
        """
        top_k = top_k or settings.RETRIEVAL_TOP_K

        query_embedding = self.embedder.embed_query(query)

        where_filter = {"doc_name": doc_filter} if doc_filter else None

        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        if not results["ids"] or not results["ids"][0]:
            return []

        parsed = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            score = round(1 - dist, 4)  # cosine distance -> similarity
            if score >= settings.SIMILARITY_THRESHOLD:
                parsed.append({
                    "text": doc,
                    "metadata": meta,
                    "score": score,
                    "chunk_id": meta["chunk_id"],
                })

        parsed.sort(key=lambda x: x["score"], reverse=True)
        return parsed

    def clear(self) -> None:
        """Delete and recreate the collection for fresh re-ingestion."""
        self._client.delete_collection(settings.CHROMA_COLLECTION_NAME)
        self._collection = self._client.get_or_create_collection(
            name=settings.CHROMA_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

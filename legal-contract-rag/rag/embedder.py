import openai

from config import settings


class Embedder:
    """Wrapper around OpenAI's embedding API for generating vector representations."""

    def __init__(self, model_name: str = None):
        if not settings.OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY not set. Add it to your .env file.")

        self.model = model_name or settings.EMBEDDING_MODEL
        self.client = openai.OpenAI(api_key=settings.OPENAI_API_KEY)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        try:
            response = self.client.embeddings.create(model=self.model, input=texts)
        except openai.APIError as e:
            raise RuntimeError(f"OpenAI embedding API error: {e}") from e

        sorted_data = sorted(response.data, key=lambda x: x.index)
        return [item.embedding for item in sorted_data]

    def embed_query(self, query: str) -> list[float]:
        """Embed a single query string. Called at runtime for each user question."""
        return self.embed_texts([query])[0]

    @property
    def dimension(self) -> int:
        return settings.EMBEDDING_DIMENSION

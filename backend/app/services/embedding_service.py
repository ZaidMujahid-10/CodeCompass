
from collections.abc import Sequence
from functools import lru_cache

from sentence_transformers import SentenceTransformer


DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class EmbeddingService:
    """
    Generates normalized text embeddings using Sentence Transformers.
    """

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME):
        print(f"Loading embedding model: {model_name}")

        self.model = SentenceTransformer(model_name)

        dimension = self.model.get_embedding_dimension()

        if dimension is None:
            raise RuntimeError("Could not determine embedding dimension")

        self.embedding_dimension = int(dimension)

        print(f"Embedding model loaded. Dimension: {self.embedding_dimension}")

    def embed_text(self, text: str) -> list[float]:
        """
        Generate an embedding for a single text.
        """
        return self.embed_texts([text])[0]

    def embed_texts(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
    ) -> list[list[float]]:
        """
        Generate embeddings for multiple texts in batches.
        Returns one normalized vector per input text.
        """
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero")

        if not texts:
            return []

        for index, text in enumerate(texts):
            if not isinstance(text, str) or not text.strip():
                raise ValueError(
                    f"Text at index {index} must be a non-empty string"
                )

        embeddings = self.model.encode(
            list(texts),
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        return embeddings.tolist()


@lru_cache(maxsize=1)
def get_embedding_service() -> EmbeddingService:
    """
    Return a shared embedding service instance.

    The model is loaded only once per application process.
    """
    return EmbeddingService()

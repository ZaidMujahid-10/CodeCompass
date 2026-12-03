
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any
from uuid import UUID

from qdrant_client import QdrantClient, models

from app.services.embedding_service import get_embedding_service


DEFAULT_COLLECTION_NAME = "document_chunks_v2"

DEFAULT_STORAGE_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "qdrant"
)


class VectorStore:
    """
    Manages document embeddings in a local Qdrant database.
    """

    def __init__(
        self,
        vector_size: int,
        storage_path: str | Path = DEFAULT_STORAGE_PATH,
        collection_name: str = DEFAULT_COLLECTION_NAME,
    ):
        if vector_size <= 0:
            raise ValueError("vector_size must be greater than zero")

        self.vector_size = vector_size
        self.collection_name = collection_name

        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(parents=True, exist_ok=True)

        self.client = QdrantClient(
            path=str(self.storage_path)
        )

        self._ensure_collection()

    def _ensure_collection(self) -> None:
        """
        Create the collection if it doesn't already exist.
        """

        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=self.vector_size,
                    distance=models.Distance.COSINE,
                ),
            )
            return

        collection = self.client.get_collection(self.collection_name)
        vectors_config = collection.config.params.vectors

        if (
            isinstance(vectors_config, models.VectorParams)
            and vectors_config.size != self.vector_size
        ):
            raise ValueError(
                f"Collection expects {vectors_config.size}-dimensional "
                f"vectors, but the embedding service produces "
                f"{self.vector_size}-dimensional vectors."
            )

    def upsert_chunks(
        self,
        chunks: Sequence[dict[str, Any]],
        embeddings: Sequence[Sequence[float]],
        batch_size: int = 64,
    ) -> int:
        """
        Store document chunks and their corresponding embeddings.

        Existing points with the same chunk_id are updated.
        """

        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero")

        if len(chunks) != len(embeddings):
            raise ValueError(
                "Number of chunks must match number of embeddings"
            )

        if not chunks:
            return 0

        points_batch = []
        total_upserted = 0

        for index, (chunk, embedding) in enumerate(
            zip(chunks, embeddings)
        ):
            text = chunk.get("text")
            metadata = chunk.get("metadata")

            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Invalid chunk text at index {index}")

            if not isinstance(metadata, dict):
                raise ValueError(f"Invalid metadata at index {index}")

            chunk_id = metadata.get("chunk_id")

            if not chunk_id:
                raise ValueError(
                    f"Missing chunk_id in metadata at index {index}"
                )

            try:
                point_id = str(UUID(str(chunk_id)))
            except ValueError as exc:
                raise ValueError(
                    f"Invalid UUID for chunk at index {index}"
                ) from exc

            vector = [float(value) for value in embedding]

            if len(vector) != self.vector_size:
                raise ValueError(
                    f"Expected vector dimension {self.vector_size}, "
                    f"received {len(vector)} at index {index}"
                )

            payload = {
                **metadata,
                "text": text,
                "metadata": metadata,
            }

            points_batch.append(
                models.PointStruct(
                    id=point_id,
                    vector=vector,
                    payload=payload,
                )
            )

            if len(points_batch) >= batch_size:
                self.client.upsert(
                    collection_name=self.collection_name,
                    points=points_batch,
                    wait=True,
                )

                total_upserted += len(points_batch)
                points_batch = []

        if points_batch:
            self.client.upsert(
                collection_name=self.collection_name,
                points=points_batch,
                wait=True,
            )

            total_upserted += len(points_batch)

        return total_upserted

    def search(
        self,
        query_vector: Sequence[float],
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """
        Retrieve the most similar chunks for a query embedding.
        """

        if limit <= 0:
            raise ValueError("limit must be greater than zero")

        if len(query_vector) != self.vector_size:
            raise ValueError(
                f"Expected query dimension {self.vector_size}, "
                f"received {len(query_vector)}"
            )

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=[float(value) for value in query_vector],
            limit=limit,
            with_payload=True,
        )

        results = []

        for point in response.points:
            payload = point.payload or {}

            results.append(
                {
                    "chunk_id": str(point.id),
                    "text": payload.get("text", ""),
                    "score": float(point.score),
                    "metadata": payload.get("metadata", {}),
                }
            )

        return results

    def close(self) -> None:
        self.client.close()


@lru_cache(maxsize=1)
def get_vector_store() -> VectorStore:
    """
    Return a shared Qdrant instance using the embedding model's dimension.
    """

    embedding_service = get_embedding_service()

    return VectorStore(
        vector_size=embedding_service.embedding_dimension
    )

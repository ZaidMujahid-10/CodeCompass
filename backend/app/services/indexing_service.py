
import json
from pathlib import Path
from typing import Any

from app.services.embedding_service import get_embedding_service
from app.services.vector_store import get_vector_store


DEFAULT_PROCESSED_DIR = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "processed"
)


def index_processed_documents(
    processed_dir: str | Path = DEFAULT_PROCESSED_DIR,
    embedding_batch_size: int = 32,
    upsert_batch_size: int = 64,
) -> dict[str, Any]:
    """
    Read processed JSONL files, generate embeddings,
    and store document chunks in Qdrant.
    """

    processed_dir = Path(processed_dir)

    if not processed_dir.exists():
        raise FileNotFoundError(
            f"Processed directory not found: {processed_dir}"
        )

    files = sorted(processed_dir.glob("*.jsonl"))

    if not files:
        raise ValueError(
            f"No JSONL files found in: {processed_dir}"
        )

    embedding_service = get_embedding_service()
    vector_store = get_vector_store()

    total_indexed = 0

    for file_path in files:
        print(f"\nIndexing: {file_path.name}")

        batch: list[dict[str, Any]] = []

        def process_batch() -> int:
            if not batch:
                return 0

            texts = [record["text"] for record in batch]

            embeddings = embedding_service.embed_texts(
                texts,
                batch_size=embedding_batch_size,
            )

            indexed = vector_store.upsert_chunks(
                chunks=batch,
                embeddings=embeddings,
                batch_size=upsert_batch_size,
            )

            return indexed

        with file_path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue

                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON in {file_path.name}, "
                        f"line {line_number}"
                    ) from exc

                if (
                    not isinstance(record, dict)
                    or not isinstance(record.get("text"), str)
                    or not isinstance(record.get("metadata"), dict)
                ):
                    raise ValueError(
                        f"Invalid chunk structure in "
                        f"{file_path.name}, line {line_number}"
                    )

                batch.append(record)

                if len(batch) >= embedding_batch_size:
                    indexed = process_batch()
                    total_indexed += indexed

                    print(
                        f"Indexed {indexed} chunks "
                        f"from current batch"
                    )

                    batch.clear()

        if batch:
            indexed = process_batch()
            total_indexed += indexed

            print(f"Indexed {indexed} chunks from final batch")

        print(f"Completed: {file_path.name}")

    result = {
        "files_processed": len(files),
        "chunks_indexed": total_indexed,
        "collection_name": vector_store.collection_name,
    }

    return result
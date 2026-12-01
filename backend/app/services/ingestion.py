import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from app.core.config import settings
from app.schemas.document import ChunkMetadata, ChunkRecord
from app.services.chunker import chunk_text
from app.services.document_loader import extract_document


def ensure_data_directories() -> None:
    settings.uploads_dir.mkdir(parents=True, exist_ok=True)
    settings.processed_dir.mkdir(parents=True, exist_ok=True)


def ingest_saved_document(
    saved_path: Path,
    original_filename: str,
    document_id: str,
) -> tuple[list[ChunkRecord], datetime]:
    sections = extract_document(saved_path)
    uploaded_at = datetime.now(timezone.utc)
    file_type = saved_path.suffix.lower().lstrip(".")

    records: list[ChunkRecord] = []
    global_chunk_index = 0

    for section in sections:
        section_chunks = chunk_text(
            section.text,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )

        for chunk in section_chunks:
            metadata = ChunkMetadata(
                document_id=document_id,
                chunk_id=str(uuid4()),
                filename=original_filename,
                file_type=file_type,
                chunk_index=global_chunk_index,
                page_number=section.page_number,
                char_start=chunk.char_start,
                char_end=chunk.char_end,
                uploaded_at=uploaded_at,
            )
            records.append(ChunkRecord(text=chunk.text, metadata=metadata))
            global_chunk_index += 1

    output_path = settings.processed_dir / f"{document_id}.jsonl"
    with output_path.open("w", encoding="utf-8") as output_file:
        for record in records:
            output_file.write(
                json.dumps(record.model_dump(mode="json"), ensure_ascii=False) + "\n"
            )

    manifest = {
        "document_id": document_id,
        "filename": original_filename,
        "file_type": file_type,
        "chunk_count": len(records),
        "uploaded_at": uploaded_at.isoformat(),
        "processed_file": output_path.name,
    }
    manifest_path = settings.processed_dir / f"{document_id}.manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return records, uploaded_at

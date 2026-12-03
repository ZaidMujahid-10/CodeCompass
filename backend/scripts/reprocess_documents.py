
import json

from app.core.config import settings
from app.services.document_loader import SUPPORTED_EXTENSIONS
from app.services.ingestion import ingest_saved_document


def reprocess_documents():
    """
    Regenerate document chunks using the current chunker
    implementation while preserving existing document IDs.
    """

    upload_files = sorted(
        path
        for path in settings.uploads_dir.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not upload_files:
        raise ValueError("No uploaded documents found.")

    # Validate all manifests before modifying any processed files.
    documents = []

    for upload_path in upload_files:
        document_id = upload_path.stem

        manifest_path = (
            settings.processed_dir
            / f"{document_id}.manifest.json"
        )

        if not manifest_path.exists():
            raise FileNotFoundError(
                f"Manifest not found for {upload_path.name}"
            )

        manifest = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )

        if manifest.get("document_id") != document_id:
            raise ValueError(
                f"Document ID mismatch in {manifest_path.name}"
            )

        original_filename = manifest["filename"]

        documents.append(
            (upload_path, document_id, original_filename)
        )

    print(f"Found {len(documents)} documents.\n")

    total_chunks = 0

    for index, (upload_path, document_id, original_filename) in enumerate(
        documents,
        start=1,
    ):
        print(
            f"[{index}/{len(documents)}] "
            f"Reprocessing: {original_filename}"
        )

        records, uploaded_at = ingest_saved_document(
            saved_path=upload_path,
            original_filename=original_filename,
            document_id=document_id,
        )

        chunk_count = len(records)
        total_chunks += chunk_count

        print(f"Generated chunks: {chunk_count}")
        print(f"Document ID preserved: {document_id}")
        print()

    print("=" * 50)
    print("REPROCESSING COMPLETED")
    print(f"Documents processed: {len(documents)}")
    print(f"Total chunks generated: {total_chunks}")


if __name__ == "__main__":
    reprocess_documents()
import json
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, File, HTTPException, UploadFile, status

from app.core.config import settings
from app.schemas.document import DocumentSummary, DocumentUploadResponse
from app.services.document_loader import SUPPORTED_EXTENSIONS
from app.services.ingestion import ensure_data_directories, ingest_saved_document

router = APIRouter(prefix="/documents", tags=["Documents"])


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_document(file: UploadFile = File(...)):
    ensure_data_directories()

    original_filename = Path(file.filename or "uploaded-file").name
    suffix = Path(original_filename).suffix.lower()

    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Upload a PDF, Markdown (.md), or TXT file.",
        )

    content = await file.read()
    max_bytes = settings.max_upload_size_mb * 1024 * 1024

    if not content:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")

    if len(content) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds the {settings.max_upload_size_mb} MB upload limit.",
        )

    document_id = str(uuid4())
    saved_path = settings.uploads_dir / f"{document_id}{suffix}"
    saved_path.write_bytes(content)

    try:
        records, uploaded_at = ingest_saved_document(
            saved_path=saved_path,
            original_filename=original_filename,
            document_id=document_id,
        )
    except (ValueError, UnicodeDecodeError) as exc:
        saved_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        saved_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=500,
            detail="Document processing failed. Check the backend logs.",
        ) from exc

    return DocumentUploadResponse(
        document_id=document_id,
        filename=original_filename,
        file_type=suffix.lstrip("."),
        chunk_count=len(records),
    )


@router.get("/", response_model=list[DocumentSummary])
def list_documents():
    ensure_data_directories()
    summaries: list[DocumentSummary] = []

    for manifest_path in settings.processed_dir.glob("*.manifest.json"):
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        summaries.append(DocumentSummary(**data))

    return sorted(summaries, key=lambda item: item.uploaded_at, reverse=True)

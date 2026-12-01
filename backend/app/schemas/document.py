from datetime import datetime
from pydantic import BaseModel, Field


class ChunkMetadata(BaseModel):
    document_id: str
    chunk_id: str
    filename: str
    file_type: str
    chunk_index: int
    page_number: int | None = None
    char_start: int
    char_end: int
    uploaded_at: datetime


class ChunkRecord(BaseModel):
    text: str
    metadata: ChunkMetadata


class DocumentUploadResponse(BaseModel):
    document_id: str
    filename: str
    file_type: str
    chunk_count: int
    status: str = "processed"


class DocumentSummary(BaseModel):
    document_id: str
    filename: str
    file_type: str
    chunk_count: int
    uploaded_at: datetime

import json
from uuid import uuid4

from fastapi.testclient import TestClient

from app.core.config import settings
from app.main import app


client = TestClient(app)


def prepare_document(tmp_path, monkeypatch, filename, content):
    document_id = str(uuid4())

    monkeypatch.setattr(settings, "data_dir", tmp_path)

    settings.uploads_dir.mkdir(parents=True, exist_ok=True)
    settings.processed_dir.mkdir(parents=True, exist_ok=True)

    suffix = "." + filename.rsplit(".", 1)[-1]

    uploaded_path = settings.uploads_dir / f"{document_id}{suffix}"
    uploaded_path.write_bytes(content)

    manifest_path = (
        settings.processed_dir / f"{document_id}.manifest.json"
    )

    manifest_path.write_text(
        json.dumps({"filename": filename}),
        encoding="utf-8",
    )

    return document_id


def test_open_pdf_document(tmp_path, monkeypatch):
    content = b"%PDF-1.4 test content"

    document_id = prepare_document(
        tmp_path,
        monkeypatch,
        "Sample.pdf",
        content,
    )

    response = client.get(
        f"/api/documents/{document_id}/file"
    )

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/pdf"
    assert response.headers["content-disposition"].startswith("inline")
    assert response.content == content


def test_open_markdown_document(tmp_path, monkeypatch):
    content = b"# Test document\n\nThis is a test."

    document_id = prepare_document(
        tmp_path,
        monkeypatch,
        "Sample.md",
        content,
    )

    response = client.get(
        f"/api/documents/{document_id}/file"
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert response.content == content


def test_invalid_document_id_returns_404():
    response = client.get(
        "/api/documents/not-a-valid-uuid/file"
    )

    assert response.status_code == 404


def test_missing_document_returns_404():
    document_id = str(uuid4())

    response = client.get(
        f"/api/documents/{document_id}/file"
    )

    assert response.status_code == 404
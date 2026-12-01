from pathlib import Path

import pytest

from app.services.document_loader import extract_document


def test_txt_loader(tmp_path: Path):
    file_path = tmp_path / "notes.txt"
    file_path.write_text("RabbitMQ retry handling", encoding="utf-8")

    sections = extract_document(file_path)

    assert len(sections) == 1
    assert sections[0].text == "RabbitMQ retry handling"
    assert sections[0].page_number is None


def test_unsupported_extension(tmp_path: Path):
    file_path = tmp_path / "notes.docx"
    file_path.write_text("not supported", encoding="utf-8")

    with pytest.raises(ValueError):
        extract_document(file_path)

from dataclasses import dataclass
from pathlib import Path

import pymupdf as fitz


SUPPORTED_EXTENSIONS = {".pdf", ".md", ".txt"}


@dataclass
class ExtractedSection:
    text: str
    page_number: int | None = None


def extract_document(path: Path) -> list[ExtractedSection]:
    """
    Extract text from a supported file.

    PDFs are returned page-by-page so that page references can be retained.
    Markdown and TXT files are returned as one logical section.
    """
    suffix = path.suffix.lower()

    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {suffix}")

    if suffix == ".pdf":
        sections: list[ExtractedSection] = []
        with fitz.open(path) as pdf:
            for page_index, page in enumerate(pdf):
                text = page.get_text("text").strip()
                if text:
                    sections.append(
                        ExtractedSection(text=text, page_number=page_index + 1)
                    )
        return sections

    # Markdown and TXT are UTF-8 text. utf-8-sig also handles a UTF-8 BOM.
    text = path.read_text(encoding="utf-8-sig").strip()
    return [ExtractedSection(text=text)] if text else []

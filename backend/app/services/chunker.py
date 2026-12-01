from dataclasses import dataclass


@dataclass
class TextChunk:
    text: str
    char_start: int
    char_end: int


def _choose_boundary(text: str, start: int, proposed_end: int) -> int:
    """
    Prefer ending a chunk at a paragraph or sentence boundary.
    If no useful boundary exists, use the proposed character boundary.
    """
    minimum_end = start + int((proposed_end - start) * 0.70)
    candidates = [
        text.rfind("\n\n", minimum_end, proposed_end),
        text.rfind("\n", minimum_end, proposed_end),
        text.rfind(". ", minimum_end, proposed_end),
        text.rfind(" ", minimum_end, proposed_end),
    ]
    boundary = max(candidates)

    if boundary >= minimum_end:
        # Include the delimiter where possible.
        return boundary + (2 if text[boundary:boundary + 2] in {"\n\n", ". "} else 1)

    return proposed_end


def _align_chunk_start(text: str, target: int, end: int) -> int:
    """
    Move the next chunk's starting position to a word boundary.

    If target falls inside a word, move forward to the next word.
    If no word boundary exists before the end, retain the original
    target so that long unbroken text can still be chunked.
    """
    original_target = target

    while target < end and not text[target].isspace():
        target += 1

    # No whitespace found: preserve the original position.
    if target >= end:
        return original_target

    # Skip whitespace to reach the beginning of the next word.
    while target < end and text[target].isspace():
        target += 1

    return target


def chunk_text(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[TextChunk]:
    """
    Split text into overlapping character chunks while preserving offsets.

    This is an intentionally transparent baseline chunker. Later we can
    experiment with token-aware and structure-aware chunking.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")

    text = text.strip()
    if not text:
        return []

    chunks: list[TextChunk] = []
    start = 0
    text_length = len(text)

    while start < text_length:
        proposed_end = min(start + chunk_size, text_length)
        end = proposed_end

        if proposed_end < text_length:
            end = _choose_boundary(text, start, proposed_end)

        raw_chunk = text[start:end]

        leading_trim = len(raw_chunk) - len(raw_chunk.lstrip())
        trailing_trim = len(raw_chunk.rstrip())
        chunk = raw_chunk.strip()
        if chunk:
            chunks.append(
                TextChunk(
                    text=chunk,
                    char_start=start + leading_trim,
                    char_end=start + trailing_trim,
                )
            )

        if end >= text_length:
            break

        next_start = end - chunk_overlap
        next_start = _align_chunk_start(text, next_start, text_length)
        if next_start <= start:
            next_start = end
        start = next_start

    return chunks

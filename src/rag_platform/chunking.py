"""Split source documents into deterministic, citation-ready text chunks."""

from rag_platform.schemas import DocumentChunk, SourceDocument

# These are character counts, not token counts. Keep chunks conservative for
# the embedding model; tune them later using retrieval evaluation on our corpus.
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 150
_BOUNDARY_SEPARATORS = ("\n\n", "\n", ". ", "? ", "! ", " ")


def chunk_document(
    document: SourceDocument,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[DocumentChunk]:
    """Split one source document into bounded, overlapping chunks.

    The splitter prefers paragraph, line, and sentence boundaries before
    falling back to a space or a hard character boundary. Overlap keeps a bit
    of context at retrieval boundaries. If an overlap starts inside a word,
    its start is moved back to the previous whitespace when possible.

    Each chunk gets a stable zero-based ID and carries the source citation and
    scalar metadata forward for indexing and answer attribution.

    Args:
        document: The source text produced by ingestion.
        chunk_size: Maximum chunk length in characters.
        chunk_overlap: Target amount of repeated context in characters.

    Raises:
        TypeError: If ``document`` is not a ``SourceDocument``.
        ValueError: If size or overlap settings are invalid.
    """
    if not _is_source_document(document):
        raise TypeError("document must be a SourceDocument")
    if not _is_exact_integer(chunk_size) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    if (
        not _is_exact_integer(chunk_overlap)
        or chunk_overlap < 0
        or chunk_overlap >= chunk_size
    ):
        raise ValueError("chunk_overlap must be an integer from 0 to chunk_size - 1")

    text = document.content.strip()
    chunks: list[DocumentChunk] = []
    start = 0

    while start < len(text):
        end = _find_chunk_end(text, start, chunk_size)
        chunk_text = text[start:end].strip()

        # Source metadata may already contain these keys; generated identity
        # is authoritative so re-ingestion always yields the same chunk IDs.
        metadata = dict(document.metadata)
        metadata.update(
            {
                "source": document.source,
                "document_id": document.id,
                "chunk_id": f"{document.id}:{len(chunks)}",
            }
        )
        chunks.append(
            DocumentChunk(
                document_id=document.id,
                index=len(chunks),
                content=chunk_text,
                metadata=metadata,
            )
        )

        if end == len(text):
            break
        start = _find_next_start(text, start, end, chunk_overlap)

    return chunks


def _is_exact_integer(value: object) -> bool:
    """Reject bools as well as non-integers for numeric chunk settings."""
    return type(value) is int


def _is_source_document(value: object) -> bool:
    """Keep the runtime input guard explicit while satisfying static analysis."""
    return isinstance(value, SourceDocument)


def _find_chunk_end(text: str, start: int, chunk_size: int) -> int:
    """Choose a useful boundary near the size limit without exceeding it."""
    limit = min(start + chunk_size, len(text))
    if limit == len(text):
        return limit

    # Avoid tiny fragments by accepting a natural boundary only in the latter
    # half of the target window; if none exists, split at the exact limit.
    minimum_end = start + max(1, chunk_size // 2)
    for separator in _BOUNDARY_SEPARATORS:
        separator_index = text.rfind(separator, start, limit)
        if separator_index >= start:
            candidate_end = separator_index + len(separator)
            if candidate_end >= minimum_end:
                return candidate_end
    return limit


def _find_next_start(
    text: str,
    previous_start: int,
    previous_end: int,
    chunk_overlap: int,
) -> int:
    """Move forward while retaining overlap, snapping it to a word boundary."""
    # Keep progress even when a natural boundary made the previous chunk
    # shorter than the requested overlap.
    effective_overlap = min(chunk_overlap, (previous_end - previous_start) // 2)
    target_start = previous_end - effective_overlap
    for boundary in range(target_start, previous_start, -1):
        if text[boundary - 1].isspace():
            return boundary
    return target_start
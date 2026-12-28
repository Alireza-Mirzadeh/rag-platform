"""Load source PDFs into the application's document schema."""

import hashlib
import mimetypes
from pathlib import Path

from rag_platform.config import Settings
from rag_platform.schemas import SourceDocument


def load_pdf(
    file_path: str | Path,
    settings: Settings | None = None,
) -> SourceDocument:
    """Extract a PDF into one source document using Docling.

    The document ID is a SHA-256 hash of the file bytes, so moving or renaming
    the same PDF does not give it a different identity. Docling may return
    several text chunks; ingestion joins them because splitting into our own
    stable ``DocumentChunk`` objects belongs to the later chunking module.

    Raises:
        FileNotFoundError: If the input path does not exist.
        OSError: If the PDF cannot be read.
        ValueError: If the path is not a PDF file or it has no extracted text.
        ImportError: If the Docling integration dependency is not installed.
    """
    path = Path(file_path).expanduser().resolve(strict=True)
    if not path.is_file():
        raise ValueError(f"Expected a PDF file, received: {path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file, received: {path.name}")

    document_id = _content_hash(path)
    app_settings = (
        settings if settings is not None else Settings.from_environment()
    )
    app_settings.model_cache_dir.mkdir(parents=True, exist_ok=True)
    content = _extract_text(path, app_settings.model_cache_dir)
    if not content:
        raise ValueError(f"No non-empty text could be extracted from {path.name}")

    return SourceDocument(
        id=document_id,
        content=content,
        source=str(path),
        metadata={
            "citation": path.name,
            "file_name": path.name,
            "file_type": path.suffix.lower().lstrip("."),
            "mime_type": mimetypes.guess_type(path.name)[0]
            or "application/octet-stream",
        },
    )


def _content_hash(path: Path) -> str:
    """Hash in bounded blocks so large PDFs need not fit in memory."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _extract_text(path: Path, model_cache_dir: Path) -> str:
    """Run Docling and join its non-empty parser chunks into source text."""
    try:
        from docling.datamodel.settings import settings as docling_settings
        from langchain_docling.loader import DoclingLoader
    except ImportError as exc:
        raise ImportError(
            "PDF ingestion requires the 'langchain-docling' dependency. "
            "Install project dependencies with `uv sync`."
        ) from exc

    # Import the parser only when PDF ingestion is requested; other modules can
    # then use these schemas without initializing Docling or its model stack.
    docling_settings.cache_dir = model_cache_dir
    parsed_documents = DoclingLoader(file_path=str(path)).load()
    text_parts = [
        document.page_content.strip()
        for document in parsed_documents
        if isinstance(document.page_content, str) and document.page_content.strip()
    ]
    return "\n\n".join(text_parts)

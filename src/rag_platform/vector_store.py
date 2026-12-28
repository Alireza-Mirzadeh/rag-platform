"""Persist and search document chunks with a local Chroma collection."""

from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Protocol, cast

from rag_platform.config import Settings
from rag_platform.embedding import EmbeddingModel
from rag_platform.schemas import DocumentChunk, MetadataValue, RetrievedChunk

if TYPE_CHECKING:
    from langchain_core.embeddings import Embeddings

_DOCUMENT_ID_KEY = "_rag_platform_document_id"
_CHUNK_INDEX_KEY = "_rag_platform_chunk_index"
_RESERVED_METADATA_KEYS = frozenset({_DOCUMENT_ID_KEY, _CHUNK_INDEX_KEY})


class VectorStore(Protocol):
    """Application-facing operations for storing and searching chunks."""

    def add_chunks(self, chunks: Iterable[DocumentChunk]) -> None: ...

    def search(self, query: str, *, limit: int = 4) -> list[RetrievedChunk]: ...


class _ChromaDocument(Protocol):
    @property
    def page_content(self) -> str: ...

    @property
    def metadata(self) -> Mapping[str, MetadataValue]: ...


class _ChromaBackend(Protocol):
    def add_texts(
        self,
        texts: Iterable[str],
        metadatas: list[dict[str, MetadataValue]],
        ids: list[str],
    ) -> list[str]: ...

    def similarity_search_with_relevance_scores(
        self, query: str, k: int = 4
    ) -> Sequence[tuple[_ChromaDocument, float]]: ...


class _PersistentChromaVectorStore:
    """Translate between application schemas and LangChain's Chroma adapter."""

    def __init__(self, backend: _ChromaBackend) -> None:
        self._backend = backend

    def add_chunks(self, chunks: Iterable[DocumentChunk]) -> None:
        """Insert or update chunks using their stable IDs."""
        chunk_list = list(chunks)
        if any(not isinstance(chunk, DocumentChunk) for chunk in chunk_list):
            raise TypeError("every value in chunks must be a DocumentChunk")
        if not chunk_list:
            return

        ids = [chunk.id for chunk in chunk_list]
        if len(set(ids)) != len(ids):
            raise ValueError("chunks must have unique IDs")

        metadatas: list[dict[str, MetadataValue]] = []
        for chunk in chunk_list:
            metadata = dict(chunk.metadata)
            if _RESERVED_METADATA_KEYS.intersection(metadata):
                raise ValueError(
                    "chunk metadata contains keys reserved by the vector store"
                )
            metadata[_DOCUMENT_ID_KEY] = chunk.document_id
            metadata[_CHUNK_INDEX_KEY] = chunk.index
            metadatas.append(metadata)

        self._backend.add_texts(
            texts=[chunk.content for chunk in chunk_list],
            metadatas=metadatas,
            ids=ids,
        )

    def search(self, query: str, *, limit: int = 4) -> list[RetrievedChunk]:
        """Return the most relevant chunks with their original metadata."""
        if not query.strip():
            raise ValueError("query must not be empty")
        if type(limit) is not int or limit <= 0:
            raise ValueError("limit must be a positive integer")

        results = self._backend.similarity_search_with_relevance_scores(
            query, k=limit
        )
        retrieved_chunks: list[RetrievedChunk] = []
        for document, relevance_score in results:
            metadata = dict(document.metadata)
            document_id = metadata.pop(_DOCUMENT_ID_KEY, None)
            chunk_index = metadata.pop(_CHUNK_INDEX_KEY, None)
            if not isinstance(document_id, str) or type(chunk_index) is not int:
                raise ValueError(
                    "stored Chroma result is missing valid chunk identity metadata"
                )

            chunk = DocumentChunk(
                document_id=document_id,
                index=chunk_index,
                content=document.page_content,
                metadata=metadata,
            )
            retrieved_chunks.append(
                RetrievedChunk(chunk=chunk, relevance_score=relevance_score)
            )
        return retrieved_chunks


def create_vector_store(
    settings: Settings | None = None,
    embedding_model: EmbeddingModel | None = None,
) -> VectorStore:
    """Create a persistent Chroma collection for the configured application.

    Chroma persists its collection under ``chroma_persist_dir``. Cosine
    distance is used because the configured embedding model returns
    normalized vectors.
    """
    app_settings = (
        settings if settings is not None else Settings.from_environment()
    )

    try:
        from langchain_chroma import Chroma
    except ImportError as exc:
        raise ImportError(
            "Vector storage requires 'langchain-chroma'. "
            "Install project dependencies with `uv sync`."
        ) from exc

    if embedding_model is None:
        from rag_platform.embedding import create_embedding_model

        embedding_model = create_embedding_model(app_settings)

    app_settings.chroma_persist_dir.mkdir(parents=True, exist_ok=True)
    backend = Chroma(
        collection_name=app_settings.collection_name,
        # Chroma annotates this argument with its base class; our protocol
        # guarantees the synchronous methods used by this adapter.
        embedding_function=cast("Embeddings", embedding_model),
        persist_directory=str(app_settings.chroma_persist_dir),
        collection_metadata={"hnsw:space": "cosine"},
    )
    return _PersistentChromaVectorStore(backend)
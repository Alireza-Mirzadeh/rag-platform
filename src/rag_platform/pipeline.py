"""Coordinate PDF ingestion, indexing, retrieval, and grounded generation."""

from pathlib import Path

from rag_platform.chunking import chunk_document
from rag_platform.config import Settings
from rag_platform.generation import AnswerGenerator, create_generator
from rag_platform.ingestion import load_pdf
from rag_platform.retrieval import DEFAULT_TOP_K, Retriever
from rag_platform.schemas import Answer, DocumentChunk, SourceDocument
from rag_platform.vector_store import VectorStore, create_vector_store


class RAGPipeline:
    """Run document ingestion and question answering through shared components."""

    def __init__(
        self,
        settings: Settings,
        vector_store: VectorStore,
        generator: AnswerGenerator,
        *,
        top_k: int = DEFAULT_TOP_K,
    ) -> None:
        self._settings = settings
        self._vector_store = vector_store
        self._retriever = Retriever(vector_store, top_k=top_k)
        self._generator = generator

    def ingest_pdf(self, file_path: str | Path) -> list[DocumentChunk]:
        """Parse, split, and index one PDF; return the chunks that were stored."""
        document = load_pdf(file_path, self._settings)
        return self.index_document(document)

    def index_document(self, document: SourceDocument) -> list[DocumentChunk]:
        """Split and index an already-loaded source document."""
        chunks = chunk_document(document)
        self._vector_store.add_chunks(chunks)
        return chunks

    def answer_question(self, query: str) -> Answer:
        """Retrieve relevant evidence and generate an answer with its sources."""
        evidence = self._retriever.retrieve(query)
        return self._generator.generate(query, evidence)


def create_pipeline(
    settings: Settings | None = None,
    *,
    top_k: int = DEFAULT_TOP_K,
) -> RAGPipeline:
    """Load local model and vector-store components for the complete pipeline."""
    if type(top_k) is not int or top_k <= 0:
        raise ValueError("top_k must be a positive integer")

    app_settings = settings if settings is not None else Settings.from_environment()
    vector_store = create_vector_store(app_settings)
    generator = create_generator(app_settings)
    return RAGPipeline(
        settings=app_settings,
        vector_store=vector_store,
        generator=generator,
        top_k=top_k,
    )

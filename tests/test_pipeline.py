from __future__ import annotations

import unittest
from collections.abc import Iterable, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from rag_platform.config import Settings
from rag_platform.pipeline import RAGPipeline, create_pipeline
from rag_platform.schemas import (
    Answer,
    DocumentChunk,
    RetrievedChunk,
    SourceDocument,
)


class PipelineTests(unittest.TestCase):
    class FakeVectorStore:
        def __init__(self, results: list[RetrievedChunk] | None = None) -> None:
            self.results = results or []
            self.added_chunks: list[DocumentChunk] = []
            self.search_calls: list[tuple[str, int]] = []

        def add_chunks(self, chunks: Iterable[DocumentChunk]) -> None:
            self.added_chunks.extend(chunks)

        def search(self, query: str, *, limit: int = 4) -> list[RetrievedChunk]:
            self.search_calls.append((query, limit))
            return self.results[:limit]

    class FakeGenerator:
        def __init__(self, answer: Answer) -> None:
            self.answer = answer
            self.calls: list[tuple[str, list[RetrievedChunk]]] = []

        def generate(
            self,
            query: str,
            evidence: Sequence[RetrievedChunk],
        ) -> Answer:
            self.calls.append((query, list(evidence)))
            return self.answer

    def make_settings(self, root: Path) -> Settings:
        return Settings(
            project_root=root,
            model_cache_dir=root / "model-cache",
            chroma_persist_dir=root / "chroma",
            collection_name="test-collection",
            embedding_model_name="test-embedding-model",
            generation_model_name="test-generation-model",
            device="cpu",
        )

    def make_components(
        self,
    ) -> tuple[
        Settings,
        PipelineTests.FakeVectorStore,
        PipelineTests.FakeGenerator,
        list[RetrievedChunk],
    ]:
        chunk = DocumentChunk(
            document_id="document-a",
            index=0,
            content="Evidence about retrieval.",
            metadata={"citation": "guide.pdf, p. 1"},
        )
        evidence = [RetrievedChunk(chunk=chunk, relevance_score=0.9)]
        answer = Answer(text="A grounded answer.", sources=tuple(evidence))
        temporary_directory = TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        settings = self.make_settings(Path(temporary_directory.name))
        return (
            settings,
            self.FakeVectorStore(evidence),
            self.FakeGenerator(answer),
            evidence,
        )

    # Ensure ingestion preserves chunk identity and sends the chunks to storage.
    def test_ingest_pdf_loads_chunks_and_indexes_them(self) -> None:
        settings, vector_store, generator, _ = self.make_components()
        pipeline = RAGPipeline(settings, vector_store, generator)
        source_document = SourceDocument(
            id="content-hash",
            content="Extracted text from a PDF.",
            source="/docs/guide.pdf",
            metadata={"citation": "guide.pdf"},
        )
        file_path = Path("/docs/guide.pdf")

        with patch(
            "rag_platform.pipeline.load_pdf",
            return_value=source_document,
        ) as load_pdf:
            chunks = pipeline.ingest_pdf(file_path)

        load_pdf.assert_called_once_with(file_path, settings)
        self.assertEqual(chunks, vector_store.added_chunks)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].document_id, source_document.id)
        self.assertEqual(chunks[0].metadata["citation"], "guide.pdf")

    # Allow previously loaded documents to enter the same chunking and indexing path.
    def test_index_document_reuses_the_ingested_source(self) -> None:
        settings, vector_store, generator, _ = self.make_components()
        pipeline = RAGPipeline(settings, vector_store, generator)
        source_document = SourceDocument(
            id="content-hash",
            content="Extracted text from a source document.",
            source="/docs/guide.pdf",
            metadata={"citation": "guide.pdf"},
        )

        chunks = pipeline.index_document(source_document)

        self.assertEqual(chunks, vector_store.added_chunks)
        self.assertEqual(chunks[0].document_id, source_document.id)
        self.assertEqual(chunks[0].metadata["citation"], "guide.pdf")

    # Confirm questions flow through retrieval into generation with ranked evidence.
    def test_answer_question_passes_retrieved_evidence_to_generator(self) -> None:
        settings, vector_store, generator, evidence = self.make_components()
        pipeline = RAGPipeline(settings, vector_store, generator, top_k=2)

        answer = pipeline.answer_question("What does retrieval provide?")

        self.assertIs(answer, generator.answer)
        self.assertEqual(
            vector_store.search_calls,
            [("What does retrieval provide?", 2)],
        )
        self.assertEqual(
            generator.calls,
            [("What does retrieval provide?", evidence)],
        )
        self.assertEqual(answer.sources, tuple(evidence))

    # Build the default pipeline from configured components without loading models in tests.
    def test_factory_passes_settings_to_component_factories(self) -> None:
        settings, vector_store, generator, _ = self.make_components()

        with (
            patch(
                "rag_platform.pipeline.create_vector_store",
                return_value=vector_store,
            ) as create_store,
            patch(
                "rag_platform.pipeline.create_generator",
                return_value=generator,
            ) as create_text_generator,
        ):
            pipeline = create_pipeline(settings, top_k=3)

        create_store.assert_called_once_with(settings)
        create_text_generator.assert_called_once_with(settings)
        self.assertIsInstance(pipeline, RAGPipeline)
        self.assertIs(pipeline._vector_store, vector_store)

    # Validate configuration before loading either model or opening a store.
    def test_factory_rejects_invalid_top_k_before_building_components(self) -> None:
        settings, vector_store, generator, _ = self.make_components()

        with (
            patch(
                "rag_platform.pipeline.create_vector_store",
                return_value=vector_store,
            ) as create_store,
            patch(
                "rag_platform.pipeline.create_generator",
                return_value=generator,
            ) as create_text_generator,
            self.assertRaisesRegex(ValueError, "top_k"),
        ):
            create_pipeline(settings, top_k=0)

        create_store.assert_not_called()
        create_text_generator.assert_not_called()


if __name__ == "__main__":
    unittest.main()

import sys
import unittest
from collections.abc import Iterable
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from typing import cast
from unittest.mock import patch

from rag_platform.config import Settings
from rag_platform.embedding import EmbeddingModel
from rag_platform.schemas import DocumentChunk, RetrievedChunk
from rag_platform.vector_store import (
    _CHUNK_INDEX_KEY,
    _DOCUMENT_ID_KEY,
    create_vector_store,
)


class VectorStoreTests(unittest.TestCase):
    class StubModule(ModuleType):
        Chroma: type

    class FakeEmbeddingModel:
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [[1.0, 0.0] for _ in texts]

        def embed_query(self, text: str) -> list[float]:
            return [1.0, 0.0] if "alpha" in text else [0.0, 1.0]

    class FakeChroma:
        init_kwargs: dict[str, object] | None = None
        add_call: dict[str, object] | None = None
        search_results: list[tuple[object, float]] = []
        search_query: tuple[str, int] | None = None

        def __init__(
            self,
            *,
            collection_name: str,
            embedding_function: EmbeddingModel,
            persist_directory: str,
            collection_metadata: dict[str, str],
        ) -> None:
            type(self).init_kwargs = {
                "collection_name": collection_name,
                "embedding_function": embedding_function,
                "persist_directory": persist_directory,
                "collection_metadata": collection_metadata,
            }

        def add_texts(
            self,
            texts: Iterable[str],
            metadatas: list[dict[str, object]],
            ids: list[str],
        ) -> list[str]:
            type(self).add_call = {
                "texts": list(texts),
                "metadatas": metadatas,
                "ids": ids,
            }
            return ids

        def similarity_search_with_relevance_scores(
            self, query: str, k: int = 4
        ) -> list[tuple[object, float]]:
            type(self).search_query = (query, k)
            return type(self).search_results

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

    def make_store(self, settings: Settings):
        module = self.StubModule("langchain_chroma")
        module.Chroma = self.FakeChroma
        self.FakeChroma.init_kwargs = None
        self.FakeChroma.add_call = None
        self.FakeChroma.search_results = []
        self.FakeChroma.search_query = None
        with patch.dict(sys.modules, {"langchain_chroma": module}):
            store = create_vector_store(
                settings,
                embedding_model=self.FakeEmbeddingModel(),
            )
        return store

    # Verify persistence, cosine distance, and configured embedding injection.
    def test_creates_persistent_cosine_collection(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            settings = self.make_settings(Path(temporary_directory))
            embedder = self.FakeEmbeddingModel()
            module = self.StubModule("langchain_chroma")
            module.Chroma = self.FakeChroma
            self.FakeChroma.init_kwargs = None

            with patch.dict(sys.modules, {"langchain_chroma": module}):
                create_vector_store(settings, embedding_model=embedder)

            self.assertTrue(settings.chroma_persist_dir.is_dir())
            self.assertEqual(
                self.FakeChroma.init_kwargs,
                {
                    "collection_name": settings.collection_name,
                    "embedding_function": embedder,
                    "persist_directory": str(settings.chroma_persist_dir),
                    "collection_metadata": {"hnsw:space": "cosine"},
                },
            )

    # Persist stable IDs and round-trip scalar metadata into retrieved chunks.
    def test_add_and_search_round_trip_chunk_data(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            store = self.make_store(self.make_settings(Path(temporary_directory)))
            chunk = DocumentChunk(
                document_id="document-abc",
                index=2,
                content="Evidence about retrieval.",
                metadata={"citation": "guide.pdf, p. 2", "source": "guide.pdf"},
            )

            store.add_chunks([chunk])

            self.assertEqual(
                self.FakeChroma.add_call,
                {
                    "texts": ["Evidence about retrieval."],
                    "metadatas": [
                        {
                            "citation": "guide.pdf, p. 2",
                            "source": "guide.pdf",
                            _DOCUMENT_ID_KEY: "document-abc",
                            _CHUNK_INDEX_KEY: 2,
                        }
                    ],
                    "ids": ["document-abc:2"],
                },
            )

            self.FakeChroma.search_results = [
                (
                    SimpleNamespace(
                        page_content="Evidence about retrieval.",
                        metadata={
                            "citation": "guide.pdf, p. 2",
                            "source": "guide.pdf",
                            _DOCUMENT_ID_KEY: "document-abc",
                            _CHUNK_INDEX_KEY: 2,
                        },
                    ),
                    0.87,
                )
            ]
            results = store.search("What is relevant?", limit=3)

            self.assertEqual(self.FakeChroma.search_query, ("What is relevant?", 3))
            self.assertEqual(
                results,
                [
                    RetrievedChunk(
                        chunk=chunk,
                        relevance_score=0.87,
                    )
                ],
            )

    # Reject invalid input instead of silently overwriting chunk identity.
    def test_rejects_duplicate_and_reserved_metadata(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            store = self.make_store(self.make_settings(Path(temporary_directory)))
            chunk = DocumentChunk(
                document_id="document-abc",
                index=0,
                content="Evidence.",
            )

            with self.assertRaisesRegex(ValueError, "unique IDs"):
                store.add_chunks([chunk, chunk])

            reserved_chunk = DocumentChunk(
                document_id="document-abc",
                index=1,
                content="Evidence.",
                metadata={_DOCUMENT_ID_KEY: "other-document"},
            )
            with self.assertRaisesRegex(ValueError, "reserved"):
                store.add_chunks([reserved_chunk])

            self.assertIsNone(self.FakeChroma.add_call)

    # Validate query inputs and preserve the no-op behavior for an empty batch.
    def test_validates_search_and_empty_add(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            store = self.make_store(self.make_settings(Path(temporary_directory)))

            store.add_chunks([])
            self.assertIsNone(self.FakeChroma.add_call)

            with self.assertRaisesRegex(ValueError, "query"):
                store.search("  ")
            with self.assertRaisesRegex(ValueError, "limit"):
                store.search("query", limit=0)
            with self.assertRaisesRegex(ValueError, "limit"):
                store.search("query", limit=cast(int, True))
            self.assertIsNone(self.FakeChroma.search_query)


if __name__ == "__main__":
    unittest.main()

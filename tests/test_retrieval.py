import unittest
from collections.abc import Iterable
from typing import cast

from rag_platform.schemas import DocumentChunk, RetrievedChunk
from rag_platform.retrieval import DEFAULT_TOP_K, Retriever


class RetrievalTests(unittest.TestCase):
    class FakeVectorStore:
        def __init__(self, results: list[RetrievedChunk] | None = None) -> None:
            self.results = results or []
            self.search_calls: list[tuple[str, int]] = []

        def add_chunks(self, chunks: Iterable[DocumentChunk]) -> None:
            raise AssertionError(
                f"Retrieval must not write chunks: {len(tuple(chunks))} received."
            )

        def search(self, query: str, *, limit: int = 4) -> list[RetrievedChunk]:
            self.search_calls.append((query, limit))
            return self.results

    # Keep vector-store ranking and evidence unchanged at the retrieval boundary.
    def test_retrieves_with_configured_limit_and_preserves_results(self) -> None:
        expected = [
            RetrievedChunk(
                chunk=DocumentChunk(
                    document_id="document-a",
                    index=0,
                    content="Relevant evidence.",
                    metadata={"citation": "guide.pdf, p. 1"},
                ),
                relevance_score=0.93,
            ),
            RetrievedChunk(
                chunk=DocumentChunk(
                    document_id="document-b",
                    index=1,
                    content="Additional evidence.",
                    metadata={"citation": "notes.txt"},
                ),
                relevance_score=0.71,
            ),
        ]
        vector_store = self.FakeVectorStore(expected)
        retriever = Retriever(vector_store, top_k=2)

        results = retriever.retrieve("  How is evidence ranked?  ")

        self.assertIs(results, expected)
        self.assertEqual(
            vector_store.search_calls,
            [("  How is evidence ranked?  ", 2)],
        )

    # Reject invalid limits and blank queries before querying the vector store.
    def test_validates_top_k_and_query(self) -> None:
        vector_store = self.FakeVectorStore()

        self.assertEqual(DEFAULT_TOP_K, 4)
        with self.assertRaisesRegex(ValueError, "top_k"):
            Retriever(vector_store, top_k=0)
        with self.assertRaisesRegex(ValueError, "top_k"):
            Retriever(vector_store, top_k=cast(int, True))

        retriever = Retriever(vector_store)
        with self.assertRaisesRegex(ValueError, "query"):
            retriever.retrieve(" \t ")
        self.assertEqual(vector_store.search_calls, [])


if __name__ == "__main__":
    unittest.main()

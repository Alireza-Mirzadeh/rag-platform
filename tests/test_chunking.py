import unittest
from typing import cast

from rag_platform.chunking import chunk_document
from rag_platform.schemas import SourceDocument


class ChunkingTests(unittest.TestCase):
    # Verify size limits, useful overlap, stable IDs, and carried citation metadata.
    def test_chunks_long_text_with_overlap_and_source_metadata(self) -> None:
        words = [f"word{index}" for index in range(20)]
        document = SourceDocument(
            id="content-hash",
            content=" ".join(words),
            source="/docs/guide.pdf",
            metadata={"citation": "guide.pdf, p. 1"},
        )

        chunks = chunk_document(document, chunk_size=30, chunk_overlap=8)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk.content) <= 30 for chunk in chunks))
        self.assertEqual(
            [chunk.id for chunk in chunks],
            [f"content-hash:{index}" for index in range(len(chunks))],
        )
        self.assertEqual(
            [chunk.metadata["chunk_id"] for chunk in chunks],
            [chunk.id for chunk in chunks],
        )
        self.assertTrue(
            all(chunk.metadata["document_id"] == document.id for chunk in chunks)
        )
        self.assertTrue(
            all(chunk.metadata["source"] == document.source for chunk in chunks)
        )
        self.assertTrue(
            all(chunk.metadata["citation"] == "guide.pdf, p. 1" for chunk in chunks)
        )

        # Every input word must survive splitting, and overlap repeats context.
        output_words = {
            word for chunk in chunks for word in chunk.content.split()
        }
        self.assertEqual(output_words, set(words))
        self.assertTrue(
            any(
                word in chunks[index + 1].content.split()
                for index, chunk in enumerate(chunks[:-1])
                for word in chunk.content.split()
            )
        )

    # Short documents should remain one unchanged chunk with zero-based identity.
    def test_short_document_becomes_one_chunk(self) -> None:
        document = SourceDocument(
            id="short-document",
            content="  A short paragraph.  ",
            source="notes.txt",
        )

        chunks = chunk_document(document, chunk_size=100, chunk_overlap=10)

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].content, "A short paragraph.")
        self.assertEqual(chunks[0].index, 0)
        self.assertEqual(chunks[0].id, "short-document:0")

    # Prefer a paragraph boundary when it fits near the requested chunk limit.
    def test_prefers_paragraph_boundaries(self) -> None:
        document = SourceDocument(
            id="paragraphs",
            content="alpha beta gamma delta\n\nzeta eta theta iota",
            source="notes.txt",
        )

        chunks = chunk_document(document, chunk_size=25, chunk_overlap=0)

        self.assertEqual(chunks[0].content, "alpha beta gamma delta")
        self.assertTrue(chunks[1].content.startswith("zeta"))

    # Long unbroken strings still split at the hard limit and keep exact overlap.
    def test_splits_text_without_natural_boundaries(self) -> None:
        document = SourceDocument(
            id="unbroken",
            content="abcdefghijklmnopqrstuvwxyz",
            source="notes.txt",
        )

        chunks = chunk_document(document, chunk_size=10, chunk_overlap=2)

        self.assertEqual(
            [chunk.content for chunk in chunks],
            ["abcdefghij", "ijklmnopqr", "qrstuvwxyz"],
        )

    # Reject invalid values early rather than silently changing chunk behavior.
    def test_rejects_invalid_size_and_overlap(self) -> None:
        document = SourceDocument(
            id="document",
            content="Some text.",
            source="notes.txt",
        )

        with self.assertRaisesRegex(ValueError, "chunk_size"):
            chunk_document(document, chunk_size=0)
        with self.assertRaisesRegex(ValueError, "chunk_size"):
            chunk_document(document, chunk_size=True)
        with self.assertRaisesRegex(ValueError, "chunk_size"):
            # Cast intentionally lets invalid runtime values past the type checker.
            chunk_document(document, chunk_size=cast(int, 10.5))
        with self.assertRaisesRegex(ValueError, "chunk_overlap"):
            chunk_document(document, chunk_size=10, chunk_overlap=10)
        with self.assertRaisesRegex(ValueError, "chunk_overlap"):
            chunk_document(document, chunk_size=10, chunk_overlap=-1)
        with self.assertRaisesRegex(ValueError, "chunk_overlap"):
            chunk_document(document, chunk_size=10, chunk_overlap=cast(int, 1.5))

    # Reject objects outside the public source-document contract.
    def test_rejects_non_source_document_input(self) -> None:
        with self.assertRaisesRegex(TypeError, "SourceDocument"):
            chunk_document(cast(SourceDocument, object()))


if __name__ == "__main__":
    unittest.main()

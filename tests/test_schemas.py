import unittest
from collections.abc import Mapping, MutableMapping
from typing import cast

from rag_platform.schemas import (
    Answer,
    DocumentChunk,
    MetadataValue,
    RetrievedChunk,
    SourceDocument,
)


class SchemaTests(unittest.TestCase):
    # Check chunk IDs stay predictable and metadata cannot change after creation.
    def test_document_and_chunk_copy_metadata_and_make_ids_stable(self) -> None:
        metadata = {"citation": "guide.pdf, p. 2"}
        document = SourceDocument(
            id="document-abc",
            content="Some source text.",
            source="guide.pdf",
            metadata=metadata,
        )
        chunk = DocumentChunk(
            document_id=document.id,
            index=0,
            content=document.content,
            metadata=document.metadata,
        )

        metadata["citation"] = "changed after construction"
        self.assertEqual(chunk.id, "document-abc:0")
        self.assertEqual(chunk.metadata["citation"], "guide.pdf, p. 2")
        with self.assertRaises(TypeError):
            # This cast intentionally tries a forbidden write to read-only metadata.
            cast(MutableMapping[str, MetadataValue], chunk.metadata)[
                "citation"
            ] = "cannot mutate schema metadata"

    # Reject invalid chunk positions and metadata Chroma cannot store.
    def test_chunk_rejects_invalid_index_and_non_scalar_metadata(self) -> None:
        with self.assertRaises(ValueError):
            DocumentChunk(document_id="document-abc", index=-1, content="text")
        # The cast lets this test pass invalid runtime data past the static type hint.
        invalid_metadata = cast(
            Mapping[str, MetadataValue],
            {"labels": ["not", "a", "Chroma scalar"]},
        )
        with self.assertRaises(TypeError):
            DocumentChunk(
                document_id="document-abc",
                index=0,
                content="text",
                metadata=invalid_metadata,
            )

    # Ensure the answer schema keeps the retrieved evidence alongside its text.
    def test_answer_carries_retrieved_evidence(self) -> None:
        chunk = DocumentChunk(
            document_id="document-abc",
            index=0,
            content="Evidence text.",
            metadata={"citation": "guide.pdf, p. 2"},
        )
        source = RetrievedChunk(chunk=chunk, relevance_score=0.8)
        answer = Answer(text="A grounded response.", sources=(source,))

        self.assertEqual(answer.sources, (source,))
        self.assertEqual(source.relevance_score, 0.8)


if __name__ == "__main__":
    unittest.main()

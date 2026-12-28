import hashlib
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from rag_platform.config import Settings
from rag_platform.ingestion import load_pdf


class IngestionTests(unittest.TestCase):
    class StubModule(ModuleType):
        # Type declarations let Pylance understand the fake third-party modules.
        settings: object
        DoclingLoader: type

    def make_settings(self, root: Path) -> Settings:
        # Use the real settings type with an isolated cache for each test.
        return Settings(
            project_root=root,
            model_cache_dir=root / "model-cache",
            chroma_persist_dir=root / "chroma",
            collection_name="test-collection",
            embedding_model_name="test-embedding-model",
            generation_model_name="test-generation-model",
            device="cpu",
        )

    def fake_docling_modules(
        self, parser_documents: list[SimpleNamespace]
    ) -> tuple[dict[str, ModuleType], SimpleNamespace, type]:
        # Stub the optional parser imports so unit tests never load Docling models.
        docling_module = ModuleType("docling")
        docling_datamodel_module = ModuleType("docling.datamodel")
        docling_settings_module = self.StubModule("docling.datamodel.settings")
        docling_settings = SimpleNamespace(cache_dir=None)
        docling_settings_module.settings = docling_settings

        langchain_docling_module = ModuleType("langchain_docling")
        loader_module = self.StubModule("langchain_docling.loader")

        class FakeDoclingLoader:
            last_file_path: str | None = None

            def __init__(self, file_path: str) -> None:
                type(self).last_file_path = file_path

            def load(self) -> list[SimpleNamespace]:
                # Behave like Docling's loader while avoiding real model work.
                return parser_documents

        loader_module.DoclingLoader = FakeDoclingLoader
        modules = {
            "docling": docling_module,
            "docling.datamodel": docling_datamodel_module,
            "docling.datamodel.settings": docling_settings_module,
            "langchain_docling": langchain_docling_module,
            "langchain_docling.loader": loader_module,
        }
        return modules, docling_settings, FakeDoclingLoader

    # Check extracted text, stable content-based identity, provenance, and cache setup.
    def test_load_pdf_builds_source_document_from_non_empty_parser_chunks(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            pdf_path = root / "guide.pdf"
            pdf_bytes = b"%PDF-1.7 test document"
            pdf_path.write_bytes(pdf_bytes)
            settings = self.make_settings(root)
            parser_documents = [
                SimpleNamespace(page_content=" first section \n"),
                SimpleNamespace(page_content=" \n "),
                SimpleNamespace(page_content="second section"),
            ]
            modules, docling_settings, fake_loader = self.fake_docling_modules(
                parser_documents
            )

            # Patch imports only during this call, then restore Python's modules.
            with patch.dict(sys.modules, modules):
                result = load_pdf(pdf_path, settings)

            # The file hash gives a stable ID; blank parser chunks are omitted.
            self.assertEqual(result.content, "first section\n\nsecond section")
            self.assertEqual(result.id, hashlib.sha256(pdf_bytes).hexdigest())
            self.assertEqual(result.source, str(pdf_path.resolve()))
            # Citation and file metadata are carried forward for later answers.
            self.assertEqual(result.metadata["citation"], "guide.pdf")
            self.assertEqual(result.metadata["file_type"], "pdf")
            self.assertEqual(result.metadata["mime_type"], "application/pdf")
            # Docling must use the configured cache and the resolved input path.
            self.assertEqual(docling_settings.cache_dir, settings.model_cache_dir)
            self.assertTrue(settings.model_cache_dir.is_dir())
            self.assertEqual(fake_loader.last_file_path, str(pdf_path.resolve()))

    # Fail early for missing paths and files with extensions this PDF loader does not support.
    def test_load_pdf_rejects_missing_and_non_pdf_paths(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            settings = self.make_settings(root)

            # Missing inputs fail before the parser is imported or called.
            with self.assertRaises(FileNotFoundError):
                load_pdf(root / "missing.pdf", settings)

            text_path = root / "notes.txt"
            text_path.write_text("not a PDF")
            # This loader accepts PDFs only; other formats need their own policy.
            with self.assertRaisesRegex(ValueError, "Expected a .pdf file"):
                load_pdf(text_path, settings)

    # Do not let empty parser output silently become a valid, indexable document.
    def test_load_pdf_rejects_empty_extracted_text(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            pdf_path = root / "empty.pdf"
            pdf_path.write_bytes(b"%PDF-1.7 empty")
            settings = self.make_settings(root)
            modules, _, _ = self.fake_docling_modules(
                [SimpleNamespace(page_content=" \n\t")]
            )

            with patch.dict(sys.modules, modules), self.assertRaisesRegex(
                ValueError, "No non-empty text could be extracted"
            ):
                load_pdf(pdf_path, settings)


if __name__ == "__main__":
    unittest.main()

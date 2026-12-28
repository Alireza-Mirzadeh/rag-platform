import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from unittest.mock import patch

from rag_platform.config import Settings
from rag_platform.embedding import create_embedding_model


class EmbeddingTests(unittest.TestCase):
    class StubModule(ModuleType):
        HuggingFaceEmbeddings: type

    class FakeHuggingFaceEmbeddings:
        init_kwargs: dict[str, object] | None = None

        def __init__(
            self,
            *,
            model_name: str,
            cache_folder: str,
            encode_kwargs: dict[str, bool],
        ) -> None:
            type(self).init_kwargs = {
                "model_name": model_name,
                "cache_folder": cache_folder,
                "encode_kwargs": encode_kwargs,
            }

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [[float(len(text)), 1.0] for text in texts]

        def embed_query(self, text: str) -> list[float]:
            return [float(len(text)), 1.0]

    def make_settings(self, root: Path) -> Settings:
        return Settings(
            project_root=root,
            model_cache_dir=root / "model-cache",
            chroma_persist_dir=root / "chroma",
            collection_name="test-collection",
            embedding_model_name="BAAI/bge-base-en-v1.5",
            generation_model_name="test-generation-model",
            device="cpu",
        )

    # Verify notebook model/cache/normalization choices without loading weights.
    def test_builds_local_embedding_adapter_with_expected_configuration(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            settings = self.make_settings(root)
            module = self.StubModule("langchain_huggingface")
            module.HuggingFaceEmbeddings = self.FakeHuggingFaceEmbeddings

            with patch.dict(sys.modules, {"langchain_huggingface": module}):
                embedder = create_embedding_model(settings)

            self.assertEqual(
                self.FakeHuggingFaceEmbeddings.init_kwargs,
                {
                    "model_name": settings.embedding_model_name,
                    "cache_folder": str(settings.model_cache_dir),
                    "encode_kwargs": {"normalize_embeddings": True},
                },
            )
            self.assertTrue(settings.model_cache_dir.is_dir())
            self.assertEqual(embedder.embed_documents(["first", "second"]), [
                [5.0, 1.0],
                [6.0, 1.0],
            ])
            self.assertEqual(embedder.embed_query("query"), [5.0, 1.0])

    # Give a clear setup error if the optional adapter is missing from an environment.
    def test_reports_missing_langchain_huggingface_dependency(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            settings = self.make_settings(Path(temporary_directory))
            with patch.dict(sys.modules, {"langchain_huggingface": None}), self.assertRaisesRegex(
                ImportError, "langchain-huggingface"
            ):
                create_embedding_model(settings)


if __name__ == "__main__":
    unittest.main()

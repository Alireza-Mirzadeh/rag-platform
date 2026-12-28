"""Create the local embedding model used by retrieval and vector storage."""

from typing import Protocol

from rag_platform.config import Settings


class EmbeddingModel(Protocol):
    """Interface for encoding document content and search queries."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def create_embedding_model(
    settings: Settings | None = None,
) -> EmbeddingModel:
    """Create the configured local embedding model.

    The Hugging Face model uses the configured local cache and normalized
    vectors for consistent cosine-similarity calculations. Model weights are
    loaded when this factory is called and may be downloaded if not cached.
    """
    app_settings = (
        settings if settings is not None else Settings.from_environment()
    )
    app_settings.model_cache_dir.mkdir(parents=True, exist_ok=True)

    # Defer model dependencies until the embedding model is requested.
    try:
        from langchain_huggingface import HuggingFaceEmbeddings
    except ImportError as exc:
        raise ImportError(
            "Embedding support requires 'langchain-huggingface'. "
            "Install project dependencies with `uv sync`."
        ) from exc

    return HuggingFaceEmbeddings(
        model_name=app_settings.embedding_model_name,
        cache_folder=str(app_settings.model_cache_dir),
        encode_kwargs={"normalize_embeddings": True},
    )

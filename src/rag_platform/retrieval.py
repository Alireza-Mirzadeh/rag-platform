"""Retrieve ranked evidence from the configured vector store."""

from rag_platform.schemas import RetrievedChunk
from rag_platform.vector_store import VectorStore

DEFAULT_TOP_K = 4


class Retriever:
    """Apply the retrieval limit and expose ranked chunks to the pipeline."""

    def __init__(
        self,
        vector_store: VectorStore,
        *,
        top_k: int = DEFAULT_TOP_K,
    ) -> None:
        if type(top_k) is not int or top_k <= 0:
            raise ValueError("top_k must be a positive integer")
        self._vector_store = vector_store
        self._top_k = top_k

    def retrieve(self, query: str) -> list[RetrievedChunk]:
        """Return up to ``top_k`` relevant chunks for a non-empty query."""
        if not query.strip():
            raise ValueError("query must not be empty")
        return self._vector_store.search(query, limit=self._top_k)
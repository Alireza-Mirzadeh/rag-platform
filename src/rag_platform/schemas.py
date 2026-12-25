"""Library-independent data contracts shared by the RAG modules.

These are plain Python dataclasses rather than LangChain objects. That keeps
our application logic understandable and testable without loading model or
vector-store libraries.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from math import isfinite
from types import MappingProxyType

type MetadataValue = str | int | float | bool


def _non_empty_text(field_name: str, value: str) -> None:
    """Reject missing text at the boundary where a data object is created."""
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a string")
    if not value.strip():
        raise ValueError(f"{field_name} must not be empty")


def _immutable_metadata(
    metadata: Mapping[str, MetadataValue],
) -> Mapping[str, MetadataValue]:
    """Copy metadata and expose it as read-only, with Chroma-safe value types.

    Chroma accepts scalar metadata values, not nested dictionaries or lists.
    Copying also prevents a caller from mutating a schema after it was created.
    """
    if not isinstance(metadata, Mapping):
        raise TypeError("metadata must be a mapping")

    copied_metadata = dict(metadata)
    for key, value in copied_metadata.items():
        _non_empty_text("metadata key", key)
        if type(value) not in (str, int, float, bool):
            raise TypeError(
                f"metadata value for {key!r} must be a string, integer, "
                "float, or boolean"
            )
        if isinstance(value, float) and not isfinite(value):
            raise ValueError(f"metadata value for {key!r} must be finite")

    return MappingProxyType(copied_metadata)


@dataclass(frozen=True, slots=True)
class SourceDocument:
    """One original input document, before it is split into searchable chunks.

    ``id`` identifies the source document; ``source`` tells us where it came
    from (for example, a file path). ``metadata`` carries optional provenance
    such as a title or file type.
    """

    id: str
    content: str
    source: str
    metadata: Mapping[str, MetadataValue] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _non_empty_text("id", self.id)
        _non_empty_text("content", self.content)
        _non_empty_text("source", self.source)
        object.__setattr__(self, "metadata", _immutable_metadata(self.metadata))


@dataclass(frozen=True, slots=True)
class DocumentChunk:
    """A searchable piece of a source document produced by the chunker.

    The stable chunk ID follows the notebook's ``<document_id>:<index>``
    convention. The index starts at zero, so IDs are predictable across runs.
    """

    document_id: str
    index: int
    content: str
    metadata: Mapping[str, MetadataValue] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _non_empty_text("document_id", self.document_id)
        _non_empty_text("content", self.content)
        if type(self.index) is not int or self.index < 0:
            raise ValueError("index must be a non-negative integer")
        object.__setattr__(self, "metadata", _immutable_metadata(self.metadata))

    @property
    def id(self) -> str:
        """Return the stable vector-store ID derived from source and position."""
        return f"{self.document_id}:{self.index}"


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """A chunk plus the relevance score returned by the retrieval step."""

    chunk: DocumentChunk
    relevance_score: float

    def __post_init__(self) -> None:
        if not isinstance(self.chunk, DocumentChunk):
            raise TypeError("chunk must be a DocumentChunk")
        if isinstance(self.relevance_score, bool) or not isinstance(
            self.relevance_score, (int, float)
        ):
            raise TypeError("relevance_score must be a number")
        if not isfinite(self.relevance_score):
            raise ValueError("relevance_score must be finite")
        object.__setattr__(self, "relevance_score", float(self.relevance_score))


@dataclass(frozen=True, slots=True)
class Answer:
    """The generated response together with the evidence retrieved for it.

    ``sources`` records the retrieved evidence so a caller can show where an
    answer came from instead of returning generated text alone.
    """

    text: str
    sources: tuple[RetrievedChunk, ...] = ()

    def __post_init__(self) -> None:
        _non_empty_text("text", self.text)
        if not isinstance(self.sources, tuple):
            raise TypeError("sources must be a tuple of RetrievedChunk values")
        if any(not isinstance(source, RetrievedChunk) for source in self.sources):
            raise TypeError("every source must be a RetrievedChunk")

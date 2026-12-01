"""Copy Me grounded RAG core."""

from .config import Settings
from .knowledge import Entry, load_entries
from .retrieval import HybridIndex, SearchResult
from .answering import build_messages, fallback_text, make_client, rewrite_query, stream_answer

__all__ = [
    "Settings",
    "Entry",
    "load_entries",
    "HybridIndex",
    "SearchResult",
    "build_messages",
    "fallback_text",
    "make_client",
    "rewrite_query",
    "stream_answer",
]

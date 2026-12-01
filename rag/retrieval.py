from __future__ import annotations

import os
import re
from dataclasses import dataclass

import numpy as np

from .config import Settings
from .knowledge import Entry


def _tokenize(text: str) -> list[str]:
    text = text.lower()
    latin = re.findall(r"[a-z0-9][a-z0-9.+#_-]*", text)
    try:
        import jieba

        chinese = [token for token in jieba.lcut(text) if re.search(r"[一-鿿]", token)]
    except ImportError:
        chars = re.findall(r"[一-鿿]", text)
        # Character unigrams + bigrams are a solid fallback when jieba is missing.
        chinese = chars + ["".join(pair) for pair in zip(chars, chars[1:])]
    tokens = [token for token in latin + chinese if token.strip()]
    return tokens or [text.strip()] if text.strip() else []


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


class Embedder:
    """Thin wrapper around supported embedding backends.

    Default: fastembed + BAAI/bge-small-zh-v1.5 (ONNX, no torch, good for free
    Streamlit Community Cloud instances).
    Alternatives: sentence-transformers (local) or any OpenAI-compatible
    /embeddings endpoint.
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        self._kind: str | None = None
        self._model = None
        self._client = None

    def _ensure(self) -> None:
        if self._kind:
            return
        backend = self.settings.embedding_backend
        if backend == "fastembed":
            from fastembed import TextEmbedding

            cache_dir = os.getenv("FASTEMBED_CACHE_DIR") or None
            try:
                self._model = TextEmbedding(
                    model_name=self.settings.embedding_model, cache_dir=cache_dir
                )
            except TypeError:
                self._model = TextEmbedding(model_name=self.settings.embedding_model)
            self._kind = "fastembed"
        elif backend in ("sentence-transformers", "sentence_transformers", "st"):
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.settings.embedding_model)
            self._kind = "st"
        elif backend == "openai":
            from openai import OpenAI

            self._client = OpenAI(
                base_url=self.settings.embedding_base_url or self.settings.llm_base_url,
                api_key=self.settings.embedding_api_key or self.settings.llm_api_key,
                timeout=60.0,
            )
            self._kind = "openai"
        else:
            raise ValueError(
                f"Unsupported EMBEDDING_BACKEND={backend!r}. "
                "Use fastembed, sentence-transformers or openai."
            )

    def _fastembed(self, texts: list[str], query: bool) -> np.ndarray:
        method = getattr(self._model, "query_embed" if query else "passage_embed", None)
        if callable(method):
            vectors = list(method(texts))
        else:
            vectors = list(self._model.embed(texts))
        return np.asarray(vectors, dtype=np.float32)

    def _openai_embed(self, texts: list[str]) -> np.ndarray:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), 64):
            batch = texts[start : start + 64]
            response = self._client.embeddings.create(
                model=self.settings.embedding_model,
                input=batch,
            )
            vectors.extend([item.embedding for item in response.data])
        return np.asarray(vectors, dtype=np.float32)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        self._ensure()
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        if self._kind == "fastembed":
            vectors = self._fastembed(texts, query=False)
        elif self._kind == "st":
            vectors = np.asarray(
                self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False),
                dtype=np.float32,
            )
        else:
            vectors = self._openai_embed(texts)
        return _l2_normalize(vectors)

    def embed_query(self, text: str) -> np.ndarray:
        self._ensure()
        if self._kind == "fastembed":
            vectors = self._fastembed([text], query=True)
        elif self._kind == "st":
            vectors = np.asarray(
                self._model.encode([text], normalize_embeddings=True, show_progress_bar=False),
                dtype=np.float32,
            )
        else:
            vectors = self._openai_embed([text])
        return _l2_normalize(vectors)[0]


@dataclass
class SearchResult:
    entry: Entry
    score: float
    dense: float
    bm25: float

    @property
    def snippet(self) -> str:
        text = self.entry.content.replace("\n", " ").strip()
        return text[:220] + ("…" if len(text) > 220 else "")


class HybridIndex:
    """Dense (embedding) + sparse (BM25) retrieval with a minimum-score gate."""

    def __init__(
        self,
        entries: list[Entry],
        vectors: np.ndarray,
        bm25,
        settings: Settings,
        embedder: Embedder,
    ):
        self.entries = entries
        self.vectors = vectors
        self.bm25 = bm25
        self.settings = settings
        self.embedder = embedder

    @classmethod
    def build(cls, entries: list[Entry], settings: Settings) -> "HybridIndex":
        embedder = Embedder(settings)
        texts = [entry.searchable_text() for entry in entries]
        vectors = embedder.embed_passages(texts) if texts else np.zeros((0, 0), dtype=np.float32)

        bm25 = None
        if texts:
            try:
                from rank_bm25 import BM25Okapi

                bm25 = BM25Okapi([_tokenize(text) for text in texts])
            except Exception:
                bm25 = None
        return cls(entries, vectors, bm25, settings, embedder)

    def search(self, query: str, top_k: int | None = None) -> list[SearchResult]:
        if not self.entries or not query.strip():
            return []
        top_k = max(1, top_k or self.settings.top_k)

        query_vector = self.embedder.embed_query(query)
        dense_scores = self.vectors @ query_vector
        dense_scores = np.clip(dense_scores, 0.0, 1.0)

        if self.bm25 is not None:
            bm25_scores = np.asarray(self.bm25.get_scores(_tokenize(query)), dtype=np.float32)
            peak = float(bm25_scores.max()) if bm25_scores.size else 0.0
            bm25_scores = bm25_scores / peak if peak > 0 else np.zeros_like(bm25_scores)
        else:
            bm25_scores = np.zeros(len(self.entries), dtype=np.float32)

        hybrid = 0.7 * dense_scores + 0.3 * bm25_scores
        order = np.argsort(-hybrid)[:top_k]

        results: list[SearchResult] = []
        for index in order:
            score = float(hybrid[index])
            if score < self.settings.min_score:
                continue
            results.append(
                SearchResult(
                    entry=self.entries[index],
                    score=round(score, 4),
                    dense=round(float(dense_scores[index]), 4),
                    bm25=round(float(bm25_scores[index]), 4),
                )
            )
        return results

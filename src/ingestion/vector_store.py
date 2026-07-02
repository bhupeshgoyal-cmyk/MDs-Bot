"""
Local retrieval index over the ingested corporate data folder.

Two backends are supported:

1. "vector"  - chromadb with a sentence-embedding function, for semantic
               similarity search. Used when chromadb is installed and the
               caller hasn't forced keyword mode.
2. "keyword" - a dependency-free TF-IDF/BM25-style fallback so the agent
               still works in environments without chromadb/embeddings.

Both backends expose the same `query()` contract: a ranked list of
`RetrievedChunk` with a similarity score in [0, 1]. The agent's
zero-hallucination gate (see agent/persona.py) compares that score against
GUARDRAILS.min_grounding_score to decide whether a fact is "in the data"
or must be asked about explicitly.
"""

from __future__ import annotations

import logging
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from config.settings import INDEX_DIR
from src.ingestion.parser import Document, DocumentChunk, iter_all_chunks

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[A-Za-z0-9%$.]+")


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


@dataclass
class RetrievedChunk:
    chunk: DocumentChunk
    score: float


class VectorStore:
    """
    Unified retrieval index. Builds eagerly from a list of Documents and
    answers natural-language queries with scored, source-attributed chunks.

    Usage:
        store = VectorStore()
        store.build(documents)
        hits = store.query("what was Q3 EBITDA margin?", top_k=8)
    """

    def __init__(self, backend: str = "auto", persist_dir: Path = INDEX_DIR):
        self.persist_dir = persist_dir
        self.backend = self._resolve_backend(backend)
        self._chunks: list[DocumentChunk] = []

        # Keyword-backend internals (simple inverted index + doc frequencies).
        self._doc_term_freqs: list[Counter] = []
        self._doc_lengths: list[int] = []
        self._df: Counter = Counter()
        self._avg_doc_len: float = 0.0

        # Vector-backend internals.
        self._collection = None

    def _resolve_backend(self, requested: str) -> str:
        if requested == "keyword":
            return "keyword"
        if requested in ("vector", "auto"):
            try:
                import chromadb  # noqa: F401
                return "vector"
            except ImportError:
                if requested == "vector":
                    logger.warning("chromadb not installed; falling back to keyword search.")
                return "keyword"
        raise ValueError(f"Unknown backend: {requested}")

    # ------------------------------------------------------------------
    # Index construction
    # ------------------------------------------------------------------

    def build(self, documents: list[Document]) -> None:
        self._chunks = list(iter_all_chunks(documents))
        if not self._chunks:
            logger.warning("No chunks to index. Did you populate data_source/?")
            return

        if self.backend == "vector":
            self._build_vector_index()
        else:
            self._build_keyword_index()

    def _build_vector_index(self) -> None:
        import chromadb
        client = chromadb.PersistentClient(path=str(self.persist_dir))
        # Fresh collection each build to avoid stale/duplicate entries.
        client.delete_collection("mdagent") if "mdagent" in [c.name for c in client.list_collections()] else None
        self._collection = client.create_collection("mdagent")
        self._collection.add(
            ids=[c.chunk_id for c in self._chunks],
            documents=[c.text for c in self._chunks],
            metadatas=[
                {"source": str(c.source_path), "location": c.location, "type": c.source_type}
                for c in self._chunks
            ],
        )

    def _build_keyword_index(self) -> None:
        self._doc_term_freqs = []
        self._doc_lengths = []
        self._df = Counter()
        for chunk in self._chunks:
            tokens = _tokenize(chunk.text)
            tf = Counter(tokens)
            self._doc_term_freqs.append(tf)
            self._doc_lengths.append(len(tokens))
            self._df.update(tf.keys())
        self._avg_doc_len = (
            sum(self._doc_lengths) / len(self._doc_lengths) if self._doc_lengths else 0.0
        )

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def query(self, text: str, top_k: int = 8) -> list[RetrievedChunk]:
        if not self._chunks:
            return []
        if self.backend == "vector":
            return self._query_vector(text, top_k)
        return self._query_keyword(text, top_k)

    def _query_vector(self, text: str, top_k: int) -> list[RetrievedChunk]:
        assert self._collection is not None
        results = self._collection.query(query_texts=[text], n_results=top_k)
        ids = results["ids"][0]
        distances = results["distances"][0]
        by_id = {c.chunk_id: c for c in self._chunks}
        hits: list[RetrievedChunk] = []
        for cid, dist in zip(ids, distances):
            chunk = by_id.get(cid)
            if chunk is None:
                continue
            # chroma returns a distance; convert to a rough [0,1] similarity.
            score = max(0.0, 1.0 - dist)
            hits.append(RetrievedChunk(chunk=chunk, score=score))
        return hits

    def _query_keyword(self, text: str, top_k: int) -> list[RetrievedChunk]:
        """Okapi BM25 scoring over the in-memory inverted index."""
        query_tokens = set(_tokenize(text))
        if not query_tokens:
            return []

        k1, b = 1.5, 0.75
        n_docs = len(self._doc_term_freqs)
        scores = [0.0] * n_docs

        for term in query_tokens:
            df = self._df.get(term, 0)
            if df == 0:
                continue
            idf = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
            for i, tf_counter in enumerate(self._doc_term_freqs):
                tf = tf_counter.get(term, 0)
                if tf == 0:
                    continue
                doc_len = self._doc_lengths[i] or 1
                denom = tf + k1 * (1 - b + b * doc_len / max(self._avg_doc_len, 1.0))
                scores[i] += idf * (tf * (k1 + 1)) / denom

        ranked = sorted(range(n_docs), key=lambda i: scores[i], reverse=True)[:top_k]
        max_score = max((scores[i] for i in ranked), default=0.0) or 1.0
        return [
            RetrievedChunk(chunk=self._chunks[i], score=min(1.0, scores[i] / max_score))
            for i in ranked
            if scores[i] > 0
        ]

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    def has_grounding(self, text: str, min_score: float, top_k: int = 5) -> bool:
        """Quick boolean check used by the guardrail gate: is there ANY
        chunk in the corpus that plausibly supports this query/fact?"""
        hits = self.query(text, top_k=top_k)
        return any(h.score >= min_score for h in hits)

    def best_match(self, text: str) -> Optional[RetrievedChunk]:
        hits = self.query(text, top_k=1)
        return hits[0] if hits else None

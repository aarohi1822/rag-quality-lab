"""Four retrieval set-ups over the same passages (adapted from my RAGNova project).

  bm25          keyword search: rank_bm25.BM25Okapi on lowercase whitespace tokens
  faiss         semantic search: all-MiniLM-L6-v2 embeddings, exact L2 search (IndexFlatL2)
  hybrid        Reciprocal Rank Fusion (k=60) of the top-20 bm25 and top-20 faiss hits
  hybrid_rerank hybrid top-20, re-scored by the cross-encoder ms-marco-MiniLM-L-6-v2

`hybrid_rerank` is what the answer step uses (top 3 passages).
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Sequence

import numpy as np

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RRF_K = 60  # standard constant from the original RRF paper
POOL = 20  # hits taken from each retriever before fusing / reranking
MODES = ("bm25", "faiss", "hybrid", "hybrid_rerank")


def tokenize(text: str) -> list[str]:
    return text.lower().split()


def top_indices(scores: Sequence[float], n: int) -> list[int]:
    """Indices of the n highest scores, highest first (ties keep original order)."""
    return sorted(range(len(scores)), key=lambda i: -scores[i])[:n]


def rrf_fuse(rankings: Iterable[Sequence[Hashable]], k: int = RRF_K) -> list[Hashable]:
    """Reciprocal Rank Fusion: score(d) = sum over rankings of 1 / (k + rank of d).

    A passage ranked high by both retrievers beats one ranked high by only one.
    Only ranks are used, so BM25 and cosine scores never need to be put on one scale.
    """
    scores: dict[Hashable, float] = {}
    for ranking in rankings:
        for rank, key in enumerate(ranking, start=1):
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda key: -scores[key])


class Retriever:
    """BM25 is built at once; the embedding model and reranker load the first time they're needed."""

    def __init__(self, passages: list[dict], device: str = "cpu") -> None:
        from rank_bm25 import BM25Okapi

        self.device = device
        self.ids = [p["id"] for p in passages]
        self.texts = [p["text"] for p in passages]
        self.text_of = dict(zip(self.ids, self.texts, strict=True))
        self.bm25 = BM25Okapi([tokenize(t) for t in self.texts])
        self._embedder = self._index = self._reranker = None

    def _load_dense(self) -> None:
        # Import order matters on macOS: loading faiss before torch can segfault
        # (two OpenMP runtimes). sentence_transformers pulls in torch first.
        from sentence_transformers import SentenceTransformer  # isort: skip
        import faiss  # isort: skip

        self._embedder = SentenceTransformer(EMBED_MODEL, device=self.device)
        vectors = self._embedder.encode(self.texts, batch_size=64, convert_to_numpy=True,
                                        show_progress_bar=True)
        self._index = faiss.IndexFlatL2(vectors.shape[1])
        self._index.add(vectors.astype(np.float32))

    def _load_reranker(self) -> None:
        from sentence_transformers import CrossEncoder

        self._reranker = CrossEncoder(RERANK_MODEL, device=self.device)

    def bm25_search(self, query: str, k: int) -> list[str]:
        return [self.ids[i] for i in top_indices(self.bm25.get_scores(tokenize(query)), k)]

    def faiss_search(self, query: str, k: int) -> list[str]:
        if self._embedder is None:
            self._load_dense()
        vec = self._embedder.encode([query], convert_to_numpy=True).astype(np.float32)
        _, idx = self._index.search(vec, k)
        return [self.ids[i] for i in idx[0]]

    def hybrid_search(self, query: str, k: int) -> list[str]:
        fused = rrf_fuse([self.faiss_search(query, POOL), self.bm25_search(query, POOL)])
        return fused[:k]

    def hybrid_rerank_search(self, query: str, k: int) -> list[str]:
        candidates = self.hybrid_search(query, POOL)
        if self._reranker is None:
            self._load_reranker()
        scores = self._reranker.predict([(query, self.text_of[c]) for c in candidates])
        return [candidates[i] for i in top_indices(list(scores), k)]

    def search(self, query: str, k: int, mode: str = "hybrid_rerank") -> list[str]:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        return getattr(self, f"{mode}_search")(query, k)

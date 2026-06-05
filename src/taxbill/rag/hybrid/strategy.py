"""Hybrid retrieval strategy (the default; build and trust this one first).

The pipeline here is deliberately the "textbook" strong baseline for legal
retrieval, because in tax work both halves matter:

  * semantic search (vector) catches paraphrase — the client says "electric car"
    and the bill says "clean vehicle";
  * keyword search (BM25/FTS5) catches exact tokens — "Section 199A", a specific
    rate — where semantic similarity alone is unreliable.

We run both, fuse them with Reciprocal Rank Fusion, then optionally sharpen the
top of the list with a cross-encoder reranker. Everything is returned as
`RetrievedChunk`, so the rest of the app is identical no matter which strategy
is active.
"""

from taxbill.rag.base import RAGStrategy
from taxbill.store.sqlite_store import SQLiteStore
from taxbill.llm.client import LLM
from taxbill.models.schemas import Provision, ClientProfile, RetrievedChunk


def reciprocal_rank_fusion(
    ranked_lists: list[list[int]], k_rrf: int = 60
) -> dict[int, float]:
    """Combine several ranked lists of rowids into one fused score.

    RRF deliberately ignores the raw scores and uses only *rank position*, which
    is why it can merge cosine distance and BM25 — two scales that are otherwise
    impossible to add. Each item earns 1 / (k_rrf + rank) from every list it
    appears in; the constant k_rrf (60 is the conventional default) damps the
    influence of the very top ranks so a single list can't dominate.
    """
    fused: dict[int, float] = {}
    for ranked in ranked_lists:
        for rank, rowid in enumerate(ranked):
            fused[rowid] = fused.get(rowid, 0.0) + 1.0 / (k_rrf + rank)
    return fused


class HybridStrategy:
    name = "hybrid"

    def __init__(self, cfg):
        self.cfg = cfg
        self.llm = LLM(model=cfg.llm.model, embedding_model=cfg.llm.embedding_model)
        self.store = SQLiteStore(cfg.paths.db)
        # The reranker is heavy to load, so do it lazily on first use.
        self._reranker = None

    # -- indexing ----------------------------------------------------------- #
    def index(self, provisions: list[Provision]) -> None:
        # Idempotent per the contract: clear before re-loading.
        self.store.reset()
        # Embed in one batch; the local embedding model handles this fine for a
        # single bill's worth of provisions.
        embeddings = self.llm.embed([p.text for p in provisions])
        self.store.add_provisions(provisions, embeddings)

    # -- retrieval ---------------------------------------------------------- #
    def retrieve(self, query: str, client: ClientProfile, k: int) -> list[RetrievedChunk]:
        # Pull a wider candidate pool from each modality than we ultimately
        # return, so fusion and reranking have room to reorder.
        pool = max(k * 3, 20)

        query_emb = self.llm.embed([query])[0]
        vec_hits = [rowid for rowid, _dist in self.store.vector_search(query_emb, pool)]
        kw_hits = [rowid for rowid, _bm25 in self.store.keyword_search(query, pool)]

        fused = reciprocal_rank_fusion([vec_hits, kw_hits])
        # Sort rowids by fused score, best first.
        ranked_rowids = sorted(fused, key=lambda r: fused[r], reverse=True)

        # Materialize the candidates before any reranking.
        candidates = [(rowid, self.store.get(rowid)) for rowid in ranked_rowids[:pool]]

        if self.cfg.reranker.enabled and candidates:
            candidates = self._rerank(query, candidates)

        # Take the final k and wrap them in the common return type.
        out: list[RetrievedChunk] = []
        for position, (rowid, rec) in enumerate(candidates[:k]):
            out.append(
                RetrievedChunk(
                    provision_id=rec["provision_id"],
                    citation=rec["citation"],
                    text=rec["text"],
                    # Encode final rank as a descending score so downstream code
                    # has a usable "higher is better" signal.
                    score=1.0 / (1 + position),
                )
            )
        return out

    def _rerank(self, query: str, candidates: list[tuple[int, dict]]) -> list[tuple[int, dict]]:
        """Cross-encoder reranking: scores each (query, provision) pair jointly,
        which is far more precise than the bi-encoder vector similarity used for
        first-stage recall. We load it lazily because it is the heaviest import."""
        if self._reranker is None:
            from sentence_transformers import CrossEncoder
            self._reranker = CrossEncoder(self.cfg.reranker.model)
        pairs = [(query, rec["text"]) for _rowid, rec in candidates]
        scores = self._reranker.predict(pairs)  # higher = more relevant
        order = sorted(range(len(candidates)), key=lambda i: scores[i], reverse=True)
        return [candidates[i] for i in order]

    def close(self) -> None:
        self.store.close()


# Type-check the contract at import time (cheap insurance that the shape is right).
_: RAGStrategy = HybridStrategy.__new__(HybridStrategy)  # noqa: E305

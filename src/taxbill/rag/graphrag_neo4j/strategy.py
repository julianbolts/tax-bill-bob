"""GraphRAG retrieval: lexical seed search plus Neo4j graph expansion."""

from __future__ import annotations

import hashlib

from taxbill.models.schemas import ClientProfile, Provision, RetrievedChunk
from taxbill.rag.base import RAGStrategy
from taxbill.store.sqlite_store import SQLiteStore


class GraphRagNeo4jStrategy:
    name = "graphrag_neo4j"

    def __init__(self, cfg):
        self.cfg = cfg
        self.graph_cfg = cfg.rag.graphrag_neo4j
        self.store = SQLiteStore(str(cfg.paths.db))
        self.graph = None
        self.graph_error: str | None = None
        self.index_status: str = "not indexed"

    def index(self, provisions: list[Provision]) -> None:
        corpus_key = _corpus_key(provisions)
        if self.store.is_indexed(corpus_key, len(provisions)):
            self.index_status = "reused sqlite index"
        else:
            self.store.reset()
            self.store.add_provisions(provisions)
            self.store.mark_indexed(corpus_key, len(provisions))
            self.index_status = "rebuilt sqlite index"

        try:
            from taxbill.store.neo4j_store import Neo4jStore

            self.graph = Neo4jStore(
                self.graph_cfg.uri,
                self.graph_cfg.user,
                self.graph_cfg.password,
            )
            if self.graph.is_loaded(len(provisions)):
                self.index_status += "; reused neo4j graph"
            else:
                self.graph.reset_and_load(provisions)
                self.index_status += "; rebuilt neo4j graph"
            self.graph_error = None
        except Exception as exc:  # pragma: no cover - depends on local Neo4j
            self.graph = None
            self.graph_error = f"{type(exc).__name__}: {exc}"
            self.index_status += "; neo4j unavailable"

    def retrieve(self, query: str, client: ClientProfile, k: int) -> list[RetrievedChunk]:
        seed_limit = max(k, self.graph_cfg.seed_limit)
        seed_hits = self.store.keyword_search(query, seed_limit)
        seed_ids: list[str] = []
        seed_scores: dict[str, float] = {}
        for rank, (rowid, _score) in enumerate(seed_hits):
            rec = self.store.get(rowid)
            seed_ids.append(rec["provision_id"])
            seed_scores[rec["provision_id"]] = max(seed_scores.get(rec["provision_id"], 0.0), 1.0 / (rank + 1))

        expanded_ids = seed_ids
        if self.graph is not None:
            try:
                expanded_ids = self.graph.expand(seed_ids, self.graph_cfg.hops)
            except Exception as exc:  # pragma: no cover - depends on local Neo4j
                self.graph_error = f"{type(exc).__name__}: {exc}"
                expanded_ids = seed_ids

        ranked_ids: list[str] = []
        seen: set[str] = set()
        for provision_id in seed_ids + expanded_ids:
            if provision_id not in seen:
                ranked_ids.append(provision_id)
                seen.add(provision_id)

        chunks: list[RetrievedChunk] = []
        for idx, provision_id in enumerate(ranked_ids):
            rec = self.store.get_by_provision_id(provision_id)
            if not rec:
                continue
            graph_bonus = 0.15 if provision_id not in seed_scores else 0.0
            score = seed_scores.get(provision_id, 0.5 / (idx + 1)) + graph_bonus
            chunks.append(
                RetrievedChunk(
                    provision_id=rec["provision_id"],
                    citation=rec["citation"],
                    text=rec["text"],
                    score=min(score, 1.0),
                )
            )
            if len(chunks) >= k:
                break
        return chunks

    def close(self) -> None:
        if self.graph is not None:
            self.graph.close()
        self.store.close()


_: RAGStrategy = GraphRagNeo4jStrategy.__new__(GraphRagNeo4jStrategy)


def _corpus_key(provisions: list[Provision]) -> str:
    digest = hashlib.sha256()
    for provision in provisions:
        digest.update(provision.provision_id.encode("utf-8"))
        digest.update(b"\0")
        digest.update(provision.text[:200].encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()

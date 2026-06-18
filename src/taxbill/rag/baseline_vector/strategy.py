"""Working minimal baseline strategy.

For the graphRAG-first demo this intentionally uses local lexical retrieval so
the config swap works before the optional embedding model is installed.
"""

from taxbill.models.schemas import ClientProfile, Provision, RetrievedChunk
from taxbill.rag.base import RAGStrategy
from taxbill.store.sqlite_store import SQLiteStore


class BaselineVectorStrategy:
    name = "baseline_vector"

    def __init__(self, cfg):
        self.store = SQLiteStore(str(cfg.paths.db))

    def index(self, provisions: list[Provision]) -> None:
        self.store.reset()
        self.store.add_provisions(provisions)

    def retrieve(self, query: str, client: ClientProfile, k: int) -> list[RetrievedChunk]:
        chunks: list[RetrievedChunk] = []
        for rank, (rowid, _score) in enumerate(self.store.keyword_search(query, k)):
            rec = self.store.get(rowid)
            chunks.append(
                RetrievedChunk(
                    provision_id=rec["provision_id"],
                    citation=rec["citation"],
                    text=rec["text"],
                    score=1.0 / (rank + 1),
                )
            )
        return chunks

    def close(self) -> None:
        self.store.close()


_: RAGStrategy = BaselineVectorStrategy.__new__(BaselineVectorStrategy)

"""Working minimal temporal strategy.

The current demo has one bill, so temporal retrieval is equivalent to local
keyword retrieval plus the client's tax year in the query context.
"""

from taxbill.models.schemas import ClientProfile, Provision, RetrievedChunk
from taxbill.rag.base import RAGStrategy
from taxbill.store.sqlite_store import SQLiteStore


class TemporalStrategy:
    name = "temporal"

    def __init__(self, cfg):
        self.store = SQLiteStore(str(cfg.paths.db))

    def index(self, provisions: list[Provision]) -> None:
        self.store.reset()
        self.store.add_provisions(provisions)

    def retrieve(self, query: str, client: ClientProfile, k: int) -> list[RetrievedChunk]:
        temporal_query = f"{query} effective taxable year {client.tax_year}"
        chunks: list[RetrievedChunk] = []
        for rank, (rowid, _score) in enumerate(self.store.keyword_search(temporal_query, k)):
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


_: RAGStrategy = TemporalStrategy.__new__(TemporalStrategy)

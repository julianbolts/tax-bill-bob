"""The RAG contract.

Every retrieval technique implements `RAGStrategy`, and the application pipeline
depends on nothing beyond this interface. That single constraint is what makes
the techniques swappable by config and isolated by directory: each lives in its
own package under `rag/`, owns its own indexing and storage, and is selected at
runtime by `registry.get_strategy`.

Resist the urge to grow this interface. New capability belongs inside a specific
strategy, not here. If two strategies need the same helper, factor it into a
shared module — do not add a method to the contract that only one technique uses.
"""

from typing import Protocol, runtime_checkable
from taxbill.models.schemas import Provision, ClientProfile, RetrievedChunk


@runtime_checkable
class RAGStrategy(Protocol):
    name: str

    def index(self, provisions: list[Provision]) -> None:
        """Build whatever index this technique needs from the parsed bill.

        Called once at ingest time. Must be idempotent: running it twice on the
        same corpus should not duplicate data (drop/recreate, or upsert)."""
        ...

    def retrieve(self, query: str, client: ClientProfile, k: int) -> list[RetrievedChunk]:
        """Return up to `k` provisions relevant to `query`.

        `client` is available for filtering or biasing (e.g. a temporal strategy
        would filter to `client.tax_year`), but a strategy is free to ignore it.
        Any strategy-internal reranking must still honour `k` on output, so the
        downstream scorer sees a consistent budget regardless of technique."""
        ...

    def close(self) -> None:
        """Release resources such as DB connections or driver handles.
        A no-op implementation is perfectly acceptable."""
        ...

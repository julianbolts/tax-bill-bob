# Project Brief — Tax Bill Client-Impact Analyzer (Local, Hackathon Build)

> Drop this file in the repo root (as `AGENTS.md` or paste as the kickoff prompt) to start a coding agent. It is the single source of truth for scope, architecture, and build order. Build in the phase order given; each phase has a "Done when" gate.

---

## 1. Goal

A fully local application that reads **one** tax bill and a single client's **IRS tax organizer responses**, then produces a report highlighting the parts of the bill that affect that client, **sorted highest-impact first**. "Impact" means a combination of how relevant a provision is to this client and how much the bill changes prior law for that provision.

Everything runs on a MacBook Pro with no cloud services. The local LLM is **Gemma 4 12B served by Ollama** (already installed).

## 2. Demo scope and non-goals

In scope for the demo:
- Exactly **one** tax bill, read from a local file (`data/bills/bill.xml`).
- Input is one client's tax-organizer checklist responses (a normalized JSON file).
- Output is a ranked impact report: most-changed, client-relevant provisions first, each with citations to the bill and a plain-language change summary.
- The RAG technique is **swappable via config**, and each technique lives in its own isolated directory behind a shared interface.

Explicit non-goals (do not build these now):
- Multi-bill ingestion, full IRC ingestion, or historical statute versioning across many years.
- Authentication, multi-user, persistence beyond a single local DB file, or any network service except the local Neo4j container used by one RAG strategy.
- Giving tax advice. The system surfaces and cites bill text; it never asserts a conclusion that is not grounded in retrieved text.

## 3. Tech stack

- **LLM serving:** Ollama, model `gemma4:12b`, via its OpenAI-compatible endpoint at `http://localhost:11434/v1`. Use Gemma 4's native JSON-schema / function-calling output for all structured extraction.
- **Embeddings:** `nomic-embed-text` via Ollama.
- **Reranker:** `BAAI/bge-reranker-v2-m3` via `sentence-transformers` / `FlagEmbedding` (runs in Python, NOT in Ollama).
- **Relational + vector + lexical store:** SQLite with the `sqlite-vec` extension and FTS5. One file, three retrieval modalities.
- **Graph store (one strategy only):** Neo4j running locally via Docker. Behind the shared RAG interface so it is optional.
- **Parsing:** `lxml` for USLM (United States Legislative Markup) XML.
- **Validation / schemas:** Pydantic v2.
- **UI:** Streamlit.
- **Config:** a single `config.yaml` validated by a Pydantic settings model.

## 4. Repository layout

The directory structure is deliberate: each RAG technique is a self-contained package under `src/taxbill/rag/`, so approaches never share files and can be compared cleanly.

```
taxbill-impact/
├── AGENTS.md                      # this brief
├── README.md                      # quickstart, written last
├── pyproject.toml
├── config/
│   └── config.yaml                # selects the active RAG strategy + params
├── data/
│   ├── bills/bill.xml             # the single local bill (provided)
│   ├── organizers/sample_client.json   # normalized client organizer responses
│   └── seeds/prior_law.json       # seeded prior-law values for change comparison
├── src/taxbill/
│   ├── settings.py                # Pydantic settings; loads config.yaml
│   ├── main.py                    # CLI entrypoint: ingest + analyze
│   ├── app.py                     # Streamlit UI
│   ├── models/
│   │   └── schemas.py             # all Pydantic models (section 6)
│   ├── llm/
│   │   ├── client.py              # Ollama wrapper: chat, embed, structured()
│   │   └── prompts.py             # prompt templates
│   ├── ingest/
│   │   ├── bill_parser.py         # USLM XML -> list[Provision] + edges
│   │   └── organizer.py           # organizer JSON -> ClientProfile + flags
│   ├── rag/
│   │   ├── base.py                # RAGStrategy Protocol — the contract
│   │   ├── registry.py            # config name -> strategy factory
│   │   ├── baseline_vector/       # plain vector RAG (sqlite-vec only)
│   │   ├── hybrid/                # vector + FTS5 fused (DEFAULT, build first)
│   │   ├── graphrag_neo4j/        # graph expansion over Neo4j (showcase)
│   │   └── temporal/              # temporal-filtered retrieval (stretch)
│   ├── impact/
│   │   ├── scorer.py              # relevance x change-magnitude -> ImpactItem
│   │   └── report.py             # aggregate, dedupe, sort, render
│   └── store/
│       ├── sqlite_store.py        # schema, FTS5, sqlite-vec helpers
│       └── neo4j_store.py         # graph load + Cypher traversal helpers
├── tests/
│   └── test_eval.py               # small gold-set smoke eval
└── scripts/
    └── run_demo.sh
```

## 5. The swappable RAG contract (most important architectural rule)

Every RAG technique implements the **same** interface and reads **only** its own block from config. The application pipeline calls this interface and nothing else, so switching `rag.strategy` in config swaps the technique without touching ingestion, scoring, or the UI. This is what makes the approaches isolated and comparable.

```python
# src/taxbill/rag/base.py
from typing import Protocol
from taxbill.models.schemas import Provision, ClientProfile, RetrievedChunk

class RAGStrategy(Protocol):
    """Contract all retrieval techniques must satisfy.

    The app pipeline depends ONLY on this interface. Each concrete
    strategy lives in its own package and owns its own indexing/storage,
    so techniques never share files and can be benchmarked head-to-head.
    """
    name: str

    def index(self, provisions: list[Provision]) -> None:
        """Build whatever index this technique needs from the parsed bill.
        Called once at ingest time. Must be idempotent."""
        ...

    def retrieve(self, query: str, client: ClientProfile, k: int) -> list[RetrievedChunk]:
        """Return the top-k bill provisions relevant to `query`, optionally
        using `client` for filtering/biasing. Strategy-internal reranking is
        allowed but must respect `k` on output."""
        ...

    def close(self) -> None:
        """Release any resources (e.g. Neo4j driver). No-op is fine."""
        ...
```

```python
# src/taxbill/rag/registry.py
# Maps the config string `rag.strategy` to a constructor. Adding a new
# technique = add a directory + one line here. Nothing else changes.
def get_strategy(name: str, cfg) -> "RAGStrategy":
    if name == "baseline_vector": ...
    if name == "hybrid": ...
    if name == "graphrag_neo4j": ...
    if name == "temporal": ...
    raise ValueError(f"unknown rag.strategy: {name}")
```

Build order for strategies: implement **`hybrid` fully first** (it is the reliable default for the demo). Implement **`graphrag_neo4j`** second as the showcase. Scaffold `baseline_vector` and `temporal` as working-but-minimal implementations of the same interface so the swap is demonstrably real; do not over-invest in them.

## 6. Data models (Pydantic, in `models/schemas.py`)

```python
class Provision(BaseModel):
    """One operative unit of the bill, parsed deterministically from XML."""
    provision_id: str          # stable id, e.g. the section/path identifier
    citation: str              # human-facing cite, e.g. "Sec. 101(b)(2)"
    heading: str
    text: str                  # operative text
    amends: list[str] = []     # prior-law targets this provision changes
    refs: list[str] = []       # cross-references (from XML markup)

class ClientProfile(BaseModel):
    """Normalized from the IRS tax-organizer responses."""
    tax_year: int
    filing_status: str
    dependents: int
    flags: list[str]           # normalized topical flags, e.g.
                               # ["w2_income","rental_property","ev_purchase",
                               #  "mortgage_interest","new_child","charitable"]
    raw: dict                  # original organizer answers, for traceability

class RetrievedChunk(BaseModel):
    provision_id: str
    citation: str
    text: str
    score: float               # retrieval score (technique-specific)

class ImpactItem(BaseModel):
    """One row of the final ranked report."""
    citation: str
    triggered_by: list[str]    # which client flags made this relevant
    change_summary: str        # plain-language: what the bill changes
    change_magnitude: float    # 0..1, how substantively prior law changes
    relevance: float           # 0..1, fit to this client's situation
    impact_score: float        # relevance * change_magnitude (the sort key)
    bill_text: str             # supporting text for verification
```

## 7. Impact scoring — how "most has changed" becomes a number

This logic lives in `impact/scorer.py` and runs **downstream of retrieval**, so it is identical across all RAG strategies (that is what makes them comparable).

1. **Relevance (0..1):** how well a provision fits this client. Combine the retrieval score with overlap between the provision's topic and the client's `flags`. A provision no flag touches scores ~0 and is dropped.
2. **Change magnitude (0..1):** ask Gemma 4 to score, against a fixed rubric, how substantively this provision alters prior law, using the retrieved bill text plus the seeded prior-law value where available. Rubric anchors: new credit/benefit or repeal ≈ high; rate or threshold change ≈ medium-high; conforming/technical/cross-reference edit ≈ low. The model must return a magnitude **and** a one-sentence rationale via structured output; never a bare number.
3. **Impact score:** `relevance * change_magnitude` (weights configurable). Sort descending, drop below `impact.min_score`, dedupe by `provision_id`.

Grounding rule: every `change_summary` and magnitude must be justified by `bill_text` that was actually retrieved. If retrieval is empty for a flag, emit nothing for it rather than letting the model invent a change.

## 8. End-to-end pipeline (RAG-agnostic)

```
ingest:   bill.xml --bill_parser--> [Provision] --strategy.index()--> index
          organizer.json --organizer--> ClientProfile (+ normalized flags)

analyze:  for each client flag:
              query = flag_to_query(flag, client)
              chunks = strategy.retrieve(query, client, k)
          score each (provision, client) -> ImpactItem      # impact/scorer.py
          aggregate + sort desc + dedupe -> report          # impact/report.py

present:  Streamlit shows ranked ImpactItems; each row expands to show
          change_summary, triggered_by flags, and the citing bill_text
          side-by-side for verification.
```

## 9. Config

```yaml
# config/config.yaml
rag:
  strategy: hybrid            # baseline_vector | hybrid | graphrag_neo4j | temporal
  top_k: 12
  baseline_vector: { embedding_model: nomic-embed-text }
  hybrid:          { embedding_model: nomic-embed-text, fusion: rrf }
  graphrag_neo4j:  { uri: bolt://localhost:7687, user: neo4j, password: ${NEO4J_PASSWORD}, hops: 2 }
  temporal:        { embedding_model: nomic-embed-text }

llm:       { base_url: http://localhost:11434/v1, model: gemma4:12b, embedding_model: nomic-embed-text }
reranker:  { model: BAAI/bge-reranker-v2-m3, enabled: true }
impact:    { relevance_weight: 0.5, change_weight: 0.5, min_score: 0.15 }
paths:     { bill_xml: data/bills/bill.xml, organizer: data/organizers/sample_client.json, db: data/taxbill.db }
```

## 10. Build phases (do in order; respect the Done-when gates)

### Phase 0 — Scaffold & smoke test (25 min)
- [ ] Create the repo layout in section 4; `pyproject.toml` with deps: `lxml pydantic pydantic-settings sqlite-vec sentence-transformers streamlit neo4j duckdb pyyaml`.
- [ ] `llm/client.py`: thin Ollama wrapper with `chat()`, `embed()`, and `structured(schema, prompt)` using Gemma 4 JSON-schema output.
- [ ] Smoke test: a chat reply, one embedding vector, one schema-valid object. Confirm `sqlite-vec` loads and FTS5 is available.
- **Done when:** all three local calls succeed from one script.

### Phase 1 — Bill parsing + store (50 min)
- [ ] `ingest/bill_parser.py`: parse `bill.xml` into `list[Provision]`, capturing `amends`/`refs` from markup where present.
- [ ] `store/sqlite_store.py`: schema for provisions, edges, FTS5 table, and a `sqlite-vec` virtual table.
- **Done when:** provisions and their cross-references are queryable in SQLite.

### Phase 2 — Organizer ingestion (35 min)
- [ ] `ingest/organizer.py`: load `sample_client.json`, normalize into a `ClientProfile` with topical `flags` (use Gemma structured output to map free-form answers to a fixed flag vocabulary).
- [ ] Provide `data/organizers/sample_client.json` if one is not supplied.
- **Done when:** the organizer yields a validated `ClientProfile` with sensible flags.

### Phase 3 — Default RAG strategy: `hybrid` (60 min)
- [ ] Implement `rag/base.py` + `rag/registry.py`.
- [ ] Implement `rag/hybrid/`: embed provisions into `sqlite-vec`, index in FTS5, fuse with reciprocal-rank fusion, rerank with the cross-encoder.
- **Done when:** `strategy.retrieve()` returns relevant provisions for a client flag query.

### Phase 4 — Impact scoring + report (55 min)
- [ ] `impact/scorer.py`: relevance + LLM change-magnitude (structured, with rationale) → `ImpactItem`.
- [ ] `impact/report.py`: aggregate, sort desc, dedupe, threshold.
- **Done when:** `main.py` prints a ranked, cited impact report end to end.

### Phase 5 — Streamlit UI (45 min)
- [ ] `app.py`: show the ranked report; each row expands to `change_summary`, `triggered_by`, and the citing `bill_text` side-by-side.
- **Done when:** the full flow runs from the browser.

### Phase 6 — Showcase strategy + eval + polish (remaining time)
- [ ] Implement `rag/graphrag_neo4j/`: load provisions/edges into Neo4j, retrieve by seeding then expanding `hops` along reference/amendment edges via Cypher. Confirm swapping `rag.strategy: graphrag_neo4j` works with zero changes elsewhere.
- [ ] Scaffold `baseline_vector` and `temporal` as minimal interface-conformant implementations.
- [ ] `tests/test_eval.py`: 5–6 gold checks (known high-impact provisions for the sample client) printed as a pass/fail table.
- [ ] `README.md` quickstart.

## 11. Acceptance criteria

- Running `python -m taxbill.main` ingests the local bill + organizer and prints a ranked impact report with citations, highest-impact first.
- Changing `rag.strategy` in `config.yaml` swaps the retrieval technique with no other code changes, and each technique's files live only under its own `rag/<name>/` package.
- Every reported item is grounded in retrieved `bill_text`; nothing is asserted without a citation.
- The Streamlit app shows the ranked report and lets a user verify each item against the bill text.
- Neo4j is required only when `graphrag_neo4j` is selected; the app runs fully on the embedded stack otherwise.

## 12. Guardrails for the agent

- Keep the RAG interface minimal and stable; resist adding methods. New capability goes inside a strategy, not into `base.py`.
- Prefer the embedded SQLite path; treat Neo4j as optional and isolated.
- Use Pydantic structured output for every LLM extraction; reject and skip malformed results rather than passing raw model text downstream.
- Never emit an impact item without supporting retrieved text. Empty retrieval means no item, not an invented one.
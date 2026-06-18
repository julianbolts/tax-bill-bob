"""Shared Pydantic data contracts.

These models are the typed boundaries between pipeline stages. Because every
stage speaks in terms of these objects (and the RAG strategies all return
`RetrievedChunk`), you can swap a retrieval technique without disturbing
ingestion, scoring, or the UI.

Several of these models double as *structured-output schemas*: we hand their
JSON schema to Gemma 4 and ask it to fill them in. That is why the field
descriptions are written carefully — the model reads them as instructions.
"""

from pydantic import BaseModel, Field


# --------------------------------------------------------------------------- #
# Corpus side: the parsed bill
# --------------------------------------------------------------------------- #
class Provision(BaseModel):
    """One operative unit of the bill, parsed deterministically from XML.

    The graph edges (`amends`, `refs`) are captured from the markup rather than
    inferred by the LLM — for legislative XML this structure is already explicit,
    which is what lets us skip the expensive entity-extraction pass.
    """
    provision_id: str = Field(description="Stable id, e.g. the section path")
    citation: str = Field(description="Human-facing cite, e.g. 'Sec. 101(b)(2)'")
    heading: str = ""
    text: str = Field(description="Operative text of the provision")
    amends: list[str] = Field(default_factory=list, description="Prior-law targets this provision changes")
    refs: list[str] = Field(default_factory=list, description="Cross-references found in the markup")


# --------------------------------------------------------------------------- #
# Client side: the normalized organizer
# --------------------------------------------------------------------------- #
class ClientProfile(BaseModel):
    """Normalized from the IRS tax-organizer responses."""
    tax_year: int
    filing_status: str
    dependents: int = 0
    flags: list[str] = Field(default_factory=list, description="Topical flags from the closed vocabulary")
    raw: dict = Field(default_factory=dict, description="Original answers, kept for traceability/audit")


class FlagExtraction(BaseModel):
    """Structured-output schema for organizer normalization.

    We ask Gemma to read the raw checklist answers and emit ONLY flags that
    exist in our vocabulary. The organizer step then drops anything unknown.
    """
    flags: list[str] = Field(description="Subset of the known flag vocabulary that this client's situation triggers")


# --------------------------------------------------------------------------- #
# Retrieval side: what every RAG strategy returns
# --------------------------------------------------------------------------- #
class RetrievedChunk(BaseModel):
    """The common currency of retrieval. Every strategy returns these so the
    rest of the app never needs to know which technique produced them."""
    provision_id: str
    citation: str
    text: str
    score: float = Field(description="Strategy-specific relevance score; higher is better")


# --------------------------------------------------------------------------- #
# Scoring side: structured LLM assessment + the final report row
# --------------------------------------------------------------------------- #
class ImpactItem(BaseModel):
    """One row of the final ranked report.

    `impact_score` is a presentation-ordering signal produced by the local LLM,
    not a scientific or tax-advice measurement.
    """
    provision_id: str
    citation: str
    triggered_by: list[str] = Field(description="Which client flags made this provision relevant")
    change_summary: str = Field(description="Plain-language statement grounded in the retrieved bill text")
    client_impact: str = Field(description="Why this matters for this client's organizer facts")
    impact_score: float = Field(ge=0.0, le=1.0, description="0..1 presentation ranking signal; higher appears first")
    bill_text: str = Field(description="Supporting text the accountant can verify against")

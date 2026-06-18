"""Agentic, grounded impact ranking."""

from __future__ import annotations

from taxbill.llm.client import LLM
from taxbill.models.schemas import ClientProfile, ImpactItem, RetrievedChunk


SYSTEM = """You are a tax legislation analyst helping an accountant triage a client's return.
Use only the supplied bill text. Do not give tax advice or invent facts.
Return concise, grounded JSON matching the schema."""


def score_chunk(
    llm: LLM,
    client: ClientProfile,
    chunk: RetrievedChunk,
    triggered_by: list[str],
) -> ImpactItem:
    prompt = f"""
Client facts:
- tax_year: {client.tax_year}
- filing_status: {client.filing_status}
- dependents: {client.dependents}
- triggered flags: {', '.join(triggered_by)}
- organizer JSON: {client.raw}

Retrieved bill provision:
- provision_id: {chunk.provision_id}
- citation: {chunk.citation}
- retrieval_score: {chunk.score}
- bill_text: {chunk.text}

Create one ranked report row for the accountant. The impact_score is only a
presentation ranking signal from 0 to 1. Rank higher when the provision appears
more directly tied to the client's facts and likely changes a return item the
accountant should review. Keep the bill_text exactly grounded in the retrieved
text; do not add uncited law.
"""
    try:
        item = llm.structured(ImpactItem, prompt, system=SYSTEM)
        return item.model_copy(
            update={
                "provision_id": chunk.provision_id,
                "citation": chunk.citation,
                "triggered_by": sorted(set(item.triggered_by) | set(triggered_by)),
                "bill_text": chunk.text,
            }
        )
    except Exception:
        return fallback_item(client, chunk, triggered_by)


def fallback_item(client: ClientProfile, chunk: RetrievedChunk, triggered_by: list[str]) -> ImpactItem:
    summary = chunk.text[:320].strip()
    if len(chunk.text) > 320:
        summary += "..."
    client_bits = ", ".join(triggered_by)
    return ImpactItem(
        provision_id=chunk.provision_id,
        citation=chunk.citation,
        triggered_by=sorted(set(triggered_by)),
        change_summary=summary or "Retrieved bill text should be reviewed for this provision.",
        client_impact=f"Retrieved for client flag(s): {client_bits}. Review the cited text before applying it to the return.",
        impact_score=max(0.15, min(0.95, chunk.score)),
        bill_text=chunk.text,
    )

"""Aggregate and render ranked impact items."""

from __future__ import annotations

from taxbill.models.schemas import ImpactItem


def aggregate(items: list[ImpactItem], min_score: float) -> list[ImpactItem]:
    by_id: dict[str, ImpactItem] = {}
    for item in items:
        if not item.bill_text.strip() or item.impact_score < min_score:
            continue
        existing = by_id.get(item.provision_id)
        if existing is None or item.impact_score > existing.impact_score:
            by_id[item.provision_id] = item
        else:
            merged = sorted(set(existing.triggered_by) | set(item.triggered_by))
            by_id[item.provision_id] = existing.model_copy(update={"triggered_by": merged})
    return sorted(by_id.values(), key=lambda item: item.impact_score, reverse=True)


def render_text(items: list[ImpactItem]) -> str:
    if not items:
        return "No grounded client-impact items were retrieved."
    lines = ["Ranked client-impact report", ""]
    for idx, item in enumerate(items, start=1):
        lines.extend(
            [
                f"{idx}. {item.citation}  score={item.impact_score:.2f}",
                f"   Triggered by: {', '.join(item.triggered_by)}",
                f"   Why it matters: {item.client_impact}",
                f"   Bill change: {item.change_summary}",
                "   Cited text:",
                f"   {item.bill_text[:700].strip()}",
                "",
            ]
        )
    return "\n".join(lines)

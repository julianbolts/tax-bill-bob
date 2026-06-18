"""Normalize tax-organizer JSON into a client profile."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from taxbill.models.flags import is_known
from taxbill.models.schemas import ClientProfile


def _had(value: Any) -> bool:
    if isinstance(value, dict):
        return bool(value.get("had") or value.get("had_a_new_child"))
    return bool(value)


def _add(flags: set[str], flag: str, condition: bool) -> None:
    if condition and is_known(flag):
        flags.add(flag)


def flags_from_responses(responses: dict) -> list[str]:
    flags: set[str] = set()
    filing_status = str(responses.get("filing_status", "")).lower()
    dependents = responses.get("dependents") or []
    life = responses.get("life_events", {})
    income = responses.get("income", {})
    deductions = responses.get("deductions_and_credits", {})
    energy = responses.get("energy_and_vehicles", {})

    _add(flags, "married_filing_jointly", "married" in filing_status and "joint" in filing_status)
    _add(flags, "head_of_household", "head" in filing_status)
    _add(flags, "dependents", bool(dependents))
    _add(flags, "new_child", bool(life.get("had_a_new_child")))

    _add(flags, "w2_income", _had(income.get("w2_wages")))
    _add(flags, "self_employment", _had(income.get("self_employment")))
    _add(flags, "qualified_business_income", _had(income.get("self_employment")))
    _add(flags, "investment_income", _had(income.get("investment_income")))
    _add(flags, "rental_property", _had(income.get("rental_real_estate")))

    _add(flags, "home_purchase", bool(life.get("bought_a_home")))
    _add(flags, "home_sale", bool(life.get("sold_a_home")))
    _add(flags, "mortgage_interest", _had(deductions.get("home_mortgage_interest")))
    _add(flags, "state_local_tax", _had(deductions.get("state_and_local_taxes_paid")))
    _add(flags, "charitable", _had(deductions.get("charitable_contributions")))
    _add(flags, "medical_expenses", _had(deductions.get("medical_expenses")))
    _add(flags, "child_care", _had(deductions.get("child_and_dependent_care")))
    _add(flags, "education", _had(deductions.get("education_expenses")))
    _add(flags, "retirement_contrib", _had(deductions.get("retirement_contributions")))

    _add(flags, "ev_purchase", _had(energy.get("purchased_electric_vehicle")))
    _add(flags, "energy_home_improvement", _had(energy.get("home_energy_improvements")))

    return sorted(flags)


def load_organizer(path: str | Path) -> ClientProfile:
    raw = json.loads(Path(path).read_text())
    responses = raw.get("responses", raw)
    dependents = responses.get("dependents") or raw.get("dependents") or []
    filing_status = responses.get("filing_status") or raw.get("filing_status") or "unknown"
    return ClientProfile(
        tax_year=int(raw.get("tax_year", 2025)),
        filing_status=str(filing_status),
        dependents=len(dependents) if isinstance(dependents, list) else int(dependents or 0),
        flags=flags_from_responses(responses),
        raw=raw,
    )

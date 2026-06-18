"""Canonical flag vocabulary.

This is the *fixed* set of topical tags the system understands. Two parts of
the pipeline depend on it, which is exactly why it lives in one place:

  1. Organizer ingestion normalizes a client's free-form checklist answers
     INTO this vocabulary (so "we bought a Tesla" -> "ev_purchase").
  2. Impact scoring measures relevance by comparing a provision's topic to
     the client's flags.

Keeping the vocabulary closed (rather than letting the model invent tags on
the fly) is what makes relevance comparable across clients and across RAG
strategies. If the model emits a tag not in this dict, the organizer step
should drop it rather than silently expand the vocabulary.

The value attached to each flag is a short *retrieval hint*: a natural-language
phrase used to build the query we send to the active RAG strategy. Think of it
as "what would I type to find the parts of a bill that touch this topic?"
"""

# flag -> retrieval hint (used to construct the query string for retrieval)
FLAG_VOCABULARY: dict[str, str] = {
    # Filing / household
    "married_filing_jointly": "married filing jointly standard deduction tax brackets",
    "head_of_household": "head of household filing status standard deduction",
    "new_child": "child tax credit qualifying child dependent additional credit",
    "dependents": "dependent exemption credit for other dependents",
    # Earned income
    "w2_income": "wages salary withholding employee compensation tax rates brackets",
    "self_employment": "self-employment income business deduction qualified business income",
    "qualified_business_income": "section 199A qualified business income deduction passthrough",
    # Investment / property
    "investment_income": "capital gains dividends interest investment income tax rate",
    "rental_property": "rental real estate depreciation passive activity deduction",
    "home_purchase": "mortgage interest deduction acquisition debt residence",
    "mortgage_interest": "home mortgage interest deduction limitation acquisition indebtedness",
    "home_sale": "sale of principal residence exclusion of gain",
    # Deductions / credits
    "charitable": "charitable contribution deduction limitation cash gifts",
    "medical_expenses": "medical and dental expense deduction threshold",
    "state_local_tax": "section 164 state and local tax deduction applicable limitation amount SALT",
    "education": "education credit tuition student loan interest deduction",
    "child_care": "child and dependent care credit expenses",
    "retirement_contrib": "retirement contribution IRA 401k deduction limit",
    # Energy / vehicles (frequently high-impact in recent bills)
    "ev_purchase": "clean vehicle credit electric vehicle new used qualification",
    "energy_home_improvement": "energy efficient home improvement credit residential clean energy",
}


def flag_query(flag: str) -> str:
    """Build the retrieval query for a single client flag.

    We return the hint phrase rather than the bare flag name because retrievers
    (both semantic and keyword) work far better on real legislative wording than
    on a snake_case token.
    """
    return FLAG_VOCABULARY.get(flag, flag.replace("_", " "))


def is_known(flag: str) -> bool:
    """True if `flag` is part of the closed vocabulary. Used to filter out
    anything the model hallucinated during organizer normalization."""
    return flag in FLAG_VOCABULARY

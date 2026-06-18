"""Parse the single USLM bill into provision records."""

from __future__ import annotations

import re
from pathlib import Path
from xml.etree import ElementTree as ET

from taxbill.models.schemas import Provision


NS = {"uslm": "http://schemas.gpo.gov/xml/uslm"}
SPACE_RE = re.compile(r"\s+")


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _text(el: ET.Element | None) -> str:
    if el is None:
        return ""
    return SPACE_RE.sub(" ", "".join(el.itertext())).strip()


def _section_text(section: ET.Element) -> str:
    parts: list[str] = []
    for child in section:
        if _local_name(child.tag) in {"num", "heading"}:
            continue
        parts.append(_text(child))
    return SPACE_RE.sub(" ", " ".join(p for p in parts if p)).strip()


def _citation(section: ET.Element) -> str:
    num = _text(section.find("uslm:num", NS))
    if not num:
        identifier = section.get("identifier") or section.get("id") or "unknown"
        return identifier.rsplit("/", 1)[-1]
    num = num.replace("\u2002", " ").replace("\u2003", " ")
    return SPACE_RE.sub(" ", num).strip().rstrip(".") + "."


def _refs(section: ET.Element) -> list[str]:
    found: list[str] = []
    for ref in section.iter():
        if _local_name(ref.tag) != "ref":
            continue
        href = ref.get("href")
        label = _text(ref)
        if href:
            found.append(href)
        elif label:
            found.append(label)
    return sorted(set(found))


def _amends(section: ET.Element) -> list[str]:
    refs = _refs(section)
    targets = {r for r in refs if "/us/usc/" in r or "internal-revenue-code" in r.lower()}
    text = _section_text(section)
    for match in re.finditer(r"(?:section|sec\.)\s+([0-9A-Za-z][0-9A-Za-z.-]*)", text, re.I):
        targets.add(match.group(0))
    return sorted(targets)


def parse_bill(path: str | Path) -> list[Provision]:
    """Return operative bill sections as `Provision` objects."""
    tree = ET.parse(path)
    root = tree.getroot()
    provisions: list[Provision] = []

    for section in root.findall(".//uslm:section", NS):
        text = _section_text(section)
        if not text:
            continue
        citation = _citation(section)
        heading = _text(section.find("uslm:heading", NS))
        if heading.upper() == "TABLE OF CONTENTS.":
            continue
        provision_id = section.get("identifier") or section.get("id") or citation
        provisions.append(
            Provision(
                provision_id=provision_id,
                citation=citation,
                heading=heading,
                text=text,
                amends=_amends(section),
                refs=_refs(section),
            )
        )

    return provisions

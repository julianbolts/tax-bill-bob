"""Streamlit UI for the local demo."""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from taxbill.ingest.organizer import load_organizer
from taxbill.main import build_report
from taxbill.settings import ROOT, load_settings


def _is_present(value) -> bool:
    if value is None or value is False:
        return False
    if value == "" or value == [] or value == {}:
        return False
    return True


def _label(path: tuple[str, ...]) -> str:
    pieces = []
    for part in path:
        if part.startswith("_") or part == "responses":
            continue
        pieces.append(part.replace("_", " ").title())
    return " / ".join(pieces)


def _flatten_json(value, path: tuple[str, ...] = ()) -> list[tuple[str, object]]:
    if path and path[-1].startswith("_"):
        return []
    if path and path[-1] == "had":
        return []
    if isinstance(value, dict):
        rows: list[tuple[str, object]] = []
        for key, child in value.items():
            rows.extend(_flatten_json(child, (*path, key)))
        return rows
    if isinstance(value, list):
        rows = []
        for idx, child in enumerate(value, start=1):
            rows.extend(_flatten_json(child, (*path, str(idx))))
        return rows
    if not _is_present(value):
        return []
    return [(_label(path), value)]


def _format_value(value: object) -> str:
    if value is True:
        return "Yes"
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def _render_organizer_snapshot(raw: dict) -> None:
    fields = _flatten_json(raw)
    st.divider()
    st.subheader("Organizer Snapshot")
    with st.container():
        columns = st.columns(3)
        for idx, (label, value) in enumerate(fields):
            with columns[idx % 3]:
                text = _format_value(value)
                key = f"organizer_{idx}_{label}"
                if len(text) > 72:
                    st.text_area(label, text, height=68, disabled=True, key=key)
                elif value is True:
                    st.checkbox(label, value=True, disabled=True, key=key)
                else:
                    st.text_input(label, text, disabled=True, key=key)
    st.divider()


st.set_page_config(page_title="Tax Bill Client Impact", layout="wide")

st.title("Tax Bill Client Impact")
st.caption("Local graphRAG analysis grounded in the provided bill text.")

cfg = load_settings()
organizer_dir = ROOT / "data" / "organizers"
organizer_files = sorted(organizer_dir.glob("*.json"))
default_path = cfg.paths.organizer
default_index = 0
for idx, path in enumerate(organizer_files):
    if path == default_path:
        default_index = idx
        break

with st.sidebar:
    st.header("Inputs")
    if not organizer_files:
        st.error(f"No organizer JSON files found in {organizer_dir}")
        st.stop()
    selected_organizer = st.selectbox(
        "Client organizer",
        organizer_files,
        index=default_index,
        format_func=lambda path: path.name,
    )
    st.caption(str(selected_organizer))
    analysis_mode = st.radio(
        "Analysis mode",
        ["Fast demo", "Gemma deep ranking"],
        index=0,
        help="Fast demo uses graphRAG retrieval ranking and grounded snippets. Gemma deep ranking calls the local model once per candidate.",
    )
    max_candidates = st.slider("Candidate limit", min_value=3, max_value=18, value=5, step=1)
    ranking_workers = 1
    if analysis_mode == "Gemma deep ranking":
        ranking_workers = st.slider(
            "Gemma workers",
            min_value=1,
            max_value=4,
            value=cfg.impact.ranking_workers,
            step=1,
            help="Use 2 for a cautious speedup. Higher values can overload local Ollama.",
        )
    use_cache = st.checkbox("Use cached reports", value=True)
    refresh_cache = st.checkbox("Refresh cache", value=False)

client = load_organizer(selected_organizer)
if st.session_state.get("selected_organizer") != str(selected_organizer):
    st.session_state["selected_organizer"] = str(selected_organizer)
    st.session_state.pop("items", None)
    st.session_state.pop("organizer_name", None)

st.subheader(selected_organizer.name)
st.caption(
    f"{client.filing_status} · {client.dependents} dependent"
    f"{'' if client.dependents == 1 else 's'} · tax year {client.tax_year}"
)
st.write("Flags:", ", ".join(client.flags) or "None")
_render_organizer_snapshot(client.raw)

if analysis_mode == "Fast demo":
    st.caption(f"Fast demo mode: graphRAG retrieval plus grounded summaries for up to {max_candidates} candidate provisions.")
else:
    st.caption(
        f"Gemma deep ranking: up to {max_candidates} local model calls with "
        f"{ranking_workers} worker(s). This can still take several minutes."
    )

if st.button("Run analysis", type="primary"):
    log_box = st.empty()
    logs: list[str] = []

    def log(message: str) -> None:
        logs.append(message)
        log_box.code("\n".join(logs[-80:]), language="text")

    with st.spinner("Parsing bill, retrieving cited provisions, and ranking impact..."):
        items = build_report(
            selected_organizer,
            progress=log,
            use_llm=analysis_mode == "Gemma deep ranking",
            max_candidates=max_candidates,
            ranking_workers=ranking_workers,
            use_cache=use_cache,
            refresh_cache=refresh_cache,
        )
    st.session_state["items"] = items
    st.session_state["organizer_name"] = selected_organizer.name
    st.session_state["last_run_log"] = logs
    st.session_state["analysis_mode"] = analysis_mode

items = st.session_state.get("items", [])
if not items:
    st.info("Run analysis to generate the ranked client-impact report.")
else:
    st.success(
        f"Showing results for {st.session_state.get('organizer_name', selected_organizer.name)} "
        f"({st.session_state.get('analysis_mode', analysis_mode)})"
    )
    with st.expander("Last run log", expanded=False):
        st.code("\n".join(st.session_state.get("last_run_log", [])), language="text")
    for idx, item in enumerate(items, start=1):
        with st.expander(f"{idx}. {item.citation} · score {item.impact_score:.2f}", expanded=idx <= 3):
            st.write(item.client_impact)
            st.write(item.change_summary)
            st.caption(f"Triggered by: {', '.join(item.triggered_by)}")
            left, right = st.columns(2)
            with left:
                st.subheader("Report note")
                st.write(item.client_impact)
            with right:
                st.subheader("Cited bill text")
                st.text_area("Bill text", item.bill_text, height=260, label_visibility="collapsed")

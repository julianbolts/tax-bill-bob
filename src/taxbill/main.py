"""CLI entrypoint for the local tax bill impact analyzer."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from taxbill.impact.report import aggregate, render_text
from taxbill.impact.scorer import fallback_item, score_chunk
from taxbill.ingest.bill_parser import parse_bill
from taxbill.ingest.organizer import load_organizer
from taxbill.llm.client import LLM
from taxbill.models.flags import flag_query
from taxbill.models.schemas import ImpactItem, RetrievedChunk
from taxbill.rag.registry import get_strategy
from taxbill.settings import load_settings


@dataclass
class Candidate:
    chunk: RetrievedChunk
    triggered_by: set[str] = field(default_factory=set)


ProgressCallback = Callable[[str], None]


def _emit(progress: ProgressCallback | None, message: str) -> None:
    if progress:
        progress(message)


def _duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, remainder = divmod(seconds, 60)
    return f"{int(minutes)}m {remainder:.1f}s"


def build_report(
    organizer_path: str | Path | None = None,
    progress: ProgressCallback | None = None,
    use_llm: bool = True,
    max_candidates: int | None = None,
    ranking_workers: int | None = None,
    use_cache: bool = True,
    refresh_cache: bool = False,
) -> list[ImpactItem]:
    overall_start = time.perf_counter()
    cfg = load_settings()
    cfg.paths.db.parent.mkdir(parents=True, exist_ok=True)

    candidate_limit = max_candidates or cfg.impact.max_candidates
    worker_limit = ranking_workers or cfg.impact.ranking_workers
    active_organizer = Path(organizer_path or cfg.paths.organizer)
    cache_path = _report_cache_path(cfg, active_organizer, use_llm, candidate_limit)
    _emit(
        progress,
        f"Loaded config: strategy={cfg.rag.strategy}, top_k={cfg.rag.top_k}, "
        f"max_candidates={candidate_limit}, ranking_workers={worker_limit}",
    )
    if use_cache and not refresh_cache and cache_path.exists():
        cache_start = time.perf_counter()
        items = _read_report_cache(cache_path)
        _emit(progress, f"Cache hit: {cache_path}")
        _emit(progress, f"Loaded {len(items)} cached report items in {_duration(time.perf_counter() - cache_start)}")
        _emit(progress, f"Overall run completed in {_duration(time.perf_counter() - overall_start)}")
        return items
    if use_cache:
        _emit(progress, f"Cache miss: {cache_path}")
    if refresh_cache:
        _emit(progress, "Refresh requested; ignoring any existing cached report")

    _emit(progress, f"Parsing bill XML: {cfg.paths.bill_xml}")
    phase_start = time.perf_counter()
    provisions = parse_bill(cfg.paths.bill_xml)
    _emit(progress, f"Parsed {len(provisions)} bill provisions in {_duration(time.perf_counter() - phase_start)}")

    _emit(progress, f"Loading organizer: {active_organizer}")
    phase_start = time.perf_counter()
    client = load_organizer(active_organizer)
    _emit(progress, f"Loaded client flags in {_duration(time.perf_counter() - phase_start)}: {', '.join(client.flags)}")

    _emit(progress, f"Creating RAG strategy: {cfg.rag.strategy}")
    strategy = get_strategy(cfg)
    llm = LLM(
        model=cfg.llm.model,
        embedding_model=cfg.llm.embedding_model,
        base_url=cfg.llm.base_url,
    )

    try:
        _emit(progress, "Indexing/reusing retrieval layer")
        phase_start = time.perf_counter()
        strategy.index(provisions)
        _emit(progress, f"Index step completed in {_duration(time.perf_counter() - phase_start)}")
        index_status = getattr(strategy, "index_status", None)
        if index_status:
            _emit(progress, f"Index status: {index_status}")
        graph_error = getattr(strategy, "graph_error", None)
        if graph_error:
            _emit(progress, f"Graph expansion unavailable: {graph_error}")
        else:
            _emit(progress, "Graph expansion available")

        candidates: dict[str, Candidate] = {}
        retrieval_start = time.perf_counter()
        for idx, flag in enumerate(client.flags, start=1):
            flag_start = time.perf_counter()
            _emit(progress, f"Retrieving for flag {idx}/{len(client.flags)}: {flag}")
            chunks = strategy.retrieve(flag_query(flag), client, cfg.rag.top_k)
            _emit(progress, f"Retrieved {len(chunks)} chunks for {flag} in {_duration(time.perf_counter() - flag_start)}")
            for chunk in chunks:
                existing = candidates.get(chunk.provision_id)
                if existing is None or chunk.score > existing.chunk.score:
                    merged_flags = ({flag} if existing is None else existing.triggered_by | {flag})
                    candidates[chunk.provision_id] = Candidate(chunk=chunk, triggered_by=merged_flags)
                else:
                    existing.triggered_by.add(flag)
        _emit(progress, f"Retrieval completed in {_duration(time.perf_counter() - retrieval_start)}")

        ranked_candidates = sorted(
            candidates.values(),
            key=lambda c: c.chunk.score,
            reverse=True,
        )[:candidate_limit]
        _emit(progress, f"Deduped to {len(candidates)} candidate provisions")
        if use_llm:
            _emit(progress, f"Ranking top {len(ranked_candidates)} candidates with {cfg.llm.model}")
        else:
            _emit(progress, f"Building fast retrieval-ranked report for top {len(ranked_candidates)} candidates")

        items = []
        if use_llm and ranked_candidates:
            ranking_start = time.perf_counter()
            workers = min(max(1, worker_limit), len(ranked_candidates))
            _emit(progress, f"Using {workers} parallel Gemma worker(s)")
            if workers == 1:
                for idx, candidate in enumerate(ranked_candidates, start=1):
                    citation = candidate.chunk.citation
                    flags = ", ".join(sorted(candidate.triggered_by))
                    _emit(progress, f"Ranking candidate {idx}/{len(ranked_candidates)}: {citation} ({flags})")
                    candidate_start = time.perf_counter()
                    item = score_chunk(llm, client, candidate.chunk, sorted(candidate.triggered_by))
                    items.append(item)
                    _emit(
                        progress,
                        f"Finished candidate {idx}/{len(ranked_candidates)}: {citation} "
                        f"score={item.impact_score:.2f} duration={_duration(time.perf_counter() - candidate_start)}",
                    )
            else:
                with ThreadPoolExecutor(max_workers=workers) as executor:
                    futures = {}
                    for idx, candidate in enumerate(ranked_candidates, start=1):
                        citation = candidate.chunk.citation
                        flags = ", ".join(sorted(candidate.triggered_by))
                        _emit(progress, f"Submitting candidate {idx}/{len(ranked_candidates)}: {citation} ({flags})")
                        future = executor.submit(
                            _score_candidate_with_new_llm,
                            cfg.llm.model,
                            cfg.llm.embedding_model,
                            cfg.llm.base_url,
                            client,
                            candidate,
                        )
                        futures[future] = (idx, candidate, time.perf_counter())

                    finished = 0
                    for future in as_completed(futures):
                        idx, candidate, candidate_start = futures[future]
                        finished += 1
                        item = future.result()
                        items.append(item)
                        _emit(
                            progress,
                            f"Finished candidate {idx}/{len(ranked_candidates)} "
                            f"({finished}/{len(ranked_candidates)} complete): "
                            f"{candidate.chunk.citation} score={item.impact_score:.2f} "
                            f"duration={_duration(time.perf_counter() - candidate_start)}",
                        )
            _emit(progress, f"Gemma ranking completed in {_duration(time.perf_counter() - ranking_start)}")
        else:
            fast_start = time.perf_counter()
            for idx, candidate in enumerate(ranked_candidates, start=1):
                citation = candidate.chunk.citation
                flags = ", ".join(sorted(candidate.triggered_by))
                candidate_start = time.perf_counter()
                _emit(progress, f"Summarizing candidate {idx}/{len(ranked_candidates)}: {citation} ({flags})")
                item = fallback_item(client, candidate.chunk, sorted(candidate.triggered_by))
                items.append(item)
                _emit(
                    progress,
                    f"Finished candidate {idx}/{len(ranked_candidates)}: {citation} "
                    f"score={item.impact_score:.2f} duration={_duration(time.perf_counter() - candidate_start)}",
                )
            _emit(progress, f"Fast report construction completed in {_duration(time.perf_counter() - fast_start)}")

        phase_start = time.perf_counter()
        report = aggregate(items, cfg.impact.min_score)
        _emit(progress, f"Aggregated final report in {_duration(time.perf_counter() - phase_start)}")
        _emit(progress, f"Final report has {len(report)} items after threshold/dedupe")
        if use_cache:
            cache_start = time.perf_counter()
            _write_report_cache(cache_path, report)
            _emit(progress, f"Wrote report cache in {_duration(time.perf_counter() - cache_start)}: {cache_path}")
        _emit(progress, f"Overall run completed in {_duration(time.perf_counter() - overall_start)}")
        return report
    finally:
        _emit(progress, f"Closing RAG strategy at {_duration(time.perf_counter() - overall_start)}")
        strategy.close()


def smoke_rag(organizer_path: str | Path | None = None, flags: list[str] | None = None) -> str:
    cfg = load_settings()
    cfg.paths.db.parent.mkdir(parents=True, exist_ok=True)

    provisions = parse_bill(cfg.paths.bill_xml)
    client = load_organizer(organizer_path or cfg.paths.organizer)
    strategy = get_strategy(cfg)
    flags_to_check = flags or client.flags[:5]

    lines = [
        "RAG smoke check",
        f"strategy: {cfg.rag.strategy}",
        f"bill provisions: {len(provisions)}",
        f"organizer: {organizer_path or cfg.paths.organizer}",
        f"client flags: {', '.join(client.flags)}",
        "",
    ]

    try:
        strategy.index(provisions)
        index_status = getattr(strategy, "index_status", None)
        if index_status:
            lines.append(f"index status: {index_status}")
        graph_error = getattr(strategy, "graph_error", None)
        if graph_error:
            lines.append(f"graph expansion: unavailable ({graph_error})")
            lines.append("seed retrieval: available")
        else:
            lines.append("graph expansion: available")
        lines.append("")

        for flag in flags_to_check:
            hits = strategy.retrieve(flag_query(flag), client, min(cfg.rag.top_k, 5))
            lines.append(f"{flag} -> {len(hits)} hits")
            for hit in hits[:5]:
                snippet = " ".join(hit.text.split())[:120]
                lines.append(f"  - {hit.citation} score={hit.score:.2f} {snippet}")
            lines.append("")
    finally:
        strategy.close()

    return "\n".join(lines)


def _score_candidate_with_new_llm(
    model: str,
    embedding_model: str,
    base_url: str,
    client,
    candidate: Candidate,
) -> ImpactItem:
    llm = LLM(model=model, embedding_model=embedding_model, base_url=base_url)
    return score_chunk(llm, client, candidate.chunk, sorted(candidate.triggered_by))


def _report_cache_path(cfg, organizer_path: Path, use_llm: bool, candidate_limit: int) -> Path:
    digest = hashlib.sha256()
    digest.update(cfg.paths.bill_xml.read_bytes())
    digest.update(b"\0organizer\0")
    digest.update(organizer_path.read_bytes())
    digest.update(b"\0settings\0")
    payload = {
        "strategy": cfg.rag.strategy,
        "top_k": cfg.rag.top_k,
        "graph_hops": cfg.rag.graphrag_neo4j.hops,
        "graph_seed_limit": cfg.rag.graphrag_neo4j.seed_limit,
        "use_llm": use_llm,
        "model": cfg.llm.model if use_llm else "fast",
        "candidate_limit": candidate_limit,
        "min_score": cfg.impact.min_score,
    }
    digest.update(json.dumps(payload, sort_keys=True).encode("utf-8"))
    return cfg.paths.db.parent / "cache" / f"report-{digest.hexdigest()[:16]}.json"


def _read_report_cache(path: Path) -> list[ImpactItem]:
    data = json.loads(path.read_text())
    return [ImpactItem.model_validate(item) for item in data["items"]]


def _write_report_cache(path: Path, items: list[ImpactItem]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp")
    payload = {"items": [item.model_dump(mode="json") for item in items]}
    tmp_path.write_text(json.dumps(payload, indent=2))
    tmp_path.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Tax bill client-impact analyzer")
    parser.add_argument("--organizer", help="Path to a client organizer JSON file")
    parser.add_argument("--smoke-rag", action="store_true", help="Test RAG setup without calling the LLM")
    parser.add_argument("--flag", action="append", help="Flag to retrieve during --smoke-rag; repeatable")
    parser.add_argument("--fast", action="store_true", help="Build report from retrieval-ranked candidates without LLM ranking")
    parser.add_argument("--max-candidates", type=int, help="Override impact.max_candidates for this run")
    parser.add_argument("--ranking-workers", type=int, help="Override impact.ranking_workers for this run")
    parser.add_argument("--no-cache", action="store_true", help="Do not read or write cached reports")
    parser.add_argument("--refresh-cache", action="store_true", help="Recompute and overwrite the cached report")
    args = parser.parse_args()

    if args.smoke_rag:
        print(smoke_rag(args.organizer, args.flag))
    else:
        print(
            render_text(
                build_report(
                    args.organizer,
                    use_llm=not args.fast,
                    max_candidates=args.max_candidates,
                    ranking_workers=args.ranking_workers,
                    use_cache=not args.no_cache,
                    refresh_cache=args.refresh_cache,
                )
            )
        )


if __name__ == "__main__":
    main()

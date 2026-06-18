"""Validated configuration for the local demo app."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


ROOT = Path(__file__).resolve().parents[2]


class BaselineVectorConfig(BaseModel):
    embedding_model: str = "nomic-embed-text"


class HybridConfig(BaseModel):
    embedding_model: str = "nomic-embed-text"
    fusion: str = "rrf"


class GraphRagNeo4jConfig(BaseModel):
    uri: str = "bolt://localhost:7687"
    user: str = "neo4j"
    password: str = ""
    hops: int = Field(default=2, ge=0, le=5)
    seed_limit: int = Field(default=12, ge=1, le=50)


class TemporalConfig(BaseModel):
    embedding_model: str = "nomic-embed-text"


class RagConfig(BaseModel):
    strategy: Literal["baseline_vector", "hybrid", "graphrag_neo4j", "temporal"] = "graphrag_neo4j"
    top_k: int = Field(default=8, ge=1, le=50)
    baseline_vector: BaselineVectorConfig = Field(default_factory=BaselineVectorConfig)
    hybrid: HybridConfig = Field(default_factory=HybridConfig)
    graphrag_neo4j: GraphRagNeo4jConfig = Field(default_factory=GraphRagNeo4jConfig)
    temporal: TemporalConfig = Field(default_factory=TemporalConfig)


class LLMConfig(BaseModel):
    base_url: str = "http://localhost:11434"
    model: str = "gemma4:12b"
    embedding_model: str = "nomic-embed-text"


class RerankerConfig(BaseModel):
    model: str = "BAAI/bge-reranker-v2-m3"
    enabled: bool = False


class ImpactConfig(BaseModel):
    min_score: float = Field(default=0.15, ge=0.0, le=1.0)
    max_candidates: int = Field(default=18, ge=1, le=100)
    ranking_workers: int = Field(default=2, ge=1, le=8)


class PathsConfig(BaseModel):
    bill_xml: Path = Path("data/bills/bill.xml")
    organizer: Path = Path("data/organizers/sample_client.json")
    db: Path = Path("data/taxbill.db")


class Settings(BaseModel):
    rag: RagConfig = Field(default_factory=RagConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    reranker: RerankerConfig = Field(default_factory=RerankerConfig)
    impact: ImpactConfig = Field(default_factory=ImpactConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)


def _expand_env(value):
    if isinstance(value, str):
        return os.path.expandvars(value)
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env(v) for v in value]
    return value


def _resolve_paths(settings: Settings) -> Settings:
    paths = settings.paths
    for field in ("bill_xml", "organizer", "db"):
        path = getattr(paths, field)
        if not path.is_absolute():
            setattr(paths, field, ROOT / path)
    return settings


def load_settings(config_path: str | Path = "config/config.yaml") -> Settings:
    path = Path(config_path)
    if not path.is_absolute():
        path = ROOT / path
    data = yaml.safe_load(path.read_text()) or {}
    return _resolve_paths(Settings.model_validate(_expand_env(data)))

"""Strategy registry.

Maps the `rag.strategy` config string to a constructed strategy instance.

Note the *lazy* imports inside each branch. This matters: it means selecting the
`hybrid` strategy never imports the Neo4j driver, so a teammate who hasn't
started the Neo4j container can still run the embedded path. Adding a new
technique is two steps — create its package, add a branch here — and nothing
else in the app changes.
"""

from taxbill.rag.base import RAGStrategy


def get_strategy(cfg) -> RAGStrategy:
    """Construct the active strategy from settings.

    `cfg` is the validated settings object; `cfg.rag.strategy` selects which
    branch runs, and each branch reads only its own sub-block of config.
    """
    name = cfg.rag.strategy

    if name == "hybrid":
        from taxbill.rag.hybrid.strategy import HybridStrategy
        return HybridStrategy(cfg)

    if name == "baseline_vector":
        from taxbill.rag.baseline_vector.strategy import BaselineVectorStrategy
        return BaselineVectorStrategy(cfg)

    if name == "graphrag_neo4j":
        from taxbill.rag.graphrag_neo4j.strategy import GraphRagNeo4jStrategy
        return GraphRagNeo4jStrategy(cfg)

    if name == "temporal":
        from taxbill.rag.temporal.strategy import TemporalStrategy
        return TemporalStrategy(cfg)

    raise ValueError(
        f"unknown rag.strategy: {name!r}. "
        f"Expected one of: hybrid, baseline_vector, graphrag_neo4j, temporal."
    )

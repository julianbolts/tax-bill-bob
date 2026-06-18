"""Neo4j helpers for the graphRAG strategy."""

from __future__ import annotations

from taxbill.models.schemas import Provision


class Neo4jStore:
    def __init__(self, uri: str, user: str, password: str):
        from neo4j import GraphDatabase

        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    def reset_and_load(self, provisions: list[Provision]) -> None:
        with self.driver.session() as session:
            session.run("MATCH (n) DETACH DELETE n")
            session.run(
                "CREATE CONSTRAINT provision_id IF NOT EXISTS "
                "FOR (p:Provision) REQUIRE p.provision_id IS UNIQUE"
            )
            for prov in provisions:
                session.run(
                    """
                    MERGE (p:Provision {provision_id: $provision_id})
                    SET p.citation = $citation,
                        p.heading = $heading,
                        p.text = $text
                    """,
                    provision_id=prov.provision_id,
                    citation=prov.citation,
                    heading=prov.heading,
                    text=prov.text,
                )
            for prov in provisions:
                for target in prov.refs:
                    self._edge(session, prov.provision_id, target, "REFS")
                for target in prov.amends:
                    self._edge(session, prov.provision_id, target, "AMENDS")
            session.run(
                """
                MERGE (m:IndexMetadata {key: 'bill'})
                SET m.provision_count = $provision_count
                """,
                provision_count=len(provisions),
            )

    def is_loaded(self, provision_count: int) -> bool:
        with self.driver.session() as session:
            row = session.run(
                """
                MATCH (p:Provision)
                WITH count(p) AS count
                OPTIONAL MATCH (m:IndexMetadata {key: 'bill'})
                RETURN count, m.provision_count AS provision_count
                """
            ).single()
            return bool(
                row
                and row["count"] == provision_count
                and row["provision_count"] == provision_count
            )

    def _edge(self, session, source: str, target: str, rel_type: str) -> None:
        session.run(
            f"""
            MATCH (s:Provision {{provision_id: $source}})
            OPTIONAL MATCH (p:Provision {{provision_id: $target}})
            FOREACH (_ IN CASE WHEN p IS NULL THEN [] ELSE [1] END |
                MERGE (s)-[:{rel_type}]->(p)
            )
            WITH s, p
            WHERE p IS NULL
            MERGE (t:Target {{target: $target}})
            MERGE (s)-[:{rel_type}]->(t)
            """,
            source=source,
            target=target,
        )

    def expand(self, seed_ids: list[str], hops: int) -> list[str]:
        if not seed_ids or hops <= 0:
            return seed_ids
        hops = max(1, min(int(hops), 5))
        with self.driver.session() as session:
            rows = session.run(
                f"""
                MATCH (seed:Provision)
                WHERE seed.provision_id IN $seed_ids
                OPTIONAL MATCH (seed)-[:REFS|AMENDS*1..{hops}]-(near)
                WITH collect(seed.provision_id) + collect(near.provision_id) AS ids
                UNWIND ids AS id
                WITH DISTINCT id
                WHERE id IS NOT NULL
                RETURN id
                """,
                seed_ids=seed_ids,
            )
            return [r["id"] for r in rows]

    def close(self) -> None:
        self.driver.close()

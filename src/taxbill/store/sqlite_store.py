"""SQLite-backed store: one file, three retrieval modalities.

This store holds the parsed provisions plus two indexes over them:

  * an FTS5 table for BM25 keyword search (exact section/term matching), and
  * a `sqlite-vec` virtual table for semantic vector search.

The key design choice is the *join key*. `sqlite-vec`'s virtual table is a poor
home for rich text, so we keep an ordinary `provisions` table whose integer
`rowid` is the canonical id, and we make the vector table share that same
`rowid`. A nearest-neighbour search returns `(rowid, distance)`; we join back to
`provisions` to recover the citation and text. This is the durable pattern —
avoid the temptation to store text columns inside the vector table.
"""

import sqlite3
from datetime import datetime, timezone

from taxbill.models.schemas import Provision

try:
    import sqlite_vec
except ModuleNotFoundError:  # pragma: no cover - depends on local install
    sqlite_vec = None


class SQLiteStore:
    def __init__(self, db_path: str, embedding_dim: int = 768):
        # nomic-embed-text produces 768-dim vectors; override if you swap models.
        self.embedding_dim = embedding_dim
        self.db = sqlite3.connect(db_path)
        self.vector_enabled = sqlite_vec is not None and hasattr(self.db, "enable_load_extension")
        if self.vector_enabled:
            self.db.enable_load_extension(True)
            sqlite_vec.load(self.db)
            self.db.enable_load_extension(False)
        self._create_schema()

    def _create_schema(self) -> None:
        # The base table. rowid is implicit and is our join key everywhere.
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS provisions (
                provision_id TEXT UNIQUE,
                citation     TEXT,
                heading      TEXT,
                text         TEXT
            )
        """)
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS provision_edges (
                source_id TEXT,
                target    TEXT,
                edge_type TEXT,
                UNIQUE(source_id, target, edge_type)
            )
        """)
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS index_metadata (
                key   TEXT PRIMARY KEY,
                value TEXT
            )
        """)
        # FTS5 for keyword/BM25. provision_id is stored but not indexed.
        self.db.execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS fts_provisions
            USING fts5(provision_id UNINDEXED, text)
        """)
        if self.vector_enabled:
            self.db.execute(f"""
                CREATE VIRTUAL TABLE IF NOT EXISTS vec_provisions
                USING vec0(embedding float[{self.embedding_dim}])
            """)
        self.db.commit()

    def reset(self) -> None:
        """Drop all rows so re-ingesting is idempotent (the index() contract)."""
        for t in ("provisions", "provision_edges", "fts_provisions"):
            self.db.execute(f"DELETE FROM {t}")
        if self.vector_enabled:
            self.db.execute("DELETE FROM vec_provisions")
        self.db.execute("DELETE FROM index_metadata")
        self.db.commit()

    def add_provisions(self, provisions: list[Provision], embeddings: list[list[float]] | None = None) -> None:
        """Insert provisions and their embeddings, keeping all three tables on
        the same rowid."""
        embeddings = embeddings or []
        for idx, prov in enumerate(provisions):
            cur = self.db.execute(
                "INSERT INTO provisions (provision_id, citation, heading, text) VALUES (?,?,?,?)",
                (prov.provision_id, prov.citation, prov.heading, prov.text),
            )
            rowid = cur.lastrowid
            # Reuse the SAME rowid in the FTS and vector tables so all three align.
            self.db.execute(
                "INSERT INTO fts_provisions (rowid, provision_id, text) VALUES (?,?,?)",
                (rowid, prov.provision_id, f"{prov.heading} {prov.text}"),
            )
            for ref in prov.refs:
                self.db.execute(
                    "INSERT OR IGNORE INTO provision_edges (source_id, target, edge_type) VALUES (?,?,?)",
                    (prov.provision_id, ref, "ref"),
                )
            for amend in prov.amends:
                self.db.execute(
                    "INSERT OR IGNORE INTO provision_edges (source_id, target, edge_type) VALUES (?,?,?)",
                    (prov.provision_id, amend, "amends"),
                )
            if self.vector_enabled and idx < len(embeddings):
                self.db.execute(
                    "INSERT INTO vec_provisions (rowid, embedding) VALUES (?,?)",
                    (rowid, sqlite_vec.serialize_float32(embeddings[idx])),
                )
        self.db.commit()

    def mark_indexed(self, corpus_key: str, provision_count: int) -> None:
        now = datetime.now(timezone.utc).isoformat()
        rows = {
            "corpus_key": corpus_key,
            "provision_count": str(provision_count),
            "indexed_at": now,
        }
        for key, value in rows.items():
            self.db.execute(
                "INSERT OR REPLACE INTO index_metadata (key, value) VALUES (?, ?)",
                (key, value),
            )
        self.db.commit()

    def is_indexed(self, corpus_key: str, provision_count: int) -> bool:
        rows = dict(self.db.execute("SELECT key, value FROM index_metadata").fetchall())
        if rows.get("corpus_key") != corpus_key:
            return False
        if rows.get("provision_count") != str(provision_count):
            return False
        count = self.db.execute("SELECT COUNT(*) FROM provisions").fetchone()[0]
        fts_count = self.db.execute("SELECT COUNT(*) FROM fts_provisions").fetchone()[0]
        return count == provision_count and fts_count == provision_count

    def vector_search(self, query_embedding: list[float], k: int) -> list[tuple[int, float]]:
        """Return (rowid, distance) for the k nearest provisions. Lower distance
        is closer/better."""
        if not self.vector_enabled:
            raise RuntimeError("sqlite-vec is not installed; vector search is unavailable")
        rows = self.db.execute(
            """
            SELECT rowid, distance
            FROM vec_provisions
            WHERE embedding MATCH ?
            ORDER BY distance
            LIMIT ?
            """,
            (sqlite_vec.serialize_float32(query_embedding), k),
        ).fetchall()
        return [(r[0], r[1]) for r in rows]

    def keyword_search(self, query: str, k: int) -> list[tuple[int, float]]:
        """Return (rowid, bm25_score) for the top k keyword matches. Note BM25 in
        SQLite is *more negative = better*, so callers should rank ascending."""
        safe_query = _fts_query(query)
        rows = self.db.execute(
            """
            SELECT rowid, bm25(fts_provisions) AS score
            FROM fts_provisions
            WHERE fts_provisions MATCH ?
            ORDER BY score
            LIMIT ?
            """,
            (safe_query, k),
        ).fetchall()
        return [(r[0], r[1]) for r in rows]

    def get(self, rowid: int) -> dict:
        """Recover the full provision record from a rowid."""
        r = self.db.execute(
            "SELECT provision_id, citation, heading, text FROM provisions WHERE rowid = ?",
            (rowid,),
        ).fetchone()
        return {"provision_id": r[0], "citation": r[1], "heading": r[2], "text": r[3]}

    def get_by_provision_id(self, provision_id: str) -> dict | None:
        r = self.db.execute(
            "SELECT rowid, provision_id, citation, heading, text FROM provisions WHERE provision_id = ?",
            (provision_id,),
        ).fetchone()
        if not r:
            return None
        return {"rowid": r[0], "provision_id": r[1], "citation": r[2], "heading": r[3], "text": r[4]}

    def all_provisions(self) -> list[dict]:
        rows = self.db.execute(
            "SELECT rowid, provision_id, citation, heading, text FROM provisions ORDER BY rowid"
        ).fetchall()
        return [
            {"rowid": r[0], "provision_id": r[1], "citation": r[2], "heading": r[3], "text": r[4]}
            for r in rows
        ]

    def edges(self) -> list[tuple[str, str, str]]:
        return self.db.execute(
            "SELECT source_id, target, edge_type FROM provision_edges"
        ).fetchall()

    def close(self) -> None:
        self.db.close()


def _fts_query(query: str) -> str:
    tokens = [t for t in query.replace('"', " ").split() if t]
    if not tokens:
        return '""'
    return " OR ".join(f'"{t}"' for t in tokens[:20])

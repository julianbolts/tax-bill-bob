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
import sqlite_vec
from taxbill.models.schemas import Provision


class SQLiteStore:
    def __init__(self, db_path: str, embedding_dim: int = 768):
        # nomic-embed-text produces 768-dim vectors; override if you swap models.
        self.embedding_dim = embedding_dim
        self.db = sqlite3.connect(db_path)
        # sqlite-vec ships as a loadable extension.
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
        # FTS5 for keyword/BM25. provision_id is stored but not indexed.
        self.db.execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS fts_provisions
            USING fts5(provision_id UNINDEXED, text)
        """)
        # sqlite-vec virtual table. We bind its rowid to provisions.rowid below.
        self.db.execute(f"""
            CREATE VIRTUAL TABLE IF NOT EXISTS vec_provisions
            USING vec0(embedding float[{self.embedding_dim}])
        """)
        self.db.commit()

    def reset(self) -> None:
        """Drop all rows so re-ingesting is idempotent (the index() contract)."""
        for t in ("provisions", "fts_provisions", "vec_provisions"):
            self.db.execute(f"DELETE FROM {t}")
        self.db.commit()

    def add_provisions(self, provisions: list[Provision], embeddings: list[list[float]]) -> None:
        """Insert provisions and their embeddings, keeping all three tables on
        the same rowid."""
        for prov, emb in zip(provisions, embeddings):
            cur = self.db.execute(
                "INSERT INTO provisions (provision_id, citation, heading, text) VALUES (?,?,?,?)",
                (prov.provision_id, prov.citation, prov.heading, prov.text),
            )
            rowid = cur.lastrowid
            # Reuse the SAME rowid in the FTS and vector tables so all three align.
            self.db.execute(
                "INSERT INTO fts_provisions (rowid, provision_id, text) VALUES (?,?,?)",
                (rowid, prov.provision_id, prov.text),
            )
            self.db.execute(
                "INSERT INTO vec_provisions (rowid, embedding) VALUES (?,?)",
                (rowid, sqlite_vec.serialize_float32(emb)),
            )
        self.db.commit()

    def vector_search(self, query_embedding: list[float], k: int) -> list[tuple[int, float]]:
        """Return (rowid, distance) for the k nearest provisions. Lower distance
        is closer/better."""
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
        rows = self.db.execute(
            """
            SELECT rowid, bm25(fts_provisions) AS score
            FROM fts_provisions
            WHERE fts_provisions MATCH ?
            ORDER BY score
            LIMIT ?
            """,
            (query, k),
        ).fetchall()
        return [(r[0], r[1]) for r in rows]

    def get(self, rowid: int) -> dict:
        """Recover the full provision record from a rowid."""
        r = self.db.execute(
            "SELECT provision_id, citation, heading, text FROM provisions WHERE rowid = ?",
            (rowid,),
        ).fetchone()
        return {"provision_id": r[0], "citation": r[1], "heading": r[2], "text": r[3]}

    def close(self) -> None:
        self.db.close()

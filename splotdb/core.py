"""SQLite-backed vector, lexical and evidence-relationship retrieval prototype."""

from __future__ import annotations

import hashlib
import heapq
from functools import wraps
import json
import math
from pathlib import Path
import re
import sqlite3
import struct
from typing import Any, Iterable, Mapping

from .hnsw import HNSWIndex


_COLLECTION_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")


def _snapshot_read(method):
    """Keep multi-statement reads consistent with concurrent WAL writers."""
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        # SAVEPOINT nests safely when hybrid search calls approximate search.
        self._conn.execute('SAVEPOINT splotdb_read')
        try:
            return method(self, *args, **kwargs)
        finally:
            self._conn.execute('RELEASE SAVEPOINT splotdb_read')
    return wrapped


def _identifier(value: str, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > 256:
        raise ValueError(f"{label} must be a non-empty string of at most 256 characters")
    return value


def _collection_name(value: str) -> str:
    if not isinstance(value, str) or not _COLLECTION_PATTERN.fullmatch(value):
        raise ValueError("Collection name must start with a letter and contain 1-64 letters, digits, _ or -")
    return value


def _metadata(value: Mapping[str, Any] | None) -> str:
    if value is None:
        return "{}"
    if not isinstance(value, Mapping) or any(not isinstance(k, str) for k in value):
        raise ValueError("Metadata must be a JSON-compatible object with string keys")
    try:
        return json.dumps(dict(value), ensure_ascii=False, allow_nan=False, sort_keys=True)
    except (ValueError, TypeError) as exc:
        raise ValueError("Metadata must be JSON serializable and contain finite numbers") from exc


class HNSWIndexMissing(LookupError):
    """No persisted HNSW graph exists for the collection."""


class HNSWIndexStale(RuntimeError):
    """The persisted HNSW graph predates the collection's current revision."""


# Graph boosts need an explicit, allow-listed verification status (C8).
_VERIFIED_EDGE = frozenset({"curated", "verified"})


def _where(value: Mapping[str, Any] | None) -> dict[str, Any] | None:
    # Normalise through JSON so tuples compare as stored lists.
    return None if value is None else json.loads(_metadata(value))


def _json_eq(a: Any, b: Any) -> bool:
    # JSON-type strict: true != 1 and false != 0 at every nesting level.
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_json_eq(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(map(_json_eq, a, b))
    if isinstance(a, (dict, list)) or isinstance(b, (dict, list)):
        return False
    return a == b


def _matches_metadata(metadata: Mapping[str, Any], where: Mapping[str, Any] | None) -> bool:
    # An absent field is distinct from an explicitly stored JSON null.
    return where is None or all(key in metadata and _json_eq(metadata[key], value) for key, value in where.items())


def _materialise(embedding: Iterable[float]) -> Any:
    # One-shot iterators must survive an ANN -> exact fallback (C2).
    if isinstance(embedding, (str, bytes, dict)):
        return embedding
    try:
        return list(embedding)
    except TypeError as exc:
        raise ValueError("Embedding must be iterable") from exc


def _unit_embedding(embedding: Iterable[float], dimensions: int) -> bytes:
    if isinstance(embedding, (str, bytes, dict)):
        raise ValueError("Embedding must be a sequence of finite numbers")
    try:
        values = list(embedding)
    except TypeError as exc:
        raise ValueError("Embedding must be iterable") from exc
    if len(values) != dimensions:
        raise ValueError(f"Embedding must contain exactly {dimensions} numbers")
    if any(isinstance(v, (str, bytes, bool)) for v in values):
        raise ValueError("Embedding must contain numbers, not strings or booleans")
    try:
        numeric = [float(v) for v in values]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Embedding must contain finite numbers") from exc
    if not all(math.isfinite(v) for v in numeric):
        raise ValueError("Embedding must contain finite numbers")
    # Scale first to avoid overflow when computing the norm of large inputs.
    scale = max(abs(v) for v in numeric)
    if scale == 0:
        raise ValueError("Zero-length embedding cannot be compared using cosine similarity")
    scaled = [v / scale for v in numeric]
    length = math.sqrt(math.fsum(v * v for v in scaled))
    return struct.pack(f"<{dimensions}f", *(v / length for v in scaled))


def embedding_space_id(model: str, dimensions: int, normalize: bool = True) -> str:
    """Canonical embedding-space identifier shared by index writers and query readers."""
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a non-empty string")
    if isinstance(dimensions, bool) or not isinstance(dimensions, int) or dimensions < 1:
        raise ValueError("dimensions must be a positive integer")
    return f"{model.strip()}#dim={dimensions};norm={'l2' if normalize else 'none'}"


def _unpack(blob: bytes, dimensions: int) -> tuple[float, ...]:
    return struct.unpack(f"<{dimensions}f", blob)


class SplotDB:
    """Persistent local database. Share across threads only with an external lock."""

    def __init__(self, path: str | Path = "splot.db", *, allow_cross_thread: bool = False) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), timeout=15, check_same_thread=not allow_cross_thread)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.execute("PRAGMA busy_timeout = 15000")
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._hnsw_cache: dict[str, tuple[int, int, HNSWIndex]] = {}
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS collections (
                name TEXT PRIMARY KEY,
                dimensions INTEGER NOT NULL CHECK(dimensions BETWEEN 1 AND 4096),
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                embedding_space TEXT
            );
            CREATE TABLE IF NOT EXISTS documents (
                collection TEXT NOT NULL,
                id TEXT NOT NULL,
                text TEXT NOT NULL,
                metadata TEXT NOT NULL,
                vector BLOB NOT NULL,
                content_sha256 TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (collection, id),
                FOREIGN KEY (collection) REFERENCES collections(name) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS links (
                collection TEXT NOT NULL,
                source_id TEXT NOT NULL,
                target_id TEXT NOT NULL,
                relation TEXT NOT NULL,
                properties TEXT NOT NULL DEFAULT '{}',
                source_sha256 TEXT,
                target_sha256 TEXT,
                PRIMARY KEY (collection, source_id, target_id, relation),
                FOREIGN KEY (collection, source_id)
                    REFERENCES documents(collection, id) ON DELETE CASCADE,
                FOREIGN KEY (collection, target_id)
                    REFERENCES documents(collection, id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS documents_collection_idx ON documents(collection);
            CREATE INDEX IF NOT EXISTS links_target_idx ON links(collection, target_id);
            CREATE TABLE IF NOT EXISTS hnsw_indexes (
                collection TEXT PRIMARY KEY,
                revision INTEGER NOT NULL,
                generation INTEGER NOT NULL DEFAULT 0,
                graph BLOB NOT NULL,
                built_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (collection) REFERENCES collections(name) ON DELETE CASCADE
            );
            """
        )
        # Migrate databases created by SplotDB 0.1-0.2 without losing their data.
        # v0.3 provenance columns; legacy rows stay NULL (unknown, not stale).
        for table, column, ddl in (("collections", "revision", "INTEGER NOT NULL DEFAULT 0"),
                                   ("documents", "content_sha256", "TEXT"),
                                   ("collections", "embedding_space", "TEXT"),
                                   ("links", "source_sha256", "TEXT"), ("links", "target_sha256", "TEXT"),
                                   ("hnsw_indexes", "generation", "INTEGER NOT NULL DEFAULT 0")):
            self._add_column(table, column, ddl)
        # Any rebuild bumps the generation, also when an older SplotDB rewrites the graph without it (C3).
        self._conn.execute(
            """CREATE TRIGGER IF NOT EXISTS hnsw_generation_bump AFTER UPDATE OF graph ON hnsw_indexes
               WHEN new.generation = old.generation
               BEGIN UPDATE hnsw_indexes SET generation = old.generation + 1 WHERE collection = new.collection; END"""
        )
        # Covering index: freshness checks never walk the graph blob's overflow pages.
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS hnsw_indexes_state_idx ON hnsw_indexes(collection, revision, generation)"
        )
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS schema_state (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS documents_fts
                USING fts5(collection UNINDEXED, id UNINDEXED, text, tokenize='unicode61');
            CREATE TRIGGER IF NOT EXISTS documents_fts_insert AFTER INSERT ON documents BEGIN
                INSERT INTO documents_fts(rowid, collection, id, text)
                VALUES (new.rowid, new.collection, new.id, new.text);
            END;
            CREATE TRIGGER IF NOT EXISTS documents_fts_delete AFTER DELETE ON documents BEGIN
                DELETE FROM documents_fts WHERE rowid = old.rowid;
            END;
            """
        )
        # Reindex FTS only when indexed fields change, not on metadata/hash
        # updates. DROP+CREATE replaces the v0.1-v0.3 trigger in existing DBs.
        if self._conn.execute("SELECT 1 FROM schema_state WHERE key='fts_update_trigger_v2'").fetchone() is None:
            self._conn.executescript(
                """
                BEGIN;
                DROP TRIGGER IF EXISTS documents_fts_update;
                CREATE TRIGGER documents_fts_update AFTER UPDATE OF text, collection, id ON documents
                WHEN old.text IS NOT new.text OR old.collection IS NOT new.collection OR old.id IS NOT new.id
                BEGIN
                    DELETE FROM documents_fts WHERE rowid = old.rowid;
                    INSERT INTO documents_fts(rowid, collection, id, text)
                    VALUES (new.rowid, new.collection, new.id, new.text);
                END;
                INSERT OR IGNORE INTO schema_state(key, value) VALUES('fts_update_trigger_v2', '1');
                COMMIT;
                """
            )
        # A transactional migration marker avoids rescanning every document on
        # every HTTP request, especially for large collections.
        migrated = self._conn.execute("SELECT value FROM schema_state WHERE key='fts_backfilled'").fetchone()
        if migrated is None:
            with self._conn:
                self._conn.execute(
                    """INSERT INTO documents_fts(rowid, collection, id, text)
                       SELECT d.rowid, d.collection, d.id, d.text FROM documents AS d
                       WHERE NOT EXISTS (SELECT 1 FROM documents_fts AS f WHERE f.rowid = d.rowid)"""
                )
                self._conn.execute("INSERT INTO schema_state(key, value) VALUES('fts_backfilled', '1')")
        hashed = self._conn.execute("SELECT value FROM schema_state WHERE key='sha256_backfilled'").fetchone()
        if hashed is None:
            # Bounded batches for v0.1-v0.2 databases; no unbounded document load.
            while True:
                missing = self._conn.execute(
                    "SELECT collection, id, text FROM documents WHERE content_sha256 IS NULL LIMIT 500"
                ).fetchall()
                if not missing:
                    break
                with self._conn:
                    self._conn.executemany(
                        "UPDATE documents SET content_sha256=? WHERE collection=? AND id=?",
                        [(hashlib.sha256(row["text"].encode("utf-8")).hexdigest(), row["collection"], row["id"])
                         for row in missing],
                    )
            with self._conn:
                self._conn.execute("INSERT INTO schema_state(key, value) VALUES('sha256_backfilled', '1')")

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "SplotDB":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _add_column(self, table: str, column: str, ddl: str) -> None:
        if column in {row["name"] for row in self._conn.execute(f"PRAGMA table_info({table})")}:
            return
        try:
            self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}")
        except sqlite3.OperationalError as error:
            # Another process opening the same legacy database added it first.
            if "duplicate column name" not in str(error).lower():
                raise

    def create_collection(self, name: str, dimensions: int, embedding_space: str | None = None) -> dict[str, Any]:
        """Create or reopen a collection.

        ``embedding_space`` (e.g. ``"ncbi/MedCPT-Query-Encoder@rev"``) pins the
        vector space; models sharing a dimension are otherwise indistinguishable.
        A legacy collection without a recorded space adopts the first one given.
        """
        name = _collection_name(name)
        if isinstance(dimensions, bool) or not isinstance(dimensions, int) or not 1 <= dimensions <= 4096:
            raise ValueError("Dimensions must be an integer from 1 to 4096")
        if embedding_space is not None:
            embedding_space = _identifier(embedding_space, "embedding_space")
        with self._conn:
            self._conn.execute(
                "INSERT OR IGNORE INTO collections(name, dimensions, embedding_space) VALUES (?, ?, ?)",
                (name, dimensions, embedding_space),
            )
            row = self._conn.execute(
                "SELECT dimensions, embedding_space FROM collections WHERE name=?", (name,)
            ).fetchone()
            if row["dimensions"] != dimensions:
                raise ValueError(f"Collection '{name}' already exists with dimensions={row['dimensions']}")
            recorded_space = row["embedding_space"]
            if embedding_space is not None:
                if recorded_space is None:
                    self._conn.execute(
                        "UPDATE collections SET embedding_space=? WHERE name=? AND embedding_space IS NULL",
                        (embedding_space, name),
                    )
                    recorded_space = embedding_space
                elif recorded_space != embedding_space:
                    raise ValueError(f"Collection '{name}' already exists with embedding_space={recorded_space!r}")
        return {"name": name, "dimensions": row["dimensions"], "embedding_space": recorded_space}

    def embedding_space(self, collection: str) -> str | None:
        collection = _collection_name(collection)
        row = self._conn.execute("SELECT embedding_space FROM collections WHERE name = ?", (collection,)).fetchone()
        if row is None:
            raise KeyError(f"Unknown collection: {collection}")
        return row["embedding_space"]

    def _check_space(self, collection: str, embedding_space: str | None) -> None:
        if embedding_space is None:
            return
        recorded = self.embedding_space(collection)
        # Legacy collections (NULL) cannot be checked and are accepted.
        if recorded is not None and recorded != embedding_space:
            raise ValueError(
                f"Embedding space {embedding_space!r} does not match collection '{collection}' ({recorded!r})"
            )

    def dimensions(self, collection: str) -> int:
        collection = _collection_name(collection)
        row = self._conn.execute("SELECT dimensions FROM collections WHERE name = ?", (collection,)).fetchone()
        if row is None:
            raise KeyError(f"Unknown collection: {collection}")
        return int(row["dimensions"])

    def list_collections(self) -> list[dict[str, Any]]:
        rows = self._conn.execute("SELECT name, dimensions, embedding_space FROM collections ORDER BY name").fetchall()
        return [dict(row) for row in rows]

    def upsert(
        self,
        collection: str,
        doc_id: str,
        text: str,
        embedding: Iterable[float],
        metadata: Mapping[str, Any] | None = None,
        *,
        embedding_space: str | None = None,
    ) -> dict[str, str]:
        doc_id = _identifier(doc_id, "Document ID")
        if not isinstance(text, str):
            raise ValueError("Document text must be a string")
        self._check_space(collection, embedding_space)
        vector = _unit_embedding(embedding, self.dimensions(collection))
        encoded_metadata = _metadata(metadata)
        content_sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO documents(collection, id, text, metadata, vector, content_sha256)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(collection, id) DO UPDATE SET
                    text = excluded.text,
                    metadata = excluded.metadata,
                    vector = excluded.vector,
                    content_sha256 = excluded.content_sha256,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (collection, doc_id, text, encoded_metadata, vector, content_sha256),
            )
            self._conn.execute("UPDATE collections SET revision = revision + 1 WHERE name = ?", (collection,))
        self._hnsw_cache.pop(collection, None)
        return {"collection": collection, "id": doc_id}

    def update_metadata(
        self, collection: str, doc_id: str, metadata: Mapping[str, Any] | None,
    ) -> dict[str, str]:
        """Replace metadata without changing the vector or invalidating HNSW."""
        self.dimensions(collection)
        doc_id = _identifier(doc_id, "Document ID")
        encoded = _metadata(metadata)
        with self._conn:
            cursor = self._conn.execute(
                "UPDATE documents SET metadata=?, updated_at=CURRENT_TIMESTAMP WHERE collection=? AND id=?",
                (encoded, collection, doc_id),
            )
            if not cursor.rowcount:
                raise KeyError(f"Unknown document: {doc_id}")
        return {"collection": collection, "id": doc_id}

    def get(self, collection: str, doc_id: str, include_embedding: bool = False) -> dict[str, Any]:
        dimensions = self.dimensions(collection)
        row = self._conn.execute(
            "SELECT id, text, metadata, vector, content_sha256, created_at, updated_at FROM documents WHERE collection=? AND id=?",
            (collection, _identifier(doc_id, "Document ID")),
        ).fetchone()
        if row is None:
            raise KeyError(f"Unknown document: {doc_id}")
        result: dict[str, Any] = {
            "id": row["id"], "text": row["text"], "metadata": json.loads(row["metadata"]),
            "content_sha256": row["content_sha256"],
            "created_at": row["created_at"], "updated_at": row["updated_at"],
        }
        if include_embedding:
            result["embedding"] = list(_unpack(row["vector"], dimensions))
        return result

    def delete(self, collection: str, doc_id: str) -> bool:
        self.dimensions(collection)
        with self._conn:
            cursor = self._conn.execute(
                "DELETE FROM documents WHERE collection = ? AND id = ?",
                (collection, _identifier(doc_id, "Document ID")),
            )
            if cursor.rowcount:
                self._conn.execute("UPDATE collections SET revision = revision + 1 WHERE name = ?", (collection,))
        if cursor.rowcount:
            self._hnsw_cache.pop(collection, None)
        return cursor.rowcount > 0

    def search(
        self,
        collection: str,
        embedding: Iterable[float],
        limit: int = 5,
        where: Mapping[str, Any] | None = None,
        min_score: float = -1.0,
        *,
        embedding_space: str | None = None,
    ) -> list[dict[str, Any]]:
        dimensions = self.dimensions(collection)
        self._check_space(collection, embedding_space)
        query = _unpack(_unit_embedding(embedding, dimensions), dimensions)
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 1000:
            raise ValueError("Limit must be an integer from 1 to 1000")
        if isinstance(min_score, bool) or not isinstance(min_score, (int, float)) or not -1 <= min_score <= 1:
            raise ValueError("min_score must be finite and between -1 and 1")
        where = _where(where)

        rows = self._conn.execute(
            "SELECT id, text, metadata, vector FROM documents WHERE collection = ?", (collection,)
        )
        def candidates():
            for row in rows:
                metadata = json.loads(row["metadata"])
                if not _matches_metadata(metadata, where):
                    continue
                stored = _unpack(row["vector"], dimensions)
                score = max(-1.0, min(1.0, math.fsum(a * b for a, b in zip(query, stored))))
                if score >= min_score:
                    yield {"id": row["id"], "text": row["text"], "metadata": metadata, "score": score}

        # Retain only the requested top-k and rank before display rounding.
        results = heapq.nsmallest(limit, candidates(), key=lambda item: (-item["score"], item["id"]))
        for item in results:
            item["score"] = round(item["score"], 6)
        return results

    def _revision(self, collection: str) -> int:
        row = self._conn.execute("SELECT revision FROM collections WHERE name = ?", (_collection_name(collection),)).fetchone()
        if row is None:
            raise KeyError(f"Unknown collection: {collection}")
        return int(row["revision"])

    def build_hnsw(self, collection: str, m: int = 16, ef_construction: int = 100, seed: int = 42) -> dict[str, Any]:
        """Build and persist an independent HNSW graph for the current documents.

        Rebuild after upserting/deleting documents. Stale indexes are never queried.
        """
        dimensions = self.dimensions(collection)
        revision = self._revision(collection)
        index = HNSWIndex(m=m, ef_construction=ef_construction, seed=seed)
        for row in self._conn.execute(
            "SELECT id, vector FROM documents WHERE collection=? ORDER BY id", (collection,)
        ):
            index.add(row["id"], _unpack(row["vector"], dimensions))
        with self._conn:
            # Each build gets a new generation so other connections' caches
            # notice a rebuild even at the same document revision (C3).
            self._conn.execute(
                """INSERT INTO hnsw_indexes(collection, revision, generation, graph)
                   VALUES (?, ?, 1, ?)
                   ON CONFLICT(collection) DO UPDATE SET
                       revision=excluded.revision, generation=hnsw_indexes.generation + 1,
                       graph=excluded.graph, built_at=CURRENT_TIMESTAMP""",
                (collection, revision, index.dumps()),
            )
            generation = int(self._conn.execute(
                "SELECT generation FROM hnsw_indexes WHERE collection=?", (collection,)
            ).fetchone()[0])
        self._hnsw_cache[collection] = (revision, generation, index)
        return {"collection": collection, "vectors": len(index.vectors), "m": m,
                "ef_construction": ef_construction, "revision": revision, "generation": generation}

    @_snapshot_read
    def hnsw_status(self, collection: str) -> dict[str, Any]:
        revision = self._revision(collection)
        row = self._conn.execute(
            "SELECT revision, generation, built_at FROM hnsw_indexes WHERE collection=?", (collection,)
        ).fetchone()
        return {"collection": collection, "built": row is not None,
                "fresh": bool(row is not None and row["revision"] == revision),
                "revision": revision, "index_revision": row["revision"] if row else None,
                "generation": row["generation"] if row else None,
                "built_at": row["built_at"] if row else None}

    def _load_hnsw(self, collection: str) -> HNSWIndex:
        revision = self._revision(collection)
        # Served from the covering index; the graph blob is read only on a miss.
        state = self._conn.execute(
            "SELECT revision, generation FROM hnsw_indexes INDEXED BY hnsw_indexes_state_idx WHERE collection=?",
            (collection,),
        ).fetchone()
        if state is None:
            self._hnsw_cache.pop(collection, None)
            raise HNSWIndexMissing("No HNSW index; call build_hnsw first")
        if state["revision"] != revision:
            self._hnsw_cache.pop(collection, None)
            raise HNSWIndexStale("HNSW index is stale; call build_hnsw after document changes")
        generation = int(state["generation"])
        cached = self._hnsw_cache.get(collection)
        if cached is not None and cached[:2] == (revision, generation):
            return cached[2]
        graph = self._conn.execute("SELECT graph FROM hnsw_indexes WHERE collection=?", (collection,)).fetchone()[0]
        dims = self.dimensions(collection)
        vectors = {
            row["id"]: _unpack(row["vector"], dims)
            for row in self._conn.execute("SELECT id, vector FROM documents WHERE collection=?", (collection,))
        }
        index = HNSWIndex.loads(graph, vectors)
        self._hnsw_cache[collection] = (revision, generation, index)
        return index

    @_snapshot_read
    def search_approx(
        self,
        collection: str,
        embedding: Iterable[float],
        limit: int = 5,
        ef_search: int = 64,
        where: Mapping[str, Any] | None = None,
        *,
        embedding_space: str | None = None,
    ) -> list[dict[str, Any]]:
        """HNSW approximate cosine search; metadata filters use exact fallback.

        We do not post-filter an ANN shortlist: that may silently lose a rare
        biomedical cohort or source. Until pre-filtered ANN is implemented,
        filtered queries use exhaustive cosine search for correctness.
        """
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 1000:
            raise ValueError("Limit must be an integer from 1 to 1000")
        if isinstance(ef_search, bool) or not isinstance(ef_search, int) or not 1 <= ef_search <= 10000:
            raise ValueError("ef_search must be an integer from 1 to 10000")
        where = _where(where)
        self._check_space(collection, embedding_space)
        embedding = _materialise(embedding)
        if where:
            return self.search(collection, embedding, limit=limit, where=where)
        dims = self.dimensions(collection)
        query = _unpack(_unit_embedding(embedding, dims), dims)
        index = self._load_hnsw(collection)
        candidate_count = min(1000, max(limit * 8, ef_search))
        ranked = index.search(query, k=candidate_count, ef_search=ef_search)
        results = []
        for score, doc_id in ranked:
            document = self.get(collection, doc_id)
            if not _matches_metadata(document["metadata"], where):
                continue
            results.append({"id": doc_id, "text": document["text"],
                            "metadata": document["metadata"], "score": round(max(-1.0, min(1.0, score)), 6)})
            if len(results) >= limit:
                break
        return results

    def search_keyword(
        self, collection: str, query_text: str, limit: int = 5,
        where: Mapping[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """SQLite FTS5 lexical BM25 search; suitable for names, terms and IDs."""
        self.dimensions(collection)
        if not isinstance(query_text, str):
            raise ValueError("query_text must be a string")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 1000:
            raise ValueError("Limit must be an integer from 1 to 1000")
        where = _where(where)
        tokens = re.findall(r"\b\w+\b", query_text.casefold(), flags=re.UNICODE)[:32]
        if not tokens:
            return []
        # Quoted tokens prevent FTS5 query-language injection.
        match = " OR ".join('"' + token.replace('"', '""') + '"' for token in tokens)
        sql = (
            """SELECT d.id, d.text, d.metadata, bm25(documents_fts) AS relevance
               FROM documents_fts JOIN documents AS d ON d.rowid=documents_fts.rowid
               WHERE documents_fts MATCH ? AND d.collection=?
               ORDER BY relevance ASC, d.id ASC"""
        )
        # A fixed global LIMIT before filtering could hide a rare study/cohort.
        params: tuple[Any, ...] = (match, collection)
        if not where:
            sql += " LIMIT ?"
            params += (limit,)
        rows = self._conn.execute(sql, params)
        results = []
        for row in rows:
            metadata = json.loads(row["metadata"])
            if not _matches_metadata(metadata, where):
                continue
            results.append({"id": row["id"], "text": row["text"], "metadata": metadata,
                            "lexical_score": round(-float(row["relevance"]), 6)})
            if len(results) == limit:
                break
        return results

    @_snapshot_read
    def search_hybrid(
        self,
        collection: str,
        embedding: Iterable[float],
        query_text: str,
        limit: int = 5,
        where: Mapping[str, Any] | None = None,
        vector_weight: float = 0.7,
        graph_weight: float = 0.0,
        expand_graph: bool = True,
        ef_search: int = 64,
        min_keyword_results: int = 0,
        *,
        embedding_space: str | None = None,
    ) -> list[dict[str, Any]]:
        """Combine vector and lexical ranks; report one-hop evidence relations.

        Citation or contradiction links never automatically imply support.
        Opt-in ranking boost applies only to explicitly supportive relations
        whose properties carry ``verification`` in {"curated", "verified"} and
        whose endpoints are unchanged since linking, from an immutable score
        snapshot. Other edges are still reported (``verified``/``stale`` flags).
        Fusion scores are not probabilities.
        ``min_keyword_results`` optionally preserves the top BM25 candidates
        in the final shortlist. Zero retains the original weighted-RRF ranking.
        If the HNSW index is missing or stale, exact search is used and each
        result carries ``vector_fallback`` ("index_missing"/"index_stale").
        """
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
            raise ValueError("Limit must be an integer from 1 to 100")
        if not isinstance(query_text, str):
            raise ValueError("query_text must be a string")
        if isinstance(vector_weight, bool) or not isinstance(vector_weight, (int, float)) or not 0 <= vector_weight <= 1:
            raise ValueError("vector_weight must be between 0 and 1")
        if isinstance(graph_weight, bool) or not isinstance(graph_weight, (int, float)) or not 0 <= graph_weight <= 1:
            raise ValueError("graph_weight must be between 0 and 1")
        if not isinstance(expand_graph, bool):
            raise ValueError("expand_graph must be a boolean")
        if (isinstance(min_keyword_results, bool) or not isinstance(min_keyword_results, int)
                or not 0 <= min_keyword_results <= limit):
            raise ValueError("min_keyword_results must be an integer between 0 and limit")
        where = _where(where)
        self._check_space(collection, embedding_space)
        embedding = _materialise(embedding)

        pool = min(1000, max(50, limit * 5))
        fallback = None
        try:
            vectors = self.search_approx(collection, embedding, pool, ef_search, where)
            vector_signal = "exact_filtered" if where else "hnsw"
        except (HNSWIndexMissing, HNSWIndexStale) as exc:
            vectors = self.search(collection, embedding, pool, where)
            vector_signal = "exact"
            fallback = "index_missing" if isinstance(exc, HNSWIndexMissing) else "index_stale"
        keywords = self.search_keyword(collection, query_text, pool, where) if query_text.strip() else []
        effective_weight = vector_weight if keywords else 1.0

        combined: dict[str, dict[str, Any]] = {}
        for ranking, weight, signal in (
            (vectors, effective_weight, vector_signal),
            (keywords, 1 - effective_weight, "bm25"),
        ):
            for rank, document in enumerate(ranking, 1):
                doc_id = document["id"]
                item = combined.setdefault(doc_id, {
                    "id": doc_id, "text": document["text"], "metadata": document["metadata"],
                    "fusion_score": 0.0, "signals": [], "linked_from": [], "evidence_links": [],
                })
                item["fusion_score"] += weight / (60 + rank)
                item["signals"].append(signal)

        if expand_graph:
            seeds = sorted(combined.values(), key=lambda item: (-item["fusion_score"], item["id"]))[: min(10, limit * 2)]
            base_scores = {seed["id"]: seed["fusion_score"] for seed in seeds}
            positive = {"supports", "corroborates", "replicates", "confirms"}
            bonuses: dict[str, float] = {}
            max_bonus = graph_weight * max(base_scores.values(), default=0.0)
            for seed in seeds:
                seen: set[tuple[str, str]] = set()
                for edge in self._links(collection, seed["id"], "both"):
                    related_id = edge["target_id"] if edge["source_id"] == seed["id"] else edge["source_id"]
                    relation = edge["relation"].casefold()
                    if related_id == seed["id"] or (related_id, relation) in seen:
                        continue
                    seen.add((related_id, relation))
                    document = combined.get(related_id)
                    if document is None:
                        document = self.get(collection, related_id)
                    if not _matches_metadata(document["metadata"], where):
                        continue
                    # Unverified, legacy (unhashed) or stale edges stay visible
                    # as explanations but never change the ranking.
                    status = edge["properties"].get("verification")
                    verified = bool(edge["hashed"] and not edge["stale"] and isinstance(status, str)
                                    and status.casefold() in _VERIFIED_EDGE)
                    seed["evidence_links"].append({
                        "id": related_id, "relation": edge["relation"],
                        "direction": "out" if edge["source_id"] == seed["id"] else "in",
                        "verified": verified, "stale": edge["stale"],
                    })
                    # Only verified supportive assertions may contribute a *bounded* boost.
                    # Ordinary citations and contradictions remain explanatory links.
                    if graph_weight and relation in positive and verified:
                        if related_id not in combined:
                            combined[related_id] = {
                                "id": related_id, "text": document["text"], "metadata": document["metadata"],
                                "fusion_score": 0.0, "signals": [], "linked_from": [], "evidence_links": [],
                            }
                        bonuses[related_id] = bonuses.get(related_id, 0.0) + graph_weight * base_scores[seed["id"]]
                    if related_id in combined:
                        linked = combined[related_id]
                        if "graph" not in linked["signals"]:
                            linked["signals"].append("graph")
                        linked["linked_from"].append({
                            "id": seed["id"], "relation": edge["relation"],
                            "direction": "out" if edge["source_id"] == seed["id"] else "in",
                            "verified": verified, "stale": edge["stale"],
                        })

            for doc_id, bonus in bonuses.items():
                combined[doc_id]["fusion_score"] += min(max_bonus, bonus)
                if bonus > 0 and "graph_bonus" not in combined[doc_id]["signals"]:
                    combined[doc_id]["signals"].append("graph_bonus")

        ranking_key = lambda item: (-item["fusion_score"], item["id"])
        ranked = sorted(combined.values(), key=ranking_key)
        if min_keyword_results and keywords:
            # A heavily weighted vector rank can otherwise exclude *every*
            # lexical-only result, even a top-ranked exact biomedical term.
            # Reserve capacity without changing scores or inventing evidence.
            reserved = [combined[item["id"]] for item in keywords[:min_keyword_results]]
            reserved_ids = {item["id"] for item in reserved}
            ordered = reserved[:]
            for item in ranked:
                if len(ordered) == limit:
                    break
                if item["id"] not in reserved_ids:
                    ordered.append(item)
            ordered.sort(key=ranking_key)
        else:
            ordered = ranked[:limit]
        for item in ordered:
            item["fusion_score"] = round(item["fusion_score"], 8)
            if fallback:
                item["vector_fallback"] = fallback
        return ordered

    def connect(
        self,
        collection: str,
        source_id: str,
        target_id: str,
        relation: str,
        properties: Mapping[str, Any] | None = None,
    ) -> dict[str, str]:
        self.dimensions(collection)
        source_id = _identifier(source_id, "Source ID")
        target_id = _identifier(target_id, "Target ID")
        relation = _identifier(relation, "Relation")
        # Remember the endpoint contents the relation was asserted about (C7);
        # re-connecting re-asserts it against the current contents.
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO links (collection, source_id, target_id, relation, properties, source_sha256, target_sha256)
                VALUES (?, ?, ?, ?, ?,
                        (SELECT content_sha256 FROM documents WHERE collection=? AND id=?),
                        (SELECT content_sha256 FROM documents WHERE collection=? AND id=?))
                ON CONFLICT(collection, source_id, target_id, relation)
                DO UPDATE SET properties=excluded.properties,
                    source_sha256=excluded.source_sha256, target_sha256=excluded.target_sha256
                """,
                (collection, source_id, target_id, relation, _metadata(properties),
                 collection, source_id, collection, target_id),
            )
        return {"source_id": source_id, "target_id": target_id, "relation": relation}

    def neighbors(self, collection: str, doc_id: str, direction: str = "both") -> list[dict[str, Any]]:
        """Return links; ``stale`` marks an endpoint whose text changed after linking."""
        edges = self._links(collection, doc_id, direction)
        for edge in edges:
            del edge["hashed"]
        return edges

    def _links(self, collection: str, doc_id: str, direction: str) -> list[dict[str, Any]]:
        self.dimensions(collection)
        doc_id = _identifier(doc_id, "Document ID")
        if direction not in ("out", "in", "both"):
            raise ValueError("Direction must be one of: out, in, both")
        conditions = {
            "out": ("l.source_id = ?", (doc_id,)),
            "in": ("l.target_id = ?", (doc_id,)),
            "both": ("(l.source_id = ? OR l.target_id = ?)", (doc_id, doc_id)),
        }
        clause, values = conditions[direction]
        rows = self._conn.execute(
            "SELECT l.source_id, l.target_id, l.relation, l.properties, l.source_sha256, l.target_sha256, "
            "s.content_sha256 AS source_now, t.content_sha256 AS target_now FROM links AS l "
            "LEFT JOIN documents AS s ON s.collection=l.collection AND s.id=l.source_id "
            "LEFT JOIN documents AS t ON t.collection=l.collection AND t.id=l.target_id "
            f"WHERE l.collection=? AND {clause} ORDER BY l.source_id, l.target_id, l.relation",
            (collection, *values),
        ).fetchall()
        # Legacy links (NULL hashes) have unknown provenance: not stale, never verified.
        return [
            {"source_id": row["source_id"], "target_id": row["target_id"],
             "relation": row["relation"], "properties": json.loads(row["properties"]),
             "stale": any(then is not None and then != now for then, now in (
                 (row["source_sha256"], row["source_now"]), (row["target_sha256"], row["target_now"]))),
             "hashed": row["source_sha256"] is not None and row["target_sha256"] is not None}
            for row in rows
        ]

    def stats(self, collection: str) -> dict[str, Any]:
        dimensions = self.dimensions(collection)
        documents = self._conn.execute("SELECT COUNT(*) FROM documents WHERE collection=?", (collection,)).fetchone()[0]
        links = self._conn.execute("SELECT COUNT(*) FROM links WHERE collection=?", (collection,)).fetchone()[0]
        return {"collection": collection, "dimensions": dimensions, "documents": documents, "links": links,
                "embedding_space": self.embedding_space(collection)}

"""`asyncpg` access layer for the note index (`docs/DATABASE.md` §1).

The `asyncpg` pool registers the `vector` codec in its `init` callback; without
that every `VECTOR` parameter fails with *unsupported parameter with unknown
type*. `psycopg` is the bot-side driver and is deliberately not used here.
"""

import asyncio
import hashlib
from collections.abc import Mapping, Sequence
from pathlib import Path

import asyncpg
from pgvector.asyncpg import register_vector

from notekeeper_core.models import NoteChunk, SearchHit

_UPSERT_FILE_SQL = """
INSERT INTO indexed_files (file_path, file_sha256, mtime_ns, chunk_count)
VALUES ($1, $2, $3, $4)
ON CONFLICT (file_path) DO UPDATE
SET file_sha256 = EXCLUDED.file_sha256, mtime_ns = EXCLUDED.mtime_ns,
    chunk_count = EXCLUDED.chunk_count, indexed_at = now()
"""

_UPSERT_CHUNK_SQL = """
INSERT INTO note_chunks
    (file_path, heading_path, chunk_index, content, content_hash,
     tags, outgoing_links, embedding)
VALUES ($1, $2, $3, $4, $5, $6, $7, $8::vector)
ON CONFLICT (file_path, chunk_index) DO UPDATE
SET heading_path = EXCLUDED.heading_path, content = EXCLUDED.content,
    content_hash = EXCLUDED.content_hash, tags = EXCLUDED.tags,
    outgoing_links = EXCLUDED.outgoing_links, embedding = EXCLUDED.embedding,
    updated_at = now()
"""

_DELETE_TRAILING_SQL = "DELETE FROM note_chunks WHERE file_path = $1 AND chunk_index >= $2"

# Reciprocal Rank Fusion (`docs/DATABASE.md` §4). Each candidate CTE is capped at 20
# rows; `FULL JOIN` + `COALESCE(v.id, f.id)` keeps a chunk that only one signal found.
# `k = 60` is the documented RRF constant, so it stays a literal.
#
# The rank is a second step, over the *materialised* 20 rows, for a reason measured in
# task 025: `row_number() OVER (ORDER BY embedding <=> $1)` inside the candidate CTE
# makes Postgres satisfy that window with pgvector's HNSW index scan, and the scan then
# under-fetches — it dropped the true nearest neighbour and returned chunks outside the
# true top 20 (identical data, ef_search = 40). Ranking the already-limited set cannot
# take that path and is exact.
_SEARCH_SQL = """
WITH q AS (
    SELECT websearch_to_tsquery('russian', $2) || websearch_to_tsquery('english', $2) AS tsq
),
vec AS (
    SELECT nc.id, nc.embedding <=> $1::vector AS distance
    FROM note_chunks nc, q
    WHERE ($3 = '' OR nc.tags @> ARRAY[$3])
      AND ($4 = '' OR nc.file_path LIKE $4 || '%')
    ORDER BY distance
    LIMIT 20
),
fts AS (
    SELECT nc.id, ts_rank_cd(nc.fts_vector, q.tsq) AS weight
    FROM note_chunks nc, q
    WHERE nc.fts_vector @@ q.tsq
      AND ($3 = '' OR nc.tags @> ARRAY[$3])
      AND ($4 = '' OR nc.file_path LIKE $4 || '%')
    ORDER BY weight DESC
    LIMIT 20
),
vec_ranked AS (SELECT id, row_number() OVER (ORDER BY distance) AS rn FROM vec),
fts_ranked AS (SELECT id, row_number() OVER (ORDER BY weight DESC) AS rn FROM fts)
SELECT nc.file_path, nc.heading_path, left(nc.content, 1500) AS snippet,
       nc.tags, nc.outgoing_links,
       COALESCE(1.0 / (60 + v.rn), 0) + COALESCE(1.0 / (60 + f.rn), 0) AS score
FROM vec_ranked v
FULL JOIN fts_ranked f USING (id)
JOIN note_chunks nc ON nc.id = COALESCE(v.id, f.id)
ORDER BY score DESC
LIMIT $5
"""

# Browse mode (`docs/MCP_CONTRACT.md` §1, task 028): a list of notes, not of chunks, so
# `DISTINCT ON` keeps one row per file — its lowest `chunk_index`, whose `heading_path` is
# the note's opening heading — and it runs before `LIMIT`, so the limit counts notes.
# The tag filter matches the tag *and its subtree* (`project` lists `project/...`): tags
# are hierarchical, so browsing a parent tag must not look empty.
_LIST_SQL = """
SELECT DISTINCT ON (file_path) file_path, heading_path
FROM note_chunks
WHERE ($1 = '' OR EXISTS (SELECT 1 FROM unnest(tags) AS t WHERE t = $1 OR t LIKE $1 || '/%'))
  AND ($2 = '' OR file_path LIKE $2 || '%')
ORDER BY file_path, chunk_index
LIMIT $3
"""


async def _init_connection(conn: asyncpg.Connection) -> None:
    await register_vector(conn)


async def create_pool(dsn: str) -> asyncpg.Pool:
    """Create the note-index pool (1-10 connections, `vector` codec enabled)."""
    return await asyncpg.create_pool(dsn, init=_init_connection, min_size=1, max_size=10)


async def apply_migrations(dsn: str, sql_path: Path) -> None:
    """Execute `migrations/001_init.sql`. Idempotent: safe to call on every startup.

    One file, not a numbered ledger: every statement is `IF NOT EXISTS` or guarded, so
    re-running it is a no-op — including the block that rebuilds an index created with
    another embedding dimension.

    Uses its own connection and must run *before* `create_pool()`: the pool's
    `init` callback registers the `vector` codec, which does not exist yet on a
    fresh database (the DDL below does not pass any `vector` parameter).
    """
    sql = await asyncio.to_thread(sql_path.read_text, encoding="utf-8")
    conn = await asyncpg.connect(dsn)
    try:
        await conn.execute(sql)
    finally:
        await conn.close()


def file_sha256(data: bytes) -> str:
    """Content hash of a whole note file, used to skip unchanged files."""
    return hashlib.sha256(data).hexdigest()


async def get_embedding_model(pool: asyncpg.Pool) -> str | None:
    """The model the stored vectors were built with; `None` on a fresh index."""
    model: str | None = await pool.fetchval("SELECT embedding_model FROM index_metadata WHERE id")
    return model


async def set_embedding_model(pool: asyncpg.Pool, model: str) -> None:
    """Record the model of the vectors now in `note_chunks` (one row, `id = TRUE`)."""
    await pool.execute(
        """
        INSERT INTO index_metadata (id, embedding_model) VALUES (TRUE, $1)
        ON CONFLICT (id) DO UPDATE
        SET embedding_model = EXCLUDED.embedding_model, updated_at = now()
        """,
        model,
    )


async def purge_index(pool: asyncpg.Pool) -> int:
    """Empty the index: `note_chunks` follows `indexed_files` via ON DELETE CASCADE."""
    rows = await pool.fetch("DELETE FROM indexed_files RETURNING file_path")
    return len(rows)


async def get_file_sha256(pool: asyncpg.Pool, file_path: str) -> str | None:
    """Return the stored hash for `file_path`, or `None` when it is not indexed."""
    row = await pool.fetchrow(
        "SELECT file_sha256 FROM indexed_files WHERE file_path = $1", file_path
    )
    return None if row is None else str(row["file_sha256"])


async def list_indexed_files(pool: asyncpg.Pool) -> dict[str, str]:
    """Return `{file_path: file_sha256}` for every indexed file."""
    rows = await pool.fetch("SELECT file_path, file_sha256 FROM indexed_files")
    return {str(r["file_path"]): str(r["file_sha256"]) for r in rows}


async def delete_file(pool: asyncpg.Pool, file_path: str) -> None:
    """Removing the parent row cascades to `note_chunks` (ON DELETE CASCADE)."""
    async with pool.acquire() as conn:
        await conn.execute("DELETE FROM indexed_files WHERE file_path = $1", file_path)


async def select_chunks_to_embed(
    pool: asyncpg.Pool, file_path: str, chunks: Sequence[NoteChunk]
) -> list[NoteChunk]:
    """Chunks whose content_hash is new or changed: the only ones worth embedding.

    Step 4 of `docs/DATABASE.md` §3: unchanged chunks already have an embedding.
    """
    rows = await pool.fetch(
        "SELECT chunk_index, content_hash FROM note_chunks WHERE file_path = $1", file_path
    )
    existing = {int(row["chunk_index"]): str(row["content_hash"]) for row in rows}
    return [chunk for chunk in chunks if existing.get(chunk.chunk_index) != chunk.content_hash]


async def upsert_file_chunks(
    pool: asyncpg.Pool,
    file_path: str,
    file_sha256: str,
    mtime_ns: int,
    total_chunk_count: int,
    chunks: Sequence[NoteChunk],
    embeddings: Sequence[list[float]],
) -> None:
    """Upsert `indexed_files` plus the changed chunks in one transaction.

    `chunks` and `embeddings` hold *only* the changed chunks and must have equal
    length; unchanged rows are never rewritten, since their embeddings already live
    in Postgres. `total_chunk_count` is the length of *all* chunks of the file and
    drives both the `chunk_count` column and the trailing delete: passing
    `len(chunks)` here silently deletes valid chunks of any file with a stable part.
    """
    async with pool.acquire() as conn, conn.transaction():
        await conn.execute(_UPSERT_FILE_SQL, file_path, file_sha256, mtime_ns, total_chunk_count)
        for chunk, embedding in zip(chunks, embeddings, strict=True):
            await conn.execute(
                _UPSERT_CHUNK_SQL,
                file_path,
                chunk.heading_path,
                chunk.chunk_index,
                chunk.content,
                chunk.content_hash,
                chunk.tags,
                chunk.outgoing_links,
                embedding,
            )
        # A shrunk file leaves trailing rows behind; UNIQUE(file_path, chunk_index)
        # means the upsert above cannot remove them.
        await conn.execute(_DELETE_TRAILING_SQL, file_path, total_chunk_count)


async def purge_missing_files(pool: asyncpg.Pool, on_disk: Mapping[str, str]) -> list[str]:
    """Drop indexed files that are gone from disk; returns the purged paths."""
    indexed = await list_indexed_files(pool)
    stale = sorted(path for path in indexed if path not in on_disk)
    for path in stale:
        await delete_file(pool, path)
    return stale


def clamp_limit(limit: int, lo: int = 1, hi: int = 20) -> int:
    """`docs/MCP_CONTRACT.md` §1: `limit` is clamped to 1..20 (default 5)."""
    return max(lo, min(hi, int(limit)))


async def hybrid_search(
    pool: asyncpg.Pool,
    query_vec: list[float],
    query_text: str,
    *,
    tag: str = "",
    folder: str = "",
    limit: int = 5,
) -> list[SearchHit]:
    """RRF fusion of cosine similarity and full-text ranking (`docs/DATABASE.md` §4).

    `query_vec` is embedded by the caller (`embed_query`). `query_text` is passed to
    `websearch_to_tsquery`, so user-typed tsquery punctuation cannot raise; an empty
    or stopword-only query simply yields no full-text candidates while the vector
    side keeps working.
    """
    rows = await pool.fetch(_SEARCH_SQL, query_vec, query_text, tag, folder, clamp_limit(limit))
    return [
        SearchHit(
            file_path=str(row["file_path"]),
            heading_path=str(row["heading_path"]),
            score=float(row["score"]),
            snippet=str(row["snippet"]),
            tags=list(row["tags"] or []),
            outgoing_links=list(row["outgoing_links"] or []),
        )
        for row in rows
    ]


async def list_notes(
    pool: asyncpg.Pool, *, tag: str = "", folder: str = "", limit: int = 5
) -> list[SearchHit]:
    """Browse mode: up to `limit` matching notes ordered by path, each with its heading.

    `search_vault` reaches here when it has no query, so nothing is embedded and nothing
    is ranked. The opening heading rides in `snippet`, because it is all a browse result
    needs, and `score` is not a ranking: the caller takes the rows in the order returned.
    """
    rows = await pool.fetch(_LIST_SQL, tag, folder, clamp_limit(limit))
    return [
        SearchHit(
            file_path=str(row["file_path"]),
            heading_path="",
            score=0.0,
            snippet=str(row["heading_path"]),
        )
        for row in rows
    ]

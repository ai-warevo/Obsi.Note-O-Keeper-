"""Browse mode of `search_vault` (task 028): a tag or a folder alone lists notes.

DB tests skip without `NK_TEST_DB_DSN`. Rows are inserted directly so the fixture states
exactly which note carries which tag and how many chunks it has; the browse path never
reads `content` or `embedding`, which is why the values here are filler.
"""

import hashlib
import os
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, cast

import asyncpg
import pytest

from notekeeper_core.models import ToolError, ToolErrorCode
from notekeeper_mcp.storage.embedder import EMBEDDING_DIM, EmbeddingClient
from notekeeper_mcp.storage.repository import apply_migrations, create_pool, list_notes
from notekeeper_mcp.storage.reranker import RerankClient
from notekeeper_mcp.storage.search import search

DSN = os.getenv("NK_TEST_DB_DSN", "")
MIGRATIONS = Path(__file__).resolve().parents[2] / "migrations" / "001_init.sql"
MTIME = 1_700_000_000_000_000_000


def _vec() -> list[float]:
    """`embedding` is NOT NULL; browse mode never looks at its value."""
    return [1.0, *([0.0] * (EMBEDDING_DIM - 1))]


@pytest.fixture
async def pool() -> AsyncIterator[asyncpg.Pool]:
    if not DSN:
        pytest.skip("NK_TEST_DB_DSN is not set (start `docker compose up -d postgres`)")
    await apply_migrations(DSN, MIGRATIONS)  # schema first: the pool's codec needs `vector`
    pool = await create_pool(DSN)
    try:
        await pool.execute("TRUNCATE note_chunks, indexed_files, index_metadata")
        yield pool
    finally:
        await pool.close()


async def _seed(
    pool: asyncpg.Pool,
    path: str,
    heading: str = "Title",
    *,
    tags: list[str] | None = None,
    chunk_index: int = 0,
) -> None:
    await pool.execute(
        "INSERT INTO indexed_files (file_path, file_sha256, mtime_ns, chunk_count)"
        " VALUES ($1, $2, $3, $4) ON CONFLICT (file_path) DO NOTHING",
        path,
        hashlib.sha256(path.encode()).hexdigest(),
        MTIME,
        chunk_index + 1,
    )
    content = f"# {heading}\nbody"
    await pool.execute(
        "INSERT INTO note_chunks (file_path, heading_path, chunk_index, content,"
        " content_hash, tags, outgoing_links, embedding)"
        " VALUES ($1, $2, $3, $4, $5, $6, '{}', $7::vector)",
        path,
        heading if chunk_index == 0 else f"{heading} > Later",
        chunk_index,
        content,
        hashlib.sha256(f"{path}{chunk_index}".encode()).hexdigest(),
        tags or [],
        _vec(),
    )


async def test_tag_lists_the_matching_notes_by_path(pool: asyncpg.Pool) -> None:
    await _seed(pool, "Zeta.md", tags=["type/moc"])
    await _seed(pool, "Alpha.md", tags=["type/moc"])
    await _seed(pool, "Other.md", tags=["other"])

    hits = await list_notes(pool, tag="type/moc")

    assert [hit.file_path for hit in hits] == ["Alpha.md", "Zeta.md"]


async def test_tag_matches_its_subtree(pool: asyncpg.Pool) -> None:
    """Tags are hierarchical (`AGENTS.md` §2): browsing `project` must find `project/x`."""
    await _seed(pool, "A.md", tags=["project/alpha"])
    await _seed(pool, "B.md", tags=["project"])
    await _seed(pool, "C.md", tags=["projectile"])  # a prefix that is not a subtree

    hits = await list_notes(pool, tag="project")

    assert [hit.file_path for hit in hits] == ["A.md", "B.md"]


async def test_folder_lists_its_notes(pool: asyncpg.Pool) -> None:
    await _seed(pool, "Projects/Beta.md")
    await _seed(pool, "Projects/Alpha.md")
    await _seed(pool, "Other/Alpha.md")

    hits = await list_notes(pool, folder="Projects/")

    assert [hit.file_path for hit in hits] == ["Projects/Alpha.md", "Projects/Beta.md"]


async def test_tag_and_folder_combine(pool: asyncpg.Pool) -> None:
    await _seed(pool, "Projects/Tagged.md", tags=["type/moc"])
    await _seed(pool, "Projects/Plain.md", tags=["other"])
    await _seed(pool, "Areas/Tagged.md", tags=["type/moc"])

    hits = await list_notes(pool, tag="type/moc", folder="Projects/")

    assert [hit.file_path for hit in hits] == ["Projects/Tagged.md"]


async def test_note_with_several_chunks_is_listed_once(pool: asyncpg.Pool) -> None:
    for index in range(3):
        await _seed(pool, "Long.md", "Opening", tags=["type/moc"], chunk_index=index)

    hits = await list_notes(pool, tag="type/moc")

    assert len(hits) == 1
    assert hits[0].snippet == "Opening"  # the first chunk's heading, not the third's


async def test_limit_counts_notes_not_chunks(pool: asyncpg.Pool) -> None:
    for note in ("A.md", "B.md", "C.md"):
        for index in range(2):
            await _seed(pool, note, tags=["type/moc"], chunk_index=index)

    hits = await list_notes(pool, tag="type/moc", limit=2)

    assert [hit.file_path for hit in hits] == ["A.md", "B.md"]


async def test_empty_query_with_tag_never_embeds(pool: asyncpg.Pool) -> None:
    """A `None` embedder is the assertion: browse mode must not reach for one."""
    await _seed(pool, "A.md", "Opening", tags=["type/moc"])

    hits = await search(pool, cast(EmbeddingClient, None), RerankClient(""), "  ", tag="type/moc")

    assert [hit.file_path for hit in hits] == ["A.md"]
    assert hits[0].snippet == "Opening"


async def test_empty_query_without_tag_or_folder_raises() -> None:
    with pytest.raises(ToolError) as caught:
        await search(cast(Any, None), cast(EmbeddingClient, None), RerankClient(""), "")

    assert caught.value.code == ToolErrorCode.EMPTY_CONTENT

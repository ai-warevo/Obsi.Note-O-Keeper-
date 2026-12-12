"""RRF hybrid retrieval against a live `pgvector/pg17` (task 008).

DB tests skip without `NK_TEST_DB_DSN`; `clamp_limit` is pure and always runs.
Rows are inserted directly (not via the chunker) so cosine ranks are exact.
"""

import hashlib
import json
import math
import os
from collections.abc import AsyncIterator
from pathlib import Path

import asyncpg
import httpx
import pytest

from notekeeper_core.models import SearchHit
from notekeeper_mcp.storage.embedder import EMBEDDING_DIM, EmbeddingClient
from notekeeper_mcp.storage.repository import (
    apply_migrations,
    clamp_limit,
    create_pool,
    hybrid_search,
)
from notekeeper_mcp.storage.reranker import SANITY_QUERY, RerankClient
from notekeeper_mcp.storage.search import SEARCH_CANDIDATES, search

DSN = os.getenv("NK_TEST_DB_DSN", "")
MIGRATIONS = Path(__file__).resolve().parents[2] / "migrations" / "001_init.sql"
MTIME = 1_700_000_000_000_000_000
QUERY = "alpha"
# Cosine distance to `_vec(1.0)`: 0 for `_vec(1.0)`, 1 for `_vec(0.0, 1.0)`, 2 for `_vec(-1.0)`.
QUERY_VEC = [1.0, *([0.0] * (EMBEDDING_DIM - 1))]


def _vec(*head: float) -> list[float]:
    """`EMBEDDING_DIM`-sized vector with explicit leading components and zero padding."""
    return [*head, *([0.0] * (EMBEDDING_DIM - len(head)))]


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
    content: str,
    *,
    embedding: list[float],
    heading: str = "H",
    tags: list[str] | None = None,
    links: list[str] | None = None,
    chunk_index: int = 0,
) -> None:
    await pool.execute(
        "INSERT INTO indexed_files (file_path, file_sha256, mtime_ns, chunk_count)"
        " VALUES ($1, $2, $3, 1) ON CONFLICT (file_path) DO NOTHING",
        path,
        hashlib.sha256(path.encode()).hexdigest(),
        MTIME,
    )
    await pool.execute(
        "INSERT INTO note_chunks (file_path, heading_path, chunk_index, content,"
        " content_hash, tags, outgoing_links, embedding)"
        " VALUES ($1, $2, $3, $4, $5, $6, $7, $8::vector)",
        path,
        heading,
        chunk_index,
        content,
        hashlib.sha256(content.encode()).hexdigest(),
        tags or [],
        links or [],
        embedding,
    )


async def _search(pool: asyncpg.Pool, text: str = QUERY, **kwargs: object) -> list[SearchHit]:
    return await hybrid_search(pool, QUERY_VEC, text, **kwargs)  # type: ignore[arg-type]


async def test_clamp_limit_below_and_above() -> None:
    assert clamp_limit(0) == 1
    assert clamp_limit(99) == 20
    assert clamp_limit(5) == 5
    assert clamp_limit(-3) == 1


async def test_returns_hits_for_matching_chunk(pool: asyncpg.Pool) -> None:
    await _seed(pool, "A.md", "alpha apple", embedding=_vec(1.0))
    hits = await _search(pool)
    assert [hit.file_path for hit in hits] == ["A.md"]
    assert hits[0].score > 0
    assert hits[0].heading_path == "H"


async def test_vector_only_match_is_not_dropped(pool: asyncpg.Pool) -> None:
    await _seed(pool, "A.md", "alpha apple", embedding=_vec(1.0))
    await _seed(pool, "B.md", "banana bread", embedding=_vec(0.0, 1.0))
    hits = await _search(pool)
    assert [hit.file_path for hit in hits] == ["A.md", "B.md"]  # B: only the vector side
    assert hits[1].score == pytest.approx(1 / 62)


async def test_full_text_only_match_is_not_dropped(pool: asyncpg.Pool) -> None:
    # 20 rows closer to the query fill the vector CTE's LIMIT 20; the target is only
    # reachable through `fts`, which is exactly what the FULL JOIN is there for.
    for index in range(20):
        await _seed(pool, f"noise{index}.md", "irrelevant words", embedding=_vec(0.0, 1.0))
    await _seed(pool, "target.md", "needle in a haystack", embedding=_vec(-1.0))
    hits = await _search(pool, "needle")
    assert hits[0].file_path == "target.md"
    assert hits[0].score == pytest.approx(1 / 61)


async def test_vector_candidates_are_the_true_nearest(pool: asyncpg.Pool) -> None:
    """The candidate CTE returns the *nearest* rows, not "some rows in distance order".

    This fixture is too regular to force the failure that task 025 found on the real
    vault, but it pins the contract that broke there: with `row_number() OVER (ORDER BY
    embedding <=> $1)` inside the candidate CTE, pgvector's HNSW index scan satisfied the
    window and under-fetched, so the fusion ranked notes the embedder had not found (and
    dropped ones it had). 120 rows is more than one `hnsw.ef_search` (40) window.
    """
    for index in range(120):
        angle = index * math.pi / 240  # strictly increasing cosine distance to QUERY_VEC
        await _seed(
            pool,
            f"n{index:03}.md",
            "zzz filler",
            embedding=_vec(math.cos(angle), math.sin(angle)),
        )
    hits = await _search(pool, "zzzqnosuchword", limit=20)

    assert [hit.file_path for hit in hits] == [f"n{index:03}.md" for index in range(20)]


async def test_rrf_score_formula(pool: asyncpg.Pool) -> None:
    await _seed(pool, "A.md", "alpha apple", embedding=_vec(1.0))  # vec rank 1, fts rank 1
    await _seed(pool, "B.md", "banana bread", embedding=_vec(0.0, 1.0))  # vec rank 2 only
    hits = await _search(pool)
    assert hits[0].score == pytest.approx(1 / 61 + 1 / 61)
    assert hits[1].score == pytest.approx(1 / 62)
    assert hits[1].score < 1 / 60


async def test_dual_match_ranks_above_single_match(pool: asyncpg.Pool) -> None:
    await _seed(pool, "vector-only.md", "unrelated words", embedding=_vec(1.0))
    await _seed(pool, "dual.md", "alpha apple", embedding=_vec(0.0, 1.0))
    hits = await _search(pool)
    assert [hit.file_path for hit in hits] == ["dual.md", "vector-only.md"]


async def test_ranking_is_descending(pool: asyncpg.Pool) -> None:
    await _seed(pool, "A.md", "alpha", embedding=_vec(1.0))
    await _seed(pool, "B.md", "alpha beta", embedding=_vec(0.0, 1.0))
    await _seed(pool, "C.md", "alpha gamma", embedding=_vec(-1.0))
    scores = [hit.score for hit in await _search(pool)]
    assert scores == sorted(scores, reverse=True)


async def test_tag_filter_excludes_other_tags(pool: asyncpg.Pool) -> None:
    await _seed(pool, "py.md", "alpha python", embedding=_vec(1.0), tags=["python"])
    await _seed(pool, "rs.md", "alpha rust", embedding=_vec(0.0, 1.0), tags=["rust"])
    hits = await _search(pool, tag="python")
    assert [hit.file_path for hit in hits] == ["py.md"]


async def test_vector_hit_outside_tag_filter_does_not_leak(pool: asyncpg.Pool) -> None:
    # The closest chunk carries the excluded tag: if only `fts` filtered, it would
    # win the vector ranking and surface anyway. Both CTEs must filter.
    await _seed(pool, "py.md", "no keyword", embedding=_vec(0.0, 1.0), tags=["python"])
    await _seed(pool, "rs.md", "no keyword", embedding=_vec(1.0), tags=["rust"])
    hits = await _search(pool, "", tag="python")
    # Rank 1 among the filtered rows: `rs.md` is gone from the CTE, not demoted.
    assert [hit.file_path for hit in hits] == ["py.md"]
    assert hits[0].score == pytest.approx(1 / 61)


async def test_folder_prefix_filter(pool: asyncpg.Pool) -> None:
    await _seed(pool, "Projects/alpha.md", "alpha apple", embedding=_vec(1.0))
    await _seed(pool, "Other/alpha.md", "alpha apple", embedding=_vec(0.0, 1.0))
    hits = await _search(pool, folder="Projects/")
    assert [hit.file_path for hit in hits] == ["Projects/alpha.md"]


async def test_folder_filter_without_trailing_slash_matches_prefix(pool: asyncpg.Pool) -> None:
    await _seed(pool, "Projects/alpha.md", "alpha apple", embedding=_vec(1.0))
    await _seed(pool, "Other/alpha.md", "alpha apple", embedding=_vec(0.0, 1.0))
    hits = await _search(pool, folder="Projects")
    assert [hit.file_path for hit in hits] == ["Projects/alpha.md"]


async def test_limit_is_respected_and_clamped(pool: asyncpg.Pool) -> None:
    for index in range(22):
        await _seed(pool, f"n{index}.md", "common alpha", embedding=_vec(1.0, float(index) / 100))
    assert len(await _search(pool, limit=2)) == 2
    assert len(await _search(pool, limit=99)) == 20  # clamped, not 22 or 99
    assert len(await _search(pool, limit=0)) == 1


async def test_snippet_truncated_to_1500(pool: asyncpg.Pool) -> None:
    await _seed(pool, "big.md", "x" * 5000, embedding=_vec(1.0))
    hits = await _search(pool, "x")
    assert len(hits[0].snippet) <= 1500


async def test_empty_query_text_returns_vector_hits(pool: asyncpg.Pool) -> None:
    await _seed(pool, "A.md", "alpha apple", embedding=_vec(1.0))
    hits = await _search(pool, "")
    assert [hit.file_path for hit in hits] == ["A.md"]
    assert hits[0].score == pytest.approx(1 / 61)


async def test_no_match_returns_empty_list(pool: asyncpg.Pool) -> None:
    # NOTE: an empty index is the only case that returns nothing — the vector CTE has
    # no distance threshold, so any seeded row scores at least 1/(60+20) (see Result).
    assert await _search(pool) == []


async def test_russian_full_text_matches(pool: asyncpg.Pool) -> None:
    await _seed(pool, "ru.md", "Привет, мир", embedding=_vec(-1.0))
    hits = await _search(pool, "привет")
    assert [hit.file_path for hit in hits] == ["ru.md"]
    # 2/61 = both signals: the only row is vector rank 1 *and* full-text rank 1, which
    # only happens when the `russian` dictionary configured in `fts_vector` matches.
    assert hits[0].score == pytest.approx(1 / 61 + 1 / 61)


async def test_english_full_text_matches(pool: asyncpg.Pool) -> None:
    await _seed(pool, "en.md", "quarterly report", embedding=_vec(-1.0))
    hits = await _search(pool, "quarterly")
    assert [hit.file_path for hit in hits] == ["en.md"]
    # 2/61 only when the `english` weight of `fts_vector` matched as well as the vector.
    assert hits[0].score == pytest.approx(1 / 61 + 1 / 61)


async def test_tags_and_links_are_returned(pool: asyncpg.Pool) -> None:
    await _seed(
        pool,
        "A.md",
        "alpha apple",
        embedding=_vec(1.0),
        tags=["python", "mcp"],
        links=["Other note", "Third"],
    )
    hit = (await _search(pool))[0]
    assert hit.tags == ["python", "mcp"]
    assert hit.outgoing_links == ["Other note", "Third"]


async def test_garbage_query_does_not_raise(pool: asyncpg.Pool) -> None:
    await _seed(pool, "A.md", "alpha apple", embedding=_vec(1.0))
    assert await _search(pool, "&& | ! ( ) :* alpha")  # websearch_to_tsquery tolerance


def _query_embedder() -> EmbeddingClient:
    """The real client over a `MockTransport`: it always answers with `QUERY_VEC`."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"embedding": QUERY_VEC}]})

    return EmbeddingClient(
        "http://embed.test/v1/embeddings",
        transport=httpx.MockTransport(handler),
        model="qwen3-embedding-0.6b",
    )


def _stub_reranker(seen: list[list[str]], favourite: list[str]) -> RerankClient:
    """A reranker whose order is `favourite`, decided by the note name in each snippet."""

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        documents = [str(document) for document in body["documents"]]
        if body["query"] == SANITY_QUERY:  # the startup sanity pair, not a search
            return httpx.Response(
                200,
                json={
                    "results": [
                        {"index": 0, "relevance_score": 4.8},
                        {"index": 1, "relevance_score": -11.0},
                    ]
                },
            )
        seen.append(documents)
        scores = [float(len(favourite) - favourite.index(name)) for name in _names(documents)]
        results = [{"index": i, "relevance_score": s} for i, s in enumerate(scores)]
        return httpx.Response(200, json={"results": results})

    return RerankClient(
        "http://rerank.test/v1/rerank", transport=httpx.MockTransport(handler), model="stub"
    )


def _names(documents: list[str]) -> list[str]:
    """The note name each seeded snippet carries, in the order the fusion returned them."""
    known = ["A.md", "B.md", "C.md", "D.md", "E.md"]
    return [next(name for name in known if name in document) for document in documents]


async def _seed_five(pool: asyncpg.Pool) -> None:
    """Five chunks with distinct distances: the fusion order is A, B, C, D, E."""
    for index, name in enumerate(["A.md", "B.md", "C.md", "D.md", "E.md"]):
        # No "alpha" in the content, so only the vector signal ranks these five.
        await _seed(pool, name, f"note {name}", embedding=_vec(1.0 - index * 0.1))


async def test_reranker_reorders_the_whole_pool_not_just_the_limit(
    pool: asyncpg.Pool,
) -> None:
    await _seed_five(pool)
    seen: list[list[str]] = []
    reranker = _stub_reranker(seen, favourite=["E.md", "D.md", "C.md", "B.md", "A.md"])

    hits = await search(pool, _query_embedder(), reranker, QUERY, limit=2)

    assert [hit.file_path for hit in hits] == ["E.md", "D.md"]
    # The cross-encoder saw the pool, not the caller's two rows: ranking a two-row list
    # could only reorder what the fusion already put on top.
    assert len(seen) == 1
    assert len(seen[0]) == len(["A.md", "B.md", "C.md", "D.md", "E.md"])
    assert SEARCH_CANDIDATES == 20


async def test_search_without_a_reranker_is_the_fusion_order(pool: asyncpg.Pool) -> None:
    await _seed_five(pool)

    off = await search(pool, _query_embedder(), RerankClient(""), QUERY, limit=2)
    fusion = await hybrid_search(pool, QUERY_VEC, QUERY, limit=2)

    assert [hit.file_path for hit in off] == [hit.file_path for hit in fusion]


async def test_a_failing_reranker_returns_the_fusion_order(pool: asyncpg.Pool) -> None:
    await _seed_five(pool)

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("reranker too slow", request=request)

    slow = RerankClient(
        "http://rerank.test/v1/rerank", transport=httpx.MockTransport(handler), model="stub"
    )
    hits = await search(pool, _query_embedder(), slow, QUERY, limit=2)
    fusion = await hybrid_search(pool, QUERY_VEC, QUERY, limit=2)

    assert [hit.file_path for hit in hits] == [hit.file_path for hit in fusion]

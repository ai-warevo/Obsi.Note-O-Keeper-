"""The `search_vault` pipeline: embed the query, fuse, then optionally rerank (task 026).

The two stages and their order live here rather than in `server.py` (which is at its
line budget) or in `repository.py` (which stays free of HTTP): the fusion returns a
candidate pool, and a configured cross-encoder re-orders that pool before the caller's
`limit` is taken from it. A reranker only improves the order of what the first stage
found, so it sees the whole pool and never learns that a note was missed.

An empty query is browse mode instead (task 028): listing a tag or a folder needs no
embedding, no fusion and no reranker, so it is one query in `repository.list_notes`.
"""

import asyncpg

from notekeeper_core.models import SearchHit, ToolError, ToolErrorCode
from notekeeper_mcp.storage.embedder import EmbeddingClient
from notekeeper_mcp.storage.repository import clamp_limit, hybrid_search, list_notes
from notekeeper_mcp.storage.reranker import RerankClient

# The candidate pool `search_vault` draws from (`docs/DATABASE.md` §4). A reranker can
# only re-order what the fusion found, so it gets all of these, not the caller's `limit`.
SEARCH_CANDIDATES = 20
# How much of a chunk the cross-encoder reads. Measured on the 65-question benchmark
# (task 026): the first 400 characters score recall@5 0.631, the full 1500-character
# snippet 0.600 - past its opening a chunk drifts onto other topics and dilutes the
# relevance score. It also halves the reranker's latency.
RERANK_DOCUMENT_CHARS = 400


async def search(
    pool: asyncpg.Pool,
    embedder: EmbeddingClient,
    reranker: RerankClient,
    query: str,
    *,
    tag: str = "",
    folder: str = "",
    limit: int = 5,
) -> list[SearchHit]:
    """Up to `limit` hits, best first; the fusion order when the reranker is off or fails.

    With the reranker off this is exactly the query `search_vault` ran before task 026:
    one fusion call for `limit` rows, nothing else. With it on, the same call is made for
    the full pool and the order comes back from the cross-encoder. With no query it lists
    the notes the tag or folder selects, ordered by path; with no query *and* no filter
    there is nothing to search or list, which is the tool's `empty_content` error.
    """
    wanted = clamp_limit(limit)
    needle = query.strip()
    if not needle:
        if not tag and not folder:
            raise ToolError("Pass a query, a tag or a folder.", code=ToolErrorCode.EMPTY_CONTENT)
        return await list_notes(pool, tag=tag, folder=folder, limit=wanted)
    vector = await embedder.embed_query(needle)
    if not reranker.enabled:
        return await hybrid_search(pool, vector, needle, tag=tag, folder=folder, limit=wanted)
    candidates = await hybrid_search(
        pool, vector, needle, tag=tag, folder=folder, limit=SEARCH_CANDIDATES
    )
    documents = [hit.snippet[:RERANK_DOCUMENT_CHARS] for hit in candidates]
    order = await reranker.order(needle, documents)
    if order is not None:
        candidates = [candidates[index] for index in order]
    return candidates[:wanted]

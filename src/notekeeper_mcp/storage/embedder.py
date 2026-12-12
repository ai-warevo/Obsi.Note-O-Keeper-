"""Async client for an OpenAI-compatible `/v1/embeddings` server.

The document and query prefixes are settings (`AI_EMBED_PREFIX_DOCUMENT`,
`AI_EMBED_PREFIX_QUERY`), never model names baked into code: each embedding model has
its own convention (`search_document: ` / `search_query: ` for nomic, `query: ` /
`passage: ` for e5, no document prefix for Qwen3). Chunks for storage and user queries
need *different* prefixes, and retrieval degrades badly without them.

`EMBEDDING_DIM` mirrors the `note_chunks.embedding` column and is deliberately not a
setting: two sources of truth for the vector size would let an index fill with vectors
of the wrong length instead of failing loudly.
"""

import logging
from collections.abc import Iterator, Sequence

import httpx

from notekeeper_core.models import ToolError, ToolErrorCode

log = logging.getLogger(__name__)

EMBEDDING_DIM = 1024
EMBED_BATCH_SIZE = 64
# Error bodies can be a whole HTML page; keep them out of tool output and logs.
_ERROR_BODY_LIMIT = 200


class DimensionMismatchError(ToolError):
    """The server answered with vectors the `note_chunks.embedding` column cannot hold.

    A `ToolError`, so a search reports it like any other failed exchange; the lifespan
    catches this one to refuse to start at all (task 025 decision 5).
    """


class EmbeddingClient:
    """Stateless HTTP client. Pass `transport` to intercept requests in tests.

    `api_key` goes out as `Authorization: Bearer` only when set: a local llama.cpp
    server neither needs nor expects the header. `model` is the server's model name or
    alias; it must still produce `EMBEDDING_DIM`-dimensional vectors, and it is what the
    indexer compares against the model the stored index was built with.
    """

    def __init__(
        self,
        embed_url: str,
        timeout_sec: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
        api_key: str = "",
        *,
        model: str,
        document_prefix: str = "",
        query_prefix: str = "",
    ) -> None:
        self._embed_url = embed_url
        self._timeout = httpx.Timeout(timeout_sec)
        self._transport = transport
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._model = model
        self._document_prefix = document_prefix
        self._query_prefix = query_prefix

    @property
    def model(self) -> str:
        """The configured model name: what `index_metadata` records for the index."""
        return self._model

    async def check(self) -> None:
        """Probe the server once, before anything is indexed.

        A transport or HTTP failure stays a plain `ToolError` (a down embedder only
        means nothing *new* gets indexed), while a `DimensionMismatchError` must stop
        the server: every vector it would write does not fit the column.
        """
        await self.embed_query("notekeeper startup probe")

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed chunk texts for storage. Empty input never touches the network."""
        vectors: list[list[float]] = []
        if not texts:
            return vectors
        async with self._client() as client:
            for batch in _batches(texts, EMBED_BATCH_SIZE):
                vectors.extend(await self._request(client, batch, self._document_prefix))
        return vectors

    async def embed_query(self, text: str) -> list[float]:
        """Embed a user search query: always a single text, always the query prefix."""
        async with self._client() as client:
            vectors = await self._request(client, [text], self._query_prefix)
        return vectors[0]

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            timeout=self._timeout, transport=self._transport, headers=self._headers
        )

    async def _request(
        self, client: httpx.AsyncClient, texts: Sequence[str], prefix: str
    ) -> list[list[float]]:
        try:
            response = await client.post(
                self._embed_url,
                json={"model": self._model, "input": [f"{prefix}{text}" for text in texts]},
            )
        except httpx.HTTPError as exc:
            # Server down, timeout or bad protocol: a `ToolError` like every other failed
            # exchange. Callers key on it to skip one file and keep the service up.
            detail = str(exc) or type(exc).__name__  # a read timeout has an empty message
            raise ToolError(
                f"Embedding request failed: {detail}", code=ToolErrorCode.UNEXPECTED
            ) from exc
        if response.status_code != 200:
            raise ToolError(
                f"Embedding request failed with HTTP {response.status_code}: "
                f"{response.text[:_ERROR_BODY_LIMIT]}",
                code=ToolErrorCode.UNEXPECTED,
            )
        return self._parse_vectors(response, len(texts))

    def _parse_vectors(self, response: httpx.Response, expected: int) -> list[list[float]]:
        """Validate the response body at the HTTP boundary, not at the call site."""
        try:
            vectors = [
                [float(value) for value in item["embedding"]] for item in response.json()["data"]
            ]
        except (KeyError, TypeError, ValueError) as exc:
            raise ToolError("Malformed embedding response.", code=ToolErrorCode.UNEXPECTED) from exc
        if len(vectors) != expected:
            raise ToolError(
                f"Embedding response length mismatch: got {len(vectors)}, expected {expected}.",
                code=ToolErrorCode.UNEXPECTED,
            )
        for vector in vectors:
            if len(vector) != EMBEDDING_DIM:
                raise DimensionMismatchError(
                    f"Model {self._model!r} returned {len(vector)}-dimensional vectors, "
                    f"but note_chunks.embedding is VECTOR({EMBEDDING_DIM}).",
                    code=ToolErrorCode.UNEXPECTED,
                )
        return vectors


async def guard_dimension(embedder: EmbeddingClient) -> None:
    """Refuse to start on a model whose vectors do not fit `note_chunks.embedding`.

    A down embedder only means nothing new is indexed while the tools keep serving; a
    *wrong* model would fill the column with vectors no cosine distance can compare, so
    that one stops the process with both numbers in the message (task 025 decision 5).
    """
    try:
        await embedder.check()
    except DimensionMismatchError as exc:
        raise RuntimeError(f"embedding model check failed: {exc.message}") from exc
    except ToolError as exc:
        log.warning("embedding server check failed (%s): indexing is degraded", exc)


def _batches(texts: Sequence[str], size: int) -> Iterator[list[str]]:
    for start in range(0, len(texts), size):
        yield list(texts[start : start + size])

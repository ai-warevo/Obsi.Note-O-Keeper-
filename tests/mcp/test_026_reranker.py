"""Reranker client: the optional second search stage (task 026).

Every case here is the fallback contract: a reranker that is off, unreachable, slow,
misconfigured or the wrong model must cost a search nothing but its order, never an
error. The DB half (a stub order actually honoured) lives in `test_008_hybrid_search.py`
next to the fusion it re-orders.
"""

import json
from typing import Any

import httpx

from notekeeper_mcp.storage.reranker import RerankClient


def _client(
    transport: httpx.AsyncBaseTransport, url: str = "http://rerank.test/v1/rerank"
) -> RerankClient:
    return RerankClient(url, transport=transport, model="bge-reranker-v2-m3")


def _canned(logits: list[float], seen: list[dict[str, Any]] | None = None) -> httpx.MockTransport:
    """Answer every request with `logits` as the raw (pre-sigmoid) relevance scores."""

    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(json.loads(request.content))
        results = [{"index": index, "relevance_score": score} for index, score in enumerate(logits)]
        return httpx.Response(200, json={"results": results})

    return httpx.MockTransport(handler)


def _verified(logits: list[float], seen: list[dict[str, Any]] | None = None) -> httpx.MockTransport:
    """`_canned`, but the sanity pair also answers correctly: verification passes first."""

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if seen is not None:
            seen.append(body)
        if len(body["documents"]) == 2 and body["documents"][0].startswith("Brew a V60"):
            scores = [4.8, -11.0]
        else:
            scores = logits
        results = [{"index": index, "relevance_score": score} for index, score in enumerate(scores)]
        return httpx.Response(200, json={"results": results})

    return httpx.MockTransport(handler)


def _refusing() -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"unexpected request to {request.url}")

    return httpx.MockTransport(handler)


async def test_disabled_client_returns_no_order_and_never_asks() -> None:
    client = _client(_refusing(), url="")
    assert client.enabled is False
    assert await client.order("v60 coffee", ["brew v60", "git rebase"]) is None
    assert await client.check() is False
    assert client.enabled is False


async def test_unreachable_reranker_keeps_the_fusion_order() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    client = _client(httpx.MockTransport(handler))
    assert await client.order("v60 coffee", ["brew v60", "git rebase"]) is None
    # Still enabled: a reranker that was merely down must be retried, not written off.
    assert client.enabled is True


async def test_order_follows_the_scores_and_sends_the_documents() -> None:
    seen: list[dict[str, Any]] = []
    client = _client(_verified([-5.0, 4.0, 0.0], seen))

    order = await client.order("v60 coffee", ["git rebase", "brew v60", "ssh keys"])

    assert order == [1, 2, 0]
    assert seen[-1] == {
        "model": "bge-reranker-v2-m3",
        "query": "v60 coffee",
        "documents": ["git rebase", "brew v60", "ssh keys"],
        "top_n": 3,
    }


async def test_empty_document_list_never_touches_the_network() -> None:
    client = _client(_refusing())
    assert await client.order("v60 coffee", []) is None


async def test_sanity_check_accepts_a_relevant_pair_high_and_unrelated_low() -> None:
    # The raw logits measured on `bge-reranker-v2-m3` for a relevant and an unrelated pair.
    client = _client(_canned([4.8, -11.0]))
    assert await client.check() is True
    assert client.enabled is True


async def test_sanity_check_disables_a_model_that_scores_the_unrelated_pair_high() -> None:
    seen: list[dict[str, Any]] = []
    client = _client(_canned([-2.0, 3.0], seen))

    assert await client.check() is False
    assert client.enabled is False
    # Disabled means disabled: no further request, so no wrong order can slip through.
    assert await client.order("v60 coffee", ["brew v60"]) is None
    assert len(seen) == 1


async def test_a_late_reranker_is_verified_on_the_next_search() -> None:
    """Still loading at startup must not cost the process its reranker."""
    state = {"up": False}

    def handler(request: httpx.Request) -> httpx.Response:
        if not state["up"]:
            raise httpx.ConnectError("model still loading", request=request)
        score = 4.8 if "V60" in request.content.decode() else -11.0
        return httpx.Response(200, json={"results": [{"index": 0, "relevance_score": score}]})

    client = _client(httpx.MockTransport(handler))
    assert await client.check() is False  # unverified, not disabled
    assert client.enabled is True
    assert await client.order("v60 coffee", ["nothing yet"]) is None  # still loading

    state["up"] = True
    assert await client.order("v60 coffee", ["V60 pour-over"]) == [0]


async def test_http_errors_and_malformed_bodies_fall_back() -> None:
    bodies = [
        httpx.Response(500, text="boom"),
        httpx.Response(200, text="not json"),
        httpx.Response(200, json={"results": [{"index": 7, "relevance_score": 1.0}]}),
        httpx.Response(200, json={"results": [{"index": 0, "relevance_score": "high"}]}),
        # NaN would win every comparison in a sort; it is rejected instead. Raw bytes:
        # `json.dumps` refuses to encode it, `json.loads` happily decodes it.
        httpx.Response(200, content=b'{"results": [{"index": 0, "relevance_score": NaN}]}'),
    ]
    for body in bodies:
        client = _client(httpx.MockTransport(lambda request, body=body: body))
        assert await client.order("v60 coffee", ["brew v60"]) is None, body
        assert client.enabled is True, body

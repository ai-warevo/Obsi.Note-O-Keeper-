"""Async client for llama.cpp's `/v1/rerank` (task 026).

A reranker re-orders the twenty candidates the hybrid search already found; it cannot
find a note the first stage missed. It is optional and never authoritative: with
`AI_RERANK_URL` empty, unreachable, slow, or answering with a model that does not score
relevance, `RerankClient.order()` returns `None` and the caller keeps the fusion order.
A reranker must never fail a search.

llama.cpp answers with the model's raw classification logit, not a probability, so the
score is squashed through a sigmoid here. That makes the documented sanity thresholds
model-independent (`bge-reranker-v2-m3` and `Qwen3-Reranker` both use sigmoid on their
own logit) and keeps the order identical, since sigmoid is monotone.
"""

import logging
import math
from collections.abc import Sequence

import httpx

from notekeeper_core.models import ToolError, ToolErrorCode

log = logging.getLogger(__name__)

# Decision 2 of task 026: a relevant pair must score high and an unrelated one near zero
# before any of this server's scores are used. A model that disagrees is the wrong model
# for the endpoint (community Qwen3-Reranker GGUFs shipped without their tensors,
# llama.cpp #16407), and its order is worse than the fusion's.
SANITY_QUERY = "how do I brew V60 pour-over coffee"
SANITY_RELEVANT = "Brew a V60 pour-over: 15 g of medium coffee, 250 g water at 94 C."
SANITY_UNRELATED = "Chapter 3: rebasing a branch onto another branch in Git."
SANITY_RELEVANT_MIN = 0.5
SANITY_UNRELATED_MAX = 0.1
# Error bodies can be a whole HTML page; keep them out of logs.
_ERROR_BODY_LIMIT = 200


class RerankClient:
    """`/v1/rerank` over HTTP; `transport` overrides it in tests."""

    def __init__(
        self,
        rerank_url: str,
        timeout_sec: float = 1.0,
        transport: httpx.AsyncBaseTransport | None = None,
        api_key: str = "",
        *,
        # llama.cpp serves one loaded model; the name is only for endpoints that route
        # by it. The sanity check, not this string, is what validates the model.
        model: str = "",
    ) -> None:
        self._url = rerank_url.strip()
        self._timeout = httpx.Timeout(timeout_sec)
        self._transport = transport
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._model = model
        # An empty URL is the "off" switch: every search then skips the extra stage.
        self._enabled = bool(self._url)
        # `None` = not verified yet (the server was down or still loading), `True` = the
        # sanity pair scored right, `False` = the model is wrong and its order is never used.
        self._verified: bool | None = None

    @property
    def enabled(self) -> bool:
        """Whether a search should ask this client for an order."""
        return self._enabled

    async def check(self) -> bool:
        """Startup probe: an invalid model is disabled here, not on every search."""
        return await self._verify()

    async def _verify(self) -> bool:
        """The sanity pair of decision 2, run once; `False` means "do not use the scores".

        A server that is down or still loading is *not* disabled - it is only unverified,
        and the next search probes again, so a reranker that starts late still gets used.
        A server that answers and scores the pair wrong is disabled for good: every order
        it would produce is wrong (a community Qwen3-Reranker GGUF without its tensors,
        llama.cpp #16407).
        """
        if not self._enabled:
            return False
        if self._verified is not None:
            return self._verified
        try:
            scores = await self._scores(SANITY_QUERY, [SANITY_RELEVANT, SANITY_UNRELATED])
        except ToolError as exc:
            log.warning("reranker check failed (%s): retried on the next search", exc)
            return False
        if scores[0] < SANITY_RELEVANT_MIN or scores[1] > SANITY_UNRELATED_MAX:
            self._enabled = False
            self._verified = False
            log.warning(
                "reranker is unusable: a relevant pair scored %.3f and an unrelated one "
                "%.3f (wrong model for AI_RERANK_URL?): reranking disabled",
                scores[0],
                scores[1],
            )
            return False
        self._verified = True
        return True

    async def order(self, query: str, documents: Sequence[str]) -> list[int] | None:
        """`documents`' indices best first; `None` means keep the fusion order."""
        if not documents or not await self._verify():
            return None
        try:
            scores = await self._scores(query, documents)
        except ToolError as exc:
            log.warning("reranker request failed (%s): keeping the fusion order", exc)
            return None
        return sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)

    async def _scores(self, query: str, documents: Sequence[str]) -> list[float]:
        async with httpx.AsyncClient(
            timeout=self._timeout, transport=self._transport, headers=self._headers
        ) as client:
            try:
                response = await client.post(
                    self._url,
                    json={
                        "model": self._model,
                        "query": query,
                        "documents": list(documents),
                        "top_n": len(documents),
                    },
                )
            except httpx.HTTPError as exc:
                detail = str(exc) or type(exc).__name__  # a read timeout has no message
                raise ToolError(
                    f"Rerank request failed: {detail}", code=ToolErrorCode.UNEXPECTED
                ) from exc
        if response.status_code != 200:
            raise ToolError(
                f"Rerank request failed with HTTP {response.status_code}: "
                f"{response.text[:_ERROR_BODY_LIMIT]}",
                code=ToolErrorCode.UNEXPECTED,
            )
        return self._parse_scores(response, len(documents))

    def _parse_scores(self, response: httpx.Response, expected: int) -> list[float]:
        """Validate the body at the HTTP boundary; missing indices score lowest."""
        try:
            results = response.json()["results"]
            scores = [0.0] * expected
            for item in results:
                scores[int(item["index"])] = _sigmoid(float(item["relevance_score"]))
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            raise ToolError("Malformed rerank response.", code=ToolErrorCode.UNEXPECTED) from exc
        return scores


def _sigmoid(value: float) -> float:
    """Map a logit to a relevance probability, as the reranker's own model card does."""
    if not math.isfinite(value):
        raise ValueError(f"non-finite rerank score: {value}")
    # tanh form: no OverflowError for the large negative logits an unrelated pair gets.
    return 0.5 * (1.0 + math.tanh(value / 2.0))

"""One grammar-constrained model call as an assistant message, traced (`steps.py`).

Split out of `workflow.py` when the empty-reply retry pushed it past `AGENTS.md` §2's
300-line cap: the loop stays in `workflow.py`, this module only talks to the model.
"""

from __future__ import annotations

import logging
import time
from typing import Any, cast

from openai.types.chat import ChatCompletionMessageParam

from notekeeper_bot.config import BotSettings
from notekeeper_bot.graph.steps import (
    APOLOGY,
    EMPTY_REPLY,
    MODEL_UNAVAILABLE,
    STEP_FORMAT,
    TEMPLATE_KWARGS,
    is_empty_reply,
    step_message,
)
from notekeeper_bot.observability import record_llm

log = logging.getLogger(__name__)


async def _call(
    model: Any,
    settings: BotSettings,
    tracer: Any,
    messages: list[dict[str, Any]],
    *,
    trace: str,
    step: int,
    chat_id: int,
) -> dict[str, Any] | None:
    """One request and its trace row; `None` when the model server failed."""
    started = time.perf_counter()
    try:
        completion = await model.chat.completions.create(
            model=settings.ai_llm_model,
            # The state holds plain dicts on purpose (`graph/state.py`); the SDK wants
            # its own TypedDicts, and the wire bytes are identical either way.
            messages=cast(list[ChatCompletionMessageParam], messages),
            # One grammar for every step: the model can only render a valid step.
            # The SDK types this parameter as a class; on the wire it is this dict.
            response_format=cast(Any, STEP_FORMAT),
            max_tokens=settings.max_tokens,  # `AGENTS.md` §2 pins 1024
            temperature=0.0,
            extra_body={"chat_template_kwargs": TEMPLATE_KWARGS},
        )
    except Exception:
        record_llm("error", time.perf_counter() - started, 0, 0)
        log.exception("step=%s model call failed", step)
        return None
    latency_ms = int((time.perf_counter() - started) * 1000)
    choice = completion.choices[0] if completion.choices else None
    prompt_tokens = int(getattr(completion.usage, "prompt_tokens", 0) or 0)
    completion_tokens = int(getattr(completion.usage, "completion_tokens", 0) or 0)
    record_llm("ok", latency_ms / 1000, prompt_tokens, completion_tokens)
    assistant = step_message(
        choice.message.content if choice else None,
        cut_off=bool(choice and choice.finish_reason == "length"),
        max_tokens=settings.max_tokens,
    )
    await tracer.record(
        trace_id=trace,
        chat_id=chat_id,
        step=step,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        latency_ms=latency_ms,
        tool_calls=[str(call["function"]["name"]) for call in assistant.get("tool_calls") or []],
    )
    return assistant


async def model_step(
    model: Any,
    settings: BotSettings,
    tracer: Any,
    messages: list[dict[str, Any]],
    *,
    trace: str,
    step: int,
    chat_id: int,
) -> dict[str, Any]:
    """One grammar-constrained step as an assistant message, traced and counted.

    A failed call ends the step with a fixed sentence instead of raising: the user is
    owed an answer, never silence, and a correction that failed just carries no call.
    An empty reply gets one focused request; a second one ends with `APOLOGY`.
    """
    request = list(messages)
    for attempt in (1, 2):
        assistant = await _call(
            model, settings, tracer, request, trace=trace, step=step, chat_id=chat_id
        )
        if assistant is None:
            return {"role": "assistant", "content": MODEL_UNAVAILABLE}
        if not is_empty_reply(assistant):
            return assistant
        if attempt == 1:
            request += [assistant, {"role": "user", "content": EMPTY_REPLY}]
    return {"role": "assistant", "content": APOLOGY}

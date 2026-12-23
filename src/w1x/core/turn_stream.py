"""Streaming turn execution and tool-error classification helpers for Ollama chat."""
from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from typing import Any

from .. import config as config_mod
from .context_budget import ContextBudget, fit_tools_to_context


@dataclass(frozen=True, slots=True)
class StreamResult:
    """Typed result of a single streaming call to the model."""

    answer: str
    thinking: str
    tool_calls: list[Any]
    last_chunk: Any
    interrupted: bool
    retry_no_tools: bool


def resolve_stream_tools(
    *,
    force_final_answer: bool,
    followup_tool_functions: list[Callable[..., Any]] | None,
    available_tools_fn: Callable[[], list[Callable[..., Any]]],
    num_ctx: int,
) -> list[Callable[..., Any]] | None:
    """Select and context-fit the tool functions active for this streaming call."""
    if not force_final_answer:
        candidate = available_tools_fn()
    elif followup_tool_functions:
        candidate = followup_tool_functions
    else:
        return None
    fitted, _ = fit_tools_to_context(candidate, num_ctx)
    return fitted or None


def is_retryable_tool_error(error_msg: str, *, has_tools: bool, has_output: bool) -> bool:
    """Return True if an error indicates the model/template rejected tool definitions."""
    if not has_tools or has_output:
        return False
    err_lower = error_msg.lower()
    return (
        "xml syntax error" in err_lower
        or "does not support tools" in err_lower
        or "does not support tool_calls" in err_lower
        or "invalid tool" in err_lower
        or "unknown field \"tool_calls\"" in err_lower
    )


@dataclass(slots=True)
class _StreamAccumulator:
    answer: str = ""
    thinking: str = ""
    tool_calls: list[Any] = field(default_factory=list)
    last_chunk: Any = None


def _consume_stream(
    stream: Any,
    stream_context: AbstractContextManager[Callable[[str, str], None]],
    acc: _StreamAccumulator,
) -> None:
    with stream_context as notify_chunk:
        for chunk in stream:
            acc.last_chunk = chunk
            msg = getattr(chunk, "message", None)
            if msg is None:
                continue
            chunk_thinking = getattr(msg, "thinking", None) or ""
            chunk_answer = getattr(msg, "content", None) or ""
            chunk_tools = getattr(msg, "tool_calls", None) or []
            if chunk_tools:
                acc.tool_calls.extend(chunk_tools)
            if chunk_thinking:
                acc.thinking += chunk_thinking
            if chunk_answer:
                acc.answer += chunk_answer
            notify_chunk(acc.thinking, acc.answer)


def _close_stream_quietly(stream: Any) -> None:
    if stream is None:
        return
    close = getattr(stream, "close", None)
    if callable(close):
        try:
            close()
        except Exception as err:
            config_mod.logger.debug("Failed to close Ollama stream cleanly: %s", err)


def stream_model_turn(
    *,
    chat_fn: Callable[..., Any],
    model: str,
    working_messages: list[dict[str, Any]],
    think_mode: bool | str,
    force_final_answer: bool,
    followup_tool_functions: list[Callable[..., Any]] | None,
    available_tools_fn: Callable[[], list[Callable[..., Any]]],
    stream_context_factory: Callable[[], AbstractContextManager[Callable[[str, str], None]]],
    on_chunk: Callable[[str, str], None] | None = None,
    num_ctx: int | None = None,
    active_tools: list[Callable[..., Any]] | None = None,
    tools_resolved: bool = False,
) -> StreamResult:
    """Execute one streaming Ollama request and handle retryable tool rejections."""
    resolved_ctx = config_mod.get_context_tokens() if num_ctx is None else num_ctx
    resolved_tools = (
        active_tools
        if tools_resolved
        else resolve_stream_tools(
            force_final_answer=force_final_answer,
            followup_tool_functions=followup_tool_functions,
            available_tools_fn=available_tools_fn,
            num_ctx=resolved_ctx,
        )
    )
    budget = ContextBudget.for_context(resolved_tools, num_ctx=resolved_ctx)
    chat_arguments: dict[str, Any] = {
        "model": model,
        "messages": working_messages,
        "stream": True,
        "think": think_mode,
        "keep_alive": config_mod.get_keep_alive(),
        "options": {
            "temperature": 0.55 if force_final_answer else 0.72,
            "top_p": 0.9,
            "repeat_penalty": 1.1,
            "num_ctx": resolved_ctx,
            "num_predict": budget.response_reserve,
        },
    }
    if resolved_tools:
        chat_arguments["tools"] = resolved_tools

    stream_context: AbstractContextManager[Callable[[str, str], None]] = (
        nullcontext(on_chunk) if on_chunk is not None else stream_context_factory()
    )
    acc = _StreamAccumulator()
    interrupted = False
    stream = None
    try:
        stream = chat_fn(**chat_arguments)
        _consume_stream(stream, stream_context, acc)
    except KeyboardInterrupt:
        interrupted = True
    except Exception as error:
        if is_retryable_tool_error(
            str(error),
            has_tools=bool(chat_arguments.get("tools")),
            has_output=bool(acc.answer or acc.thinking or acc.tool_calls),
        ):
            return StreamResult(
                answer="",
                thinking="",
                tool_calls=[],
                last_chunk=None,
                interrupted=False,
                retry_no_tools=True,
            )
        raise
    finally:
        _close_stream_quietly(stream)

    return StreamResult(
        answer=acc.answer,
        thinking=acc.thinking,
        tool_calls=acc.tool_calls,
        last_chunk=acc.last_chunk,
        interrupted=interrupted,
        retry_no_tools=False,
    )

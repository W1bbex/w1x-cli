"""Model response generation engine, streaming, and tool orchestration."""
from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from typing import Any, Protocol

from .. import config as config_mod
from ..config import MAX_TOOL_ROUNDS
from ..tools.antigravity import ask_antigravity
from ..tools.registry import TOOL_FUNCTIONS
from ..types import ChatMessage, StatsRecord
from .context_budget import ContextBudget, fit_messages_to_budget, fit_tools_to_context
from .engine_rounds import (
    TurnState,
    finalize_tool_limit_reached,
    handle_stream_completion,
    handle_text_outcome,
    latest_user_text,
    run_tool_round,
    weak_tool_answer,
)
from .ollama_client import chat
from .prompt_prep import prepare_turn_or_shortcut_with_notices
from .shortcuts import ShortcutReply
from .stats import collect_stats, merge_stats
from .turn_stream import StreamResult, stream_model_turn

__all__ = [
    "EnginePresenter",
    "generate_answer",
    "weak_tool_answer",
]


class EnginePresenter(Protocol):
    """Transport-agnostic presenter protocol for generation engine events."""

    def notice(self, text: str) -> None: ...

    def assistant_header(self) -> None: ...

    def tool_label(self, label: str) -> None: ...

    def assistant_label(self, label: str) -> None: ...

    def assistant_message(self, text: str) -> None: ...

    def shortcut_reply(self, answer: str, *, tool_label: str | None = None) -> None: ...

    def passthrough_reply(self, answer: str, *, label: str = "Ответ ›") -> None: ...

    def response_stream(self) -> AbstractContextManager[Callable[[str, str], None]]: ...

    def run_with_spinner(
        self,
        label: str,
        action: Callable[[], Any],
        *,
        on_interrupt: Callable[[], None] | None = None,
    ) -> Any: ...

    def confirm_python(self, code: str, purpose: str, inputs: str) -> bool: ...

    def show_search_results(self, query: str, results: Sequence[Mapping[str, object]]) -> None: ...


def _available_tools_for_turn(allow_antigravity: bool) -> list[Callable[..., Any]]:
    if allow_antigravity:
        return list(TOOL_FUNCTIONS)
    return [
        fn
        for fn in TOOL_FUNCTIONS
        if fn is not ask_antigravity and getattr(fn, "__name__", "") != "ask_antigravity"
    ]


def _stream_model_turn(
    model: str,
    working_messages: list[dict[str, Any]],
    think_mode: bool | str,
    force_final_answer: bool,
    followup_tool_functions: list[Callable[..., Any]] | None,
    on_chunk: Callable[[str, str], None] | None = None,
    *,
    presenter: EnginePresenter,
    allow_antigravity: bool = False,
    num_ctx: int | None = None,
    active_tools: list[Callable[..., Any]] | None = None,
    tools_resolved: bool = False,
) -> StreamResult:
    """Run one streaming request to Ollama and return result plus retry flag."""
    return stream_model_turn(
        chat_fn=chat,
        model=model,
        working_messages=working_messages,
        think_mode=think_mode,
        force_final_answer=force_final_answer,
        followup_tool_functions=followup_tool_functions,
        available_tools_fn=lambda: _available_tools_for_turn(allow_antigravity),
        stream_context_factory=presenter.response_stream,
        on_chunk=on_chunk,
        num_ctx=num_ctx,
        active_tools=active_tools,
        tools_resolved=tools_resolved,
    )


def _prepare_turn_state(
    model: str,
    messages: Sequence[ChatMessage],
    think_mode: bool | str,
    *,
    allow_antigravity: bool,
    presenter: EnginePresenter,
    request_started_ns: int,
    num_ctx: int,
) -> tuple[ShortcutReply | None, TurnState | None]:
    raw_last_user_text = next(
        (item["content"] for item in reversed(messages) if item.get("role") == "user"),
        "",
    )
    initial_tools, tools_dropped = fit_tools_to_context(
        _available_tools_for_turn(allow_antigravity),
        num_ctx,
    )
    shortcut_reply, working_messages, prep_notices = prepare_turn_or_shortcut_with_notices(
        model,
        messages,
        raw_last_user_text,
        request_started_ns,
        tools_override=initial_tools,
        num_ctx=num_ctx,
    )
    if shortcut_reply is not None:
        presenter.shortcut_reply(
            shortcut_reply.answer, tool_label=shortcut_reply.tool_label
        )
        return shortcut_reply, None

    assert working_messages is not None
    state = TurnState(
        model=model,
        messages=messages,
        think_mode=think_mode,
        allow_antigravity=allow_antigravity,
        request_started_ns=request_started_ns,
        raw_last_user_text=raw_last_user_text,
        last_user_text=raw_last_user_text,
        working_messages=working_messages,
        presenter=presenter,
        num_ctx=num_ctx,
    )
    if tools_dropped:
        state.emit_notice(
            "Контекст модели невелик — часть или все схемы инструментов отключены."
        )
    for notice in prep_notices:
        state.emit_notice(notice)

    working_user_text = latest_user_text(working_messages)
    if working_user_text and working_user_text != raw_last_user_text:
        state.last_user_text = working_user_text
    return None, state


def _prepare_step_context(
    state: TurnState,
) -> tuple[int, list[Callable[..., Any]] | None]:
    step_num_ctx = state.num_ctx if state.num_ctx is not None else config_mod.get_context_tokens()
    active_tools: list[Callable[..., Any]] | None = None
    step_tools_dropped = False
    if not (state.force_final_answer and not state.followup_tool_functions):
        candidate_active = (
            state.followup_tool_functions
            if state.force_final_answer
            else _available_tools_for_turn(state.allow_antigravity)
        )
        fitted_active, step_tools_dropped = fit_tools_to_context(candidate_active, step_num_ctx)
        active_tools = fitted_active or None
    if step_tools_dropped:
        state.emit_notice(
            "Контекст модели невелик — часть или все схемы инструментов отключены."
        )

    state.working_messages, step_notices = fit_messages_to_budget(
        state.working_messages,
        tools=active_tools,
        num_ctx=step_num_ctx,
    )
    for notice in step_notices:
        state.emit_notice(notice)
    step_budget = ContextBudget.for_context(active_tools, num_ctx=step_num_ctx)
    if not step_budget.fits(state.working_messages):
        config_mod.logger.debug(
            "Working messages still exceed input budget (%d > %d tokens)",
            step_budget.messages_tokens(state.working_messages),
            step_budget.input_budget,
        )
    if not state.tools_used:
        synced_user_text = latest_user_text(state.working_messages)
        if synced_user_text:
            state.last_user_text = synced_user_text
    return step_num_ctx, active_tools


def _handle_retry_without_tools(state: TurnState) -> None:
    state.emit_notice(
        "Модель или шаблон не поддержали вызов инструментов — повторяю ответ напрямую."
    )
    state.force_final_answer = True
    state.followup_tool_functions = None
    if not state.tools_used:
        _, rebuilt, rebuild_notices = prepare_turn_or_shortcut_with_notices(
            state.model,
            state.messages,
            state.raw_last_user_text,
            state.request_started_ns,
            tools_override=[],
            include_tool_instructions=False,
            num_ctx=state.num_ctx,
        )
        if rebuilt is not None:
            state.working_messages = rebuilt
            state.last_user_text = state.raw_last_user_text
            for notice in rebuild_notices:
                state.emit_notice(notice)


def _record_step_stats(
    state: TurnState,
    last_chunk: Any,
    active_tools: list[Callable[..., Any]] | None,
    step_num_ctx: int,
) -> None:
    step_stats = collect_stats(last_chunk)
    if step_stats and step_stats.get("prompt_tokens", 0) > 0:
        step_budget = ContextBudget.for_context(active_tools, num_ctx=step_num_ctx)
        est_prompt = step_budget.messages_tokens(state.working_messages) + step_budget.tools_tokens
        actual_prompt = int(step_stats["prompt_tokens"])
        config_mod.logger.debug(
            "Token estimate calibration: est=%d actual=%d ratio=%.2f ctx=%d",
            est_prompt,
            actual_prompt,
            est_prompt / actual_prompt,
            step_num_ctx,
        )
    state.aggregate_stats = merge_stats(state.aggregate_stats, step_stats)


def generate_answer(
    model: str,
    messages: Sequence[ChatMessage],
    think_mode: bool | str,
    *,
    allow_antigravity: bool = False,
    presenter: EnginePresenter,
) -> tuple[str, StatsRecord | None, bool]:
    """Generate a model answer executing up to MAX_TOOL_ROUNDS tool rounds."""
    request_started_ns = time.perf_counter_ns()
    turn_num_ctx = config_mod.get_context_tokens()
    shortcut_reply, state = _prepare_turn_state(
        model,
        messages,
        think_mode,
        allow_antigravity=allow_antigravity,
        presenter=presenter,
        request_started_ns=request_started_ns,
        num_ctx=turn_num_ctx,
    )
    if shortcut_reply is not None:
        return shortcut_reply.answer, shortcut_reply.stats, shortcut_reply.interrupted
    assert state is not None

    presenter.assistant_header()
    max_loop_attempts = MAX_TOOL_ROUNDS + 3
    for _attempt in range(max_loop_attempts):
        step_num_ctx, active_tools = _prepare_step_context(state)
        step = _stream_model_turn(
            model,
            state.working_messages,
            think_mode,
            state.force_final_answer,
            state.followup_tool_functions,
            presenter=presenter,
            allow_antigravity=allow_antigravity,
            num_ctx=step_num_ctx,
            active_tools=active_tools,
            tools_resolved=True,
        )
        if step.retry_no_tools:
            _handle_retry_without_tools(state)
            continue

        _record_step_stats(state, step.last_chunk, active_tools, step_num_ctx)
        step_budget = ContextBudget.for_context(active_tools, num_ctx=step_num_ctx)
        completion = handle_stream_completion(
            state,
            step,
            max_response_tokens=step_budget.response_reserve,
        )
        if completion is not None:
            return completion

        if not step.tool_calls:
            outcome = handle_text_outcome(state, step)
            if outcome is not None:
                return outcome
            continue

        if state.tool_rounds_used >= MAX_TOOL_ROUNDS:
            break
        state.working_messages.append(
            {
                "role": "assistant",
                "thinking": step.thinking,
                "content": step.answer,
                "tool_calls": step.tool_calls,
            }
        )
        round_outcome = run_tool_round(state, step.tool_calls, active_tools)
        if round_outcome is not None:
            return round_outcome

    return finalize_tool_limit_reached(state)

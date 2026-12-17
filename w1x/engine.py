"""Движок генерации ответов модели, стриминг и оркестрация инструментов."""
import contextvars
import inspect
import re
import time
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from typing import Any, Protocol

from ollama import chat

from . import config as config_mod
from .config import (
    MAX_TOOL_ROUNDS,
    get_context_tokens,
    get_keep_alive,
)
from .prompt_prep import (
    TRUNCATION_MARKER,
    ContextBudget,
    ShortcutReply,
    fit_messages_to_budget,
    fit_tools_to_context,
    prepare_turn_or_shortcut,
    truncate_text_to_token_budget,
)
from .stats import collect_stats, finalize_stats, merge_stats
from .terminal import (
    live_response_stream,
    render_assistant_header,
    render_message,
    render_passthrough_reply,
    render_shortcut_reply,
    run_with_spinner,
)
from .tools.antigravity import agy_cancellation_scope, ask_antigravity
from .tools.datetime_tool import calculate_datetime
from .tools.math_tool import calculate_expression
from .tools.registry import (
    DIRECT_PASSTHROUGH_TOOLS,
    TOOL_FUNCTIONS,
    execute_tool_call,
)
from .types import ChatMessage, StatsRecord

_DEFAULT_GET_CONTEXT_TOKENS = get_context_tokens

_ALLOW_ANTIGRAVITY_CTX: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "w1x_allow_antigravity", default=False
)


class EnginePresenter(Protocol):
    """Интерфейс вывода событий движка генерации независимо от транспорта/UI."""

    def notice(self, text: str) -> None: ...

    def assistant_header(self) -> None: ...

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


class TerminalEnginePresenter:
    """Реализация EnginePresenter поверх терминального рендерера Rich."""

    def notice(self, text: str) -> None:
        render_message(text, role="notice")

    def assistant_header(self) -> None:
        render_assistant_header()

    def assistant_label(self, label: str) -> None:
        render_message(label, role="assistant_label")

    def assistant_message(self, text: str) -> None:
        render_message(text, role="assistant")

    def shortcut_reply(self, answer: str, *, tool_label: str | None = None) -> None:
        render_shortcut_reply(answer, tool_label=tool_label)

    def passthrough_reply(self, answer: str, *, label: str = "Ответ ›") -> None:
        render_passthrough_reply(answer, label=label)

    def response_stream(self) -> AbstractContextManager[Callable[[str, str], None]]:
        return live_response_stream()

    def run_with_spinner(
        self,
        label: str,
        action: Callable[[], Any],
        *,
        on_interrupt: Callable[[], None] | None = None,
    ) -> Any:
        return run_with_spinner(label, action, on_interrupt=on_interrupt)


@dataclass(frozen=True)
class _StreamResult:
    """Типизированный результат одного потокового обращения к модели."""

    answer: str
    thinking: str
    tool_calls: list[Any]
    last_chunk: Any
    interrupted: bool
    retry_no_tools: bool


@dataclass
class _TurnState:
    """Мутабельное состояние одного цикла генерации ответа с раундами инструментов."""

    model: str
    messages: Sequence[ChatMessage]
    think_mode: bool | str
    allow_antigravity: bool
    request_started_ns: int
    raw_last_user_text: str
    last_user_text: str
    working_messages: list[dict[str, Any]]
    presenter: EnginePresenter
    emitted_notices: set[str] = field(default_factory=set)
    aggregate_stats: StatsRecord | None = None
    tools_used: bool = False
    force_final_answer: bool = False
    followup_tool_functions: list[Callable[..., Any]] | None = None
    recovery_attempted: bool = False
    compact_tool_results: list[str] = field(default_factory=list)
    tool_rounds_used: int = 0

    def emit_notice(self, message: str) -> None:
        if message not in self.emitted_notices:
            self.emitted_notices.add(message)
            self.presenter.notice(message)


def _supports_kwarg(fn: Callable[..., Any], name: str) -> bool:
    """Проверить через inspect.signature, принимает ли вызываемый объект именованный аргумент."""
    try:
        sig = inspect.signature(fn)
    except (ValueError, TypeError):
        return False
    return name in sig.parameters or any(
        param.kind == inspect.Parameter.VAR_KEYWORD
        for param in sig.parameters.values()
    )


def _call_with_supported_kwargs(
    fn: Callable[..., Any],
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Вызвать fn, отфильтровав неподдерживаемые опциональные kwargs по его сигнатуре."""
    try:
        sig = inspect.signature(fn)
        params = sig.parameters
        has_var_kw = any(
            param.kind == inspect.Parameter.VAR_KEYWORD
            for param in params.values()
        )
        accepted_kwargs = (
            kwargs
            if has_var_kw
            else {k: v for k, v in kwargs.items() if k in params}
        )
    except (ValueError, TypeError):
        accepted_kwargs = {}
    return fn(*args, **accepted_kwargs)


def _resolve_context_tokens() -> int:
    if get_context_tokens is not _DEFAULT_GET_CONTEXT_TOKENS:
        return get_context_tokens()
    return config_mod.get_context_tokens()


def _available_tools_for_turn(allow_antigravity: bool) -> list[Callable[..., Any]]:
    if allow_antigravity:
        return list(TOOL_FUNCTIONS)
    return [
        fn
        for fn in TOOL_FUNCTIONS
        if fn is not ask_antigravity and getattr(fn, "__name__", "") != "ask_antigravity"
    ]


def weak_tool_answer(text: str) -> bool:
    """Проверить, является ли ответ модели пустым, отказом или сигналом ESCALATE."""
    normalized = " ".join(text.lower().split())
    if not normalized or re.fullmatch(r"(?:пожалуйста[,\s]+)?escalate[!.]?", normalized):
        return True
    return bool(
        re.search(
            r"^(?:(?:к\s+сожалению|извините)[,\s]+)?(?:я\s+)?"
            r"(?:не\s+могу|не\s+удалось|не\s+получилось|"
            r"не\s+нашел|не\s+наш[её]л|не\s+вижу|нет\s+информации)",
            normalized,
        )
        or re.search(
            r"(?:поиск|инструмент)[^.!?\n]{0,80}(?:не\s+дал|не\s+вернул|не\s+помог|вернул\s+ошибк|завершился\s+с?\s*ошибк|выдал\s+ошибк)",
            normalized,
        )
    )


def _stream_model_turn(
    model: str,
    working_messages: list[dict[str, Any]],
    think_mode: bool | str,
    force_final_answer: bool,
    followup_tool_functions: list[Callable[..., Any]] | None,
    on_chunk: Callable[[str, str], None] | None = None,
    *,
    presenter: EnginePresenter | None = None,
) -> tuple[str, str, list[Any], Any, bool, bool]:
    """Выполнить один потоковый запрос к Ollama и вернуть результат и флаг повтора без tools."""
    active_presenter = presenter if presenter is not None else TerminalEnginePresenter()
    answer = ""
    thinking = ""
    tool_calls: list[Any] = []
    last_chunk = None
    interrupted = False
    stream = None
    num_ctx = _resolve_context_tokens()
    active_chat_tools: list[Callable[..., Any]] | None = None
    if not force_final_answer:
        candidate_tools = _available_tools_for_turn(_ALLOW_ANTIGRAVITY_CTX.get())
        fitted_tools, _ = fit_tools_to_context(candidate_tools, num_ctx)
        if fitted_tools:
            active_chat_tools = fitted_tools
    elif followup_tool_functions:
        fitted_tools, _ = fit_tools_to_context(followup_tool_functions, num_ctx)
        if fitted_tools:
            active_chat_tools = fitted_tools

    budget = ContextBudget.for_context(active_chat_tools, num_ctx=num_ctx)
    effective_num_predict = budget.response_reserve
    chat_arguments: dict[str, Any] = {
        "model": model,
        "messages": working_messages,
        "stream": True,
        "think": think_mode,
        "keep_alive": get_keep_alive(),
        "options": {
            "temperature": 0.55 if force_final_answer else 0.72,
            "top_p": 0.9,
            "repeat_penalty": 1.1,
            "num_ctx": num_ctx,
            "num_predict": effective_num_predict,
        },
    }
    if active_chat_tools:
        chat_arguments["tools"] = active_chat_tools

    stream_context = (
        nullcontext(on_chunk) if on_chunk is not None else active_presenter.response_stream()
    )
    try:
        stream = chat(**chat_arguments)
        with stream_context as notify_chunk:
            for chunk in stream:
                last_chunk = chunk
                chunk_thinking = getattr(chunk.message, "thinking", None) or ""
                chunk_answer = getattr(chunk.message, "content", None) or ""
                chunk_tools = getattr(chunk.message, "tool_calls", None) or []
                if chunk_tools:
                    tool_calls.extend(chunk_tools)
                if chunk_thinking:
                    thinking += chunk_thinking
                if chunk_answer:
                    answer += chunk_answer
                notify_chunk(thinking, answer)
    except KeyboardInterrupt:
        interrupted = True
    except Exception as error:
        error_msg = str(error)
        err_lower = error_msg.lower()
        if (
            chat_arguments.get("tools")
            and not answer
            and not thinking
            and (
                "XML syntax error" in error_msg
                or "does not support tools" in err_lower
                or "invalid tool" in err_lower
                or "tool_calls" in err_lower
            )
        ):
            return "", "", [], None, False, True
        raise error
    finally:
        if stream is not None:
            close = getattr(stream, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass

    return answer, thinking, tool_calls, last_chunk, interrupted, False


def _escalate_weak_answer(
    last_user_text: str,
    answer: str,
    compact_tool_results: list[str],
    aggregate_stats: StatsRecord | None,
    request_started_ns: int,
    *,
    allow_antigravity: bool = True,
    presenter: EnginePresenter | None = None,
) -> tuple[str, StatsRecord | None, bool]:
    """Передать вопрос в Antigravity после неудачной локальной попытки восстановления."""
    if not allow_antigravity:
        return answer, finalize_stats(aggregate_stats, request_started_ns), False
    active_presenter = presenter if presenter is not None else TerminalEnginePresenter()
    active_presenter.notice(
        "Две локальные попытки не дали нормального ответа — ESCALATE"
    )
    try:
        with agy_cancellation_scope() as (cancel_event, cancel_agy):
            escalated = active_presenter.run_with_spinner(
                "Antigravity думает...",
                lambda: (
                    "ESCALATE_ERROR: Antigravity отменена пользователем."
                    if cancel_event.is_set()
                    else ask_antigravity(
                        last_user_text,
                        "\n\n".join(compact_tool_results)[-1200:],
                    )
                ),
                on_interrupt=cancel_agy,
            )
    except KeyboardInterrupt:
        return answer, finalize_stats(aggregate_stats, request_started_ns), True

    if escalated.startswith("ESCALATE_ERROR:"):
        active_presenter.notice(escalated)
        return "", finalize_stats(aggregate_stats, request_started_ns), False

    active_presenter.assistant_label("Antigravity ›")
    active_presenter.assistant_message(escalated)
    return escalated, finalize_stats(aggregate_stats, request_started_ns), False


def _execute_tool_batch(
    tool_calls: list[Any],
    working_messages: list[dict[str, Any]],
    compact_tool_results: list[str],
    *,
    allow_antigravity: bool = True,
    allowed_tools: Sequence[Callable[..., Any]] | None = None,
) -> list[tuple[str, str]]:
    """Выполнить пакет вызовов инструментов и зафиксировать результаты в истории."""
    allowed_names = (
        {getattr(fn, "__name__", "") for fn in allowed_tools}
        if allowed_tools is not None
        else None
    )
    round_tool_results: list[tuple[str, str]] = []
    for call in tool_calls:
        if not allow_antigravity and call.function.name == "ask_antigravity":
            result = (
                "Инструмент ask_antigravity отключён для этого запроса: "
                "пользователь отказался передавать задачу Antigravity. "
                "Ответь самостоятельно на основе доступных данных."
            )
        elif allowed_names is not None and call.function.name not in allowed_names:
            result = (
                f"Инструмент {call.function.name} не разрешён на этом шаге диалога. "
                "Ответь на основе уже полученных данных."
            )
        else:
            result = _call_with_supported_kwargs(
                execute_tool_call,
                call,
                allow_antigravity=allow_antigravity,
                allowed_tools=allowed_tools,
            )
        round_tool_results.append((call.function.name, result))
        compact_tool_results.append(f"{call.function.name}: {result[:2200]}")
        working_messages.append(
            {
                "role": "tool",
                "tool_name": call.function.name,
                "content": result,
            }
        )
    return round_tool_results


def _build_round_instruction(
    tool_rounds_used: int, used_names: set[str]
) -> tuple[bool, list[Callable[..., Any]] | None, str]:
    """Определить параметры следующего раунда диалога после вызова инструментов."""
    if (
        tool_rounds_used >= MAX_TOOL_ROUNDS
        or "search_web" in used_names
        or "run_python_code" in used_names
        or "memory" in used_names
    ):
        followup_tools: list[Callable[..., Any]] | None = (
            [calculate_datetime, calculate_expression]
            if "search_web" in used_names and tool_rounds_used < MAX_TOOL_ROUNDS
            else None
        )
        tool_rule = (
            "При необходимости точного подсчёта допустимы только calculate_expression и calculate_datetime; "
            "повторный поиск и прочие инструменты не вызывай."
            if followup_tools
            else "Не вызывай никакие инструменты."
        )
        instruction = (
            "Теперь сформулируй итоговый, естественный и дружелюбный ответ для пользователя на основе полученных данных. "
            "Если использовалась память — ответь человеческим языком (например: 'Твоего хомяка зовут Ракета!'), без служебных маркеров. "
            "Если пользователь просил написать код — предоставь чистый код в блоке ```python ... ```. "
            + tool_rule
        )
        return True, followup_tools, instruction

    if tool_rounds_used == 1:
        return (
            False,
            None,
            "Проанализируй полученный результат. Если всё понятно — начни с прямого вывода и дай итоговый ответ.",
        )

    return (
        True,
        None,
        "Теперь ответь на исходный вопрос, используя результаты проверок выше. "
        "Начни с прямого вывода. Не вызывай никакие инструменты.",
    )


def _try_direct_passthrough(
    tool_rounds_used: int,
    round_tool_results: list[tuple[str, str]],
    aggregate_stats: StatsRecord | None,
    request_started_ns: int,
    *,
    allow_antigravity: bool = True,
    presenter: EnginePresenter | None = None,
) -> tuple[str, StatsRecord | None, bool] | None:
    """Вернуть и отрисовать прямой ответ инструментов на 1-м раунде, если не нужен LLM-синтез."""
    if not allow_antigravity and any(
        name == "ask_antigravity" for name, _ in round_tool_results
    ):
        return None
    if not (
        tool_rounds_used == 1
        and round_tool_results
        and all(name in DIRECT_PASSTHROUGH_TOOLS for name, _ in round_tool_results)
        and not any(
            name == "calculate_expression" and result.startswith(("Ошибка", "Инструмент "))
            for name, result in round_tool_results
        )
    ):
        return None

    active_presenter = presenter if presenter is not None else TerminalEnginePresenter()
    escalate_errors = [
        result
        for name, result in round_tool_results
        if name == "ask_antigravity" and result.startswith("ESCALATE_ERROR:")
    ]
    successful_results = [
        (name, result)
        for name, result in round_tool_results
        if not (name == "ask_antigravity" and result.startswith("ESCALATE_ERROR:"))
        and not result.startswith(("Ошибка", "Инструмент "))
    ]
    if escalate_errors:
        for err_msg in escalate_errors:
            active_presenter.notice(err_msg)
        if not successful_results:
            return "", finalize_stats(aggregate_stats, request_started_ns), False
        answer = "\n\n".join(result for _, result in successful_results)
        active_presenter.passthrough_reply(answer, label="Ответ ›")
        return answer, finalize_stats(aggregate_stats, request_started_ns), False

    answer = "\n\n".join(result for _, result in round_tool_results)
    label = (
        "Antigravity ›"
        if any(name == "ask_antigravity" for name, _ in round_tool_results)
        else "Ответ ›"
    )
    active_presenter.passthrough_reply(answer, label=label)
    return answer, finalize_stats(aggregate_stats, request_started_ns), False


def _latest_user_text(messages: Sequence[dict[str, Any]]) -> str:
    return next(
        (
            str(item.get("content") or "")
            for item in reversed(messages)
            if item.get("role") == "user"
        ),
        "",
    )


def _prepare_turn_state(
    model: str,
    messages: Sequence[ChatMessage],
    think_mode: bool | str,
    *,
    allow_antigravity: bool,
    presenter: EnginePresenter,
    request_started_ns: int,
) -> tuple[ShortcutReply | None, _TurnState | None]:
    raw_last_user_text = next(
        (item["content"] for item in reversed(messages) if item.get("role") == "user"),
        "",
    )
    initial_tools, tools_dropped = fit_tools_to_context(
        _available_tools_for_turn(allow_antigravity),
        _resolve_context_tokens(),
    )
    shortcut_reply, working_messages = _call_with_supported_kwargs(
        prepare_turn_or_shortcut,
        model,
        messages,
        raw_last_user_text,
        request_started_ns,
        tools_override=initial_tools,
    )
    if shortcut_reply is not None:
        presenter.shortcut_reply(
            shortcut_reply.answer, tool_label=shortcut_reply.tool_label
        )
        return shortcut_reply, None

    assert working_messages is not None
    state = _TurnState(
        model=model,
        messages=messages,
        think_mode=think_mode,
        allow_antigravity=allow_antigravity,
        request_started_ns=request_started_ns,
        raw_last_user_text=raw_last_user_text,
        last_user_text=raw_last_user_text,
        working_messages=working_messages,
        presenter=presenter,
    )
    if tools_dropped:
        state.emit_notice(
            "Контекст модели невелик — часть или все схемы инструментов отключены."
        )

    working_user_text = _latest_user_text(working_messages)
    if working_user_text and (
        TRUNCATION_MARKER in working_user_text
        or (len(working_user_text) < len(raw_last_user_text) and working_user_text.endswith("..."))
    ):
        state.emit_notice(
            "Сообщение превысило доступный бюджет контекста и было сокращено "
            "(начало и конец сохранены)."
        )
        state.last_user_text = working_user_text
    elif working_user_text and working_user_text != raw_last_user_text:
        state.last_user_text = working_user_text
    return None, state


def _prepare_step_context(
    state: _TurnState,
) -> tuple[int, list[Callable[..., Any]] | None]:
    step_num_ctx = _resolve_context_tokens()
    active_tools: list[Callable[..., Any]] | None = None
    if not (state.force_final_answer and not state.followup_tool_functions):
        candidate_active = (
            state.followup_tool_functions
            if state.force_final_answer
            else _available_tools_for_turn(state.allow_antigravity)
        )
        fitted_active, _ = fit_tools_to_context(candidate_active, step_num_ctx)
        active_tools = fitted_active or None

    state.working_messages, step_notices = _call_with_supported_kwargs(
        fit_messages_to_budget,
        state.working_messages,
        tools=active_tools,
        num_ctx=step_num_ctx,
    )
    for notice in step_notices:
        state.emit_notice(notice)
    if not state.tools_used:
        synced_user_text = _latest_user_text(state.working_messages)
        if synced_user_text:
            state.last_user_text = synced_user_text
    return step_num_ctx, active_tools


def _handle_retry_without_tools(state: _TurnState) -> None:
    state.emit_notice(
        "Модель или шаблон не поддержали вызов инструментов — повторяю ответ напрямую."
    )
    state.force_final_answer = True
    state.followup_tool_functions = None
    if not state.tools_used and _supports_kwarg(
        prepare_turn_or_shortcut, "include_tool_instructions"
    ):
        _, rebuilt = _call_with_supported_kwargs(
            prepare_turn_or_shortcut,
            state.model,
            state.messages,
            state.raw_last_user_text,
            state.request_started_ns,
            tools_override=[],
            include_tool_instructions=False,
        )
        if rebuilt is not None:
            state.working_messages = rebuilt
            state.last_user_text = state.raw_last_user_text


def _record_step_stats(
    state: _TurnState,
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


def _handle_stream_completion(
    state: _TurnState,
    step: _StreamResult,
) -> tuple[str, StatsRecord | None, bool] | None:
    if step.interrupted:
        return step.answer, finalize_stats(state.aggregate_stats, state.request_started_ns), True

    stream_has_done_attr = step.last_chunk is not None and hasattr(step.last_chunk, "done")
    stream_done = getattr(step.last_chunk, "done", None) if step.last_chunk is not None else None
    done_reason = (
        str(getattr(step.last_chunk, "done_reason", "") or "").lower()
        if step.last_chunk is not None
        else ""
    )
    if stream_has_done_attr and stream_done is not True:
        raise RuntimeError(
            "Поток ответа Ollama оборвался до завершения (отсутствует done=True)."
        )
    if done_reason != "length":
        return None

    if step.tool_calls:
        raise RuntimeError(
            "Генерация вызова инструмента была обрезана по лимиту длины (done_reason=length)."
        )
    state.emit_notice("Ответ модели обрезан по лимиту длины (MAX_RESPONSE_TOKENS).")
    trunc_suffix = "\n\n> ⚠️ Ответ модели обрезан по лимиту длины генерации."
    answer = step.answer
    if answer and not answer.endswith(trunc_suffix):
        answer += trunc_suffix
    if state.aggregate_stats is None:
        state.aggregate_stats = {"done_reason": "length", "truncated": True}
    else:
        state.aggregate_stats["done_reason"] = "length"
        state.aggregate_stats["truncated"] = True
    if step.thinking or answer:
        state.working_messages.append(
            {
                "role": "assistant",
                "thinking": step.thinking,
                "content": answer,
                "tool_calls": [],
            }
        )
    return answer, finalize_stats(state.aggregate_stats, state.request_started_ns), False


def _handle_text_outcome(
    state: _TurnState,
    step: _StreamResult,
) -> tuple[str, StatsRecord | None, bool] | None:
    is_weak = weak_tool_answer(step.answer)
    should_recover = state.tools_used and is_weak and not state.recovery_attempted
    should_escalate = (
        state.allow_antigravity
        and state.tools_used
        and is_weak
        and state.recovery_attempted
    )
    if step.thinking or step.answer or step.tool_calls:
        state.working_messages.append(
            {
                "role": "assistant",
                "thinking": step.thinking,
                "content": step.answer,
                "tool_calls": step.tool_calls,
            }
        )
    if should_escalate:
        return _escalate_weak_answer(
            state.last_user_text,
            step.answer,
            state.compact_tool_results,
            state.aggregate_stats,
            state.request_started_ns,
            allow_antigravity=state.allow_antigravity,
            presenter=state.presenter,
        )
    if should_recover:
        state.recovery_attempted = True
        state.force_final_answer = True
        state.followup_tool_functions = None
        recovery_prompt = (
            "Твой предыдущий ответ пустой или содержит отказ, хотя "
            "инструменты уже вернули полезные данные. Ответь по "
            "найденным данным прямо сейчас. Если информации точно "
            "нет, ответь одним словом: ESCALATE"
            if state.allow_antigravity
            else "Твой предыдущий ответ пустой или содержит отказ, хотя "
            "инструменты уже вернули полезные данные. Ответь по "
            "найденным данным прямо сейчас или честно укажи, каких "
            "данных не хватает."
        )
        state.working_messages.append({"role": "user", "content": recovery_prompt})
        return None

    answer = step.answer
    if not state.allow_antigravity and answer.strip().upper() == "ESCALATE":
        answer = "Не удалось получить достаточный ответ локально."
        state.presenter.notice(answer)
    return answer, finalize_stats(state.aggregate_stats, state.request_started_ns), False


def _run_tool_round(
    state: _TurnState,
    tool_calls: list[Any],
    active_tools: list[Callable[..., Any]] | None,
) -> tuple[str, StatsRecord | None, bool] | None:
    state.tool_rounds_used += 1
    try:
        round_tool_results = _execute_tool_batch(
            tool_calls,
            state.working_messages,
            state.compact_tool_results,
            allow_antigravity=state.allow_antigravity,
            allowed_tools=[] if active_tools is None else active_tools,
        )
    except KeyboardInterrupt:
        return (
            "Отменено пользователем.",
            finalize_stats(state.aggregate_stats, state.request_started_ns),
            True,
        )
    if round_tool_results:
        state.tools_used = True

    passthrough_result = _try_direct_passthrough(
        state.tool_rounds_used,
        round_tool_results,
        state.aggregate_stats,
        state.request_started_ns,
        allow_antigravity=state.allow_antigravity,
        presenter=state.presenter,
    )
    if passthrough_result is not None:
        return passthrough_result

    used_names = {name for name, _ in round_tool_results}
    state.force_final_answer, state.followup_tool_functions, next_instruction = (
        _build_round_instruction(state.tool_rounds_used, used_names)
    )
    question_summary, _ = truncate_text_to_token_budget(state.last_user_text, 120)
    state.working_messages.append(
        {
            "role": "user",
            "content": f"{next_instruction}\nИсходный вопрос: {question_summary}",
        }
    )
    return None


def _finalize_tool_limit_reached(
    state: _TurnState,
) -> tuple[str, StatsRecord | None, bool]:
    answer = "Остановился: модель превысила лимит последовательных вызовов инструментов."
    state.presenter.notice(answer)
    final_stats = finalize_stats(state.aggregate_stats, state.request_started_ns)
    if final_stats is None:
        final_stats = {"failed": True, "error_reason": "tool_limit"}
    else:
        final_stats["failed"] = True
        final_stats["error_reason"] = "tool_limit"
    return answer, final_stats, False


def generate_answer(
    model: str,
    messages: Sequence[ChatMessage],
    think_mode: bool | str,
    *,
    allow_antigravity: bool = False,
    presenter: EnginePresenter | None = None,
) -> tuple[str, StatsRecord | None, bool]:
    """Сгенерировать ответ модели, выполнив до MAX_TOOL_ROUNDS раундов инструментов."""
    request_started_ns = time.perf_counter_ns()
    active_presenter = presenter if presenter is not None else TerminalEnginePresenter()
    shortcut_reply, state = _prepare_turn_state(
        model,
        messages,
        think_mode,
        allow_antigravity=allow_antigravity,
        presenter=active_presenter,
        request_started_ns=request_started_ns,
    )
    if shortcut_reply is not None:
        return shortcut_reply.answer, shortcut_reply.stats, shortcut_reply.interrupted
    assert state is not None

    state.presenter.assistant_header()
    max_loop_attempts = MAX_TOOL_ROUNDS + 3
    agy_token = _ALLOW_ANTIGRAVITY_CTX.set(allow_antigravity)
    try:
        for _attempt in range(max_loop_attempts):
            step_num_ctx, active_tools = _prepare_step_context(state)
            step = _StreamResult(
                *_call_with_supported_kwargs(
                    _stream_model_turn,
                    model,
                    state.working_messages,
                    think_mode,
                    state.force_final_answer,
                    state.followup_tool_functions,
                    presenter=state.presenter,
                )
            )
            if step.retry_no_tools:
                _handle_retry_without_tools(state)
                continue

            _record_step_stats(state, step.last_chunk, active_tools, step_num_ctx)
            completion = _handle_stream_completion(state, step)
            if completion is not None:
                return completion

            if not step.tool_calls:
                outcome = _handle_text_outcome(state, step)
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
            round_outcome = _run_tool_round(state, step.tool_calls, active_tools)
            if round_outcome is not None:
                return round_outcome
    finally:
        _ALLOW_ANTIGRAVITY_CTX.reset(agy_token)

    return _finalize_tool_limit_reached(state)

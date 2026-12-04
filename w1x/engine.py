"""Движок генерации ответов модели, стриминг и оркестрация инструментов."""
import contextvars
import re
import time
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from typing import Any

from ollama import chat

from .config import (
    MAX_RESPONSE_TOKENS,
    MAX_TOOL_ROUNDS,
    get_context_tokens,
    get_keep_alive,
)
from .prompt_prep import (
    TRUNCATION_MARKER,
    fit_messages_to_budget,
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
from .tools.antigravity import ask_antigravity, cancel_active_agy
from .tools.datetime_tool import calculate_datetime
from .tools.math_tool import calculate_expression
from .tools.registry import (
    DIRECT_PASSTHROUGH_TOOLS,
    TOOL_FUNCTIONS,
    execute_tool_call,
)
from .types import ChatMessage, StatsRecord

_ALLOW_ANTIGRAVITY_CTX: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "w1x_allow_antigravity", default=True
)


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
    if not normalized or re.search(r"(?<![a-zа-яё_-])escalate(?![a-zа-яё_-])", normalized):
        return True
    return bool(
        re.search(
            r"^(?:(?:к\s+сожалению|извините)[,\s]+)?(?:я\s+)?"
            r"(?:не\s+могу|не\s+удалось|не\s+получилось|"
            r"не\s+нашел|не\s+наш[её]л|не\s+вижу|нет\s+информации)",
            normalized,
        )
        or re.search(
            r"(?:поиск|инструмент).*(?:не\s+дал|не\s+вернул|не\s+помог|ошибк)",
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
) -> tuple[str, str, list[Any], Any, bool, bool]:
    """Выполнить один потоковый запрос к Ollama и вернуть результат и флаг повтора без tools."""
    answer = ""
    thinking = ""
    tool_calls: list[Any] = []
    last_chunk = None
    interrupted = False
    stream = None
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
            "num_ctx": get_context_tokens(),
            "num_predict": MAX_RESPONSE_TOKENS,
        },
    }
    if not force_final_answer:
        chat_arguments["tools"] = _available_tools_for_turn(_ALLOW_ANTIGRAVITY_CTX.get())
    elif followup_tool_functions:
        chat_arguments["tools"] = followup_tool_functions

    stream_context = (
        nullcontext(on_chunk) if on_chunk is not None else live_response_stream()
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
        if chat_arguments.get("tools") and (
            "XML syntax error" in error_msg
            or "status code: -1" in error_msg
            or "does not support tools" in err_lower
            or "invalid tool" in err_lower
            or "tool_calls" in err_lower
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
) -> tuple[str, StatsRecord | None, bool]:
    """Передать вопрос в Antigravity после неудачной локальной попытки восстановления."""
    if not allow_antigravity:
        return answer, finalize_stats(aggregate_stats, request_started_ns), False
    render_message(
        "Две локальные попытки не дали нормального ответа — ESCALATE",
        role="notice",
    )
    try:
        escalated = run_with_spinner(
            "Antigravity думает...",
            lambda: ask_antigravity(
                last_user_text,
                "\n\n".join(compact_tool_results)[-1200:],
            ),
            on_interrupt=cancel_active_agy,
        )
    except KeyboardInterrupt:
        return answer, finalize_stats(aggregate_stats, request_started_ns), True

    if escalated.startswith("ESCALATE_ERROR:"):
        render_message(escalated, role="notice")
        return "", finalize_stats(aggregate_stats, request_started_ns), False

    render_message("Antigravity ›", role="assistant_label")
    render_message(escalated, role="assistant")
    if aggregate_stats is not None:
        aggregate_stats["tool_answers"] = aggregate_stats.get("tool_answers", 0) + 1
    return escalated, finalize_stats(aggregate_stats, request_started_ns), False


def _execute_tool_batch(
    tool_calls: list[Any],
    working_messages: list[dict[str, Any]],
    compact_tool_results: list[str],
    *,
    allow_antigravity: bool = True,
) -> list[tuple[str, str]]:
    """Выполнить пакет вызовов инструментов и зафиксировать результаты в истории."""
    round_tool_results: list[tuple[str, str]] = []
    for call in tool_calls:
        if not allow_antigravity and call.function.name == "ask_antigravity":
            result = (
                "Инструмент ask_antigravity отключён для этого запроса: "
                "пользователь отказался передавать задачу Antigravity. "
                "Ответь самостоятельно на основе доступных данных."
            )
        else:
            result = execute_tool_call(call)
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
        instruction = (
            "Теперь сформулируй итоговый, естественный и дружелюбный ответ для пользователя на основе полученных данных. "
            "Если использовалась память — ответь человеческим языком (например: 'Твоего хомяка зовут Ракета!'), без служебных маркеров. "
            "Если пользователь просил написать код — предоставь чистый код в блоке ```python ... ```. "
            "Не вызывай другие инструменты."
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
        "Начни с прямого вывода. Не вызывай другие инструменты.",
    )


def _try_direct_passthrough(
    tool_rounds_used: int,
    round_tool_results: list[tuple[str, str]],
    aggregate_stats: StatsRecord | None,
    request_started_ns: int,
    *,
    allow_antigravity: bool = True,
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
            name == "calculate_expression" and result.startswith("Ошибка")
            for name, result in round_tool_results
        )
    ):
        return None

    escalate_errors = [
        result
        for name, result in round_tool_results
        if name == "ask_antigravity" and result.startswith("ESCALATE_ERROR:")
    ]
    if escalate_errors:
        for err_msg in escalate_errors:
            render_message(err_msg, role="notice")
        return "", finalize_stats(aggregate_stats, request_started_ns), False

    answer = "\n\n".join(result for _, result in round_tool_results)
    label = (
        "Antigravity ›"
        if any(name == "ask_antigravity" for name, _ in round_tool_results)
        else "Ответ ›"
    )
    render_passthrough_reply(answer, label=label)
    if aggregate_stats is not None:
        aggregate_stats["tool_answers"] = (
            aggregate_stats.get("tool_answers", 0) + len(round_tool_results)
        )
    return answer, finalize_stats(aggregate_stats, request_started_ns), False


def generate_answer(
    model: str,
    messages: Sequence[ChatMessage],
    think_mode: bool | str,
    *,
    allow_antigravity: bool = True,
) -> tuple[str, StatsRecord | None, bool]:
    """Сгенерировать ответ модели, выполнив до MAX_TOOL_ROUNDS раундов инструментов."""
    request_started_ns = time.perf_counter_ns()
    last_user_text = next(
        (item["content"] for item in reversed(messages) if item.get("role") == "user"),
        "",
    )
    shortcut_reply, working_messages = prepare_turn_or_shortcut(
        model, messages, last_user_text, request_started_ns
    )
    if shortcut_reply is not None:
        render_shortcut_reply(
            shortcut_reply.answer, tool_label=shortcut_reply.tool_label
        )
        return shortcut_reply.answer, shortcut_reply.stats, shortcut_reply.interrupted
    assert working_messages is not None

    emitted_notices: set[str] = set()
    working_user_text = next(
        (
            str(item.get("content") or "")
            for item in reversed(working_messages)
            if item.get("role") == "user"
        ),
        "",
    )
    if working_user_text and (
        TRUNCATION_MARKER in working_user_text
        or (len(working_user_text) < len(last_user_text) and working_user_text.endswith("..."))
    ):
        notice_msg = (
            "Сообщение превысило доступный бюджет контекста и было сокращено "
            "(начало и конец сохранены)."
        )
        emitted_notices.add(notice_msg)
        render_message(notice_msg, role="notice")
        last_user_text = working_user_text
    elif working_user_text and working_user_text != last_user_text:
        last_user_text = working_user_text

    aggregate_stats: StatsRecord | None = None
    tools_used = False
    force_final_answer = False
    followup_tool_functions: list[Callable[..., Any]] | None = None
    recovery_attempted = False
    compact_tool_results: list[str] = []
    render_assistant_header()

    tool_rounds_used = 0
    max_loop_attempts = MAX_TOOL_ROUNDS + 3
    agy_token = _ALLOW_ANTIGRAVITY_CTX.set(allow_antigravity)
    try:
        for _attempt in range(max_loop_attempts):
            active_tools = (
                None
                if force_final_answer and not followup_tool_functions
                else (
                    followup_tool_functions
                    if force_final_answer
                    else _available_tools_for_turn(allow_antigravity)
                )
            )
            working_messages, step_notices = fit_messages_to_budget(
                working_messages,
                tools=active_tools,
            )
            for notice in step_notices:
                if notice not in emitted_notices:
                    emitted_notices.add(notice)
                    render_message(notice, role="notice")
            if not tools_used:
                synced_user_text = next(
                    (
                        str(item.get("content") or "")
                        for item in reversed(working_messages)
                        if item.get("role") == "user"
                    ),
                    "",
                )
                if synced_user_text:
                    last_user_text = synced_user_text

            answer, thinking, tool_calls, last_chunk, interrupted, retry_no_tools = (
                _stream_model_turn(
                    model,
                    working_messages,
                    think_mode,
                    force_final_answer,
                    followup_tool_functions,
                )
            )
            if retry_no_tools:
                force_final_answer = True
                followup_tool_functions = None
                continue

            should_recover = (
                tools_used
                and not tool_calls
                and weak_tool_answer(answer)
                and not recovery_attempted
            )
            should_escalate_after_recovery = (
                allow_antigravity
                and tools_used
                and not tool_calls
                and weak_tool_answer(answer)
                and recovery_attempted
            )

            aggregate_stats = merge_stats(aggregate_stats, collect_stats(last_chunk))
            if interrupted:
                return answer, finalize_stats(aggregate_stats, request_started_ns), True

            if thinking or answer or tool_calls:
                working_messages.append(
                    {
                        "role": "assistant",
                        "thinking": thinking,
                        "content": answer,
                        "tool_calls": tool_calls,
                    }
                )

            if not tool_calls:
                if should_escalate_after_recovery:
                    return _escalate_weak_answer(
                        last_user_text,
                        answer,
                        compact_tool_results,
                        aggregate_stats,
                        request_started_ns,
                        allow_antigravity=allow_antigravity,
                    )
                if should_recover:
                    recovery_attempted = True
                    force_final_answer = True
                    followup_tool_functions = None
                    recovery_prompt = (
                        "Твой предыдущий ответ пустой или содержит отказ, хотя "
                        "инструменты уже вернули полезные данные. Ответь по "
                        "найденным данным прямо сейчас. Если информации точно "
                        "нет, ответь одним словом: ESCALATE"
                        if allow_antigravity
                        else "Твой предыдущий ответ пустой или содержит отказ, хотя "
                        "инструменты уже вернули полезные данные. Ответь по "
                        "найденным данным прямо сейчас или честно укажи, каких "
                        "данных не хватает."
                    )
                    working_messages.append(
                        {
                            "role": "user",
                            "content": recovery_prompt,
                        }
                    )
                    continue
                if not allow_antigravity and answer.strip().upper() == "ESCALATE":
                    answer = "Не удалось получить достаточный ответ локально."
                    render_message(answer, role="notice")
                return answer, finalize_stats(aggregate_stats, request_started_ns), False

            if tool_rounds_used >= MAX_TOOL_ROUNDS:
                break
            tool_rounds_used += 1

            try:
                round_tool_results = _execute_tool_batch(
                    tool_calls,
                    working_messages,
                    compact_tool_results,
                    allow_antigravity=allow_antigravity,
                )
            except KeyboardInterrupt:
                return (
                    "Отменено пользователем.",
                    finalize_stats(aggregate_stats, request_started_ns),
                    True,
                )
            if round_tool_results:
                tools_used = True
            passthrough_result = _try_direct_passthrough(
                tool_rounds_used,
                round_tool_results,
                aggregate_stats,
                request_started_ns,
                allow_antigravity=allow_antigravity,
            )
            if passthrough_result is not None:
                return passthrough_result

            used_names = {name for name, _ in round_tool_results}
            force_final_answer, followup_tool_functions, next_instruction = (
                _build_round_instruction(tool_rounds_used, used_names)
            )
            question_summary, _ = truncate_text_to_token_budget(last_user_text, 120)
            working_messages.append(
                {
                    "role": "user",
                    "content": f"{next_instruction}\nИсходный вопрос: {question_summary}",
                }
            )
    finally:
        _ALLOW_ANTIGRAVITY_CTX.reset(agy_token)

    answer = "Остановился: модель превысила лимит последовательных вызовов инструментов."
    render_message(answer, role="notice")
    return answer, finalize_stats(aggregate_stats, request_started_ns), False

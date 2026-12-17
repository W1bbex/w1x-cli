"""Движок генерации ответов модели, стриминг и оркестрация инструментов."""
import contextvars
import re
import time
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from typing import Any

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

_DEFAULT_EXECUTE_TOOL_CALL = execute_tool_call
_DEFAULT_GET_CONTEXT_TOKENS = get_context_tokens


def _resolve_context_tokens() -> int:
    if get_context_tokens is not _DEFAULT_GET_CONTEXT_TOKENS:
        return get_context_tokens()
    return config_mod.get_context_tokens()

_ALLOW_ANTIGRAVITY_CTX: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "w1x_allow_antigravity", default=False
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
) -> tuple[str, str, list[Any], Any, bool, bool]:
    """Выполнить один потоковый запрос к Ollama и вернуть результат и флаг повтора без tools."""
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
) -> tuple[str, StatsRecord | None, bool]:
    """Передать вопрос в Antigravity после неудачной локальной попытки восстановления."""
    if not allow_antigravity:
        return answer, finalize_stats(aggregate_stats, request_started_ns), False
    render_message(
        "Две локальные попытки не дали нормального ответа — ESCALATE",
        role="notice",
    )
    try:
        with agy_cancellation_scope() as (cancel_event, cancel_agy):
            escalated = run_with_spinner(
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
        render_message(escalated, role="notice")
        return "", finalize_stats(aggregate_stats, request_started_ns), False

    render_message("Antigravity ›", role="assistant_label")
    render_message(escalated, role="assistant")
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
        elif execute_tool_call is _DEFAULT_EXECUTE_TOOL_CALL:
            result = execute_tool_call(
                call,
                allow_antigravity=allow_antigravity,
                allowed_tools=allowed_tools,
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
            render_message(err_msg, role="notice")
        if not successful_results:
            return "", finalize_stats(aggregate_stats, request_started_ns), False
        answer = "\n\n".join(result for _, result in successful_results)
        render_passthrough_reply(answer, label="Ответ ›")
        return answer, finalize_stats(aggregate_stats, request_started_ns), False

    answer = "\n\n".join(result for _, result in round_tool_results)
    label = (
        "Antigravity ›"
        if any(name == "ask_antigravity" for name, _ in round_tool_results)
        else "Ответ ›"
    )
    render_passthrough_reply(answer, label=label)
    return answer, finalize_stats(aggregate_stats, request_started_ns), False


def generate_answer(
    model: str,
    messages: Sequence[ChatMessage],
    think_mode: bool | str,
    *,
    allow_antigravity: bool = False,
) -> tuple[str, StatsRecord | None, bool]:
    """Сгенерировать ответ модели, выполнив до MAX_TOOL_ROUNDS раундов инструментов."""
    request_started_ns = time.perf_counter_ns()
    raw_last_user_text = next(
        (item["content"] for item in reversed(messages) if item.get("role") == "user"),
        "",
    )
    last_user_text = raw_last_user_text
    initial_tools, tools_dropped = fit_tools_to_context(
        _available_tools_for_turn(allow_antigravity),
        _resolve_context_tokens(),
    )
    try:
        shortcut_reply, working_messages = prepare_turn_or_shortcut(
            model,
            messages,
            last_user_text,
            request_started_ns,
            tools_override=initial_tools,
        )
    except TypeError:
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
    if tools_dropped:
        tools_notice = (
            "Контекст модели невелик — часть или все схемы инструментов отключены."
        )
        emitted_notices.add(tools_notice)
        render_message(tools_notice, role="notice")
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
            step_num_ctx = _resolve_context_tokens()
            active_tools: list[Callable[..., Any]] | None = None
            if not (force_final_answer and not followup_tool_functions):
                candidate_active = (
                    followup_tool_functions
                    if force_final_answer
                    else _available_tools_for_turn(allow_antigravity)
                )
                fitted_active, _ = fit_tools_to_context(
                    candidate_active, step_num_ctx
                )
                active_tools = fitted_active or None
            try:
                working_messages, step_notices = fit_messages_to_budget(
                    working_messages,
                    tools=active_tools,
                    num_ctx=step_num_ctx,
                )
            except TypeError:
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
                no_tools_notice = (
                    "Модель или шаблон не поддержали вызов инструментов — повторяю ответ напрямую."
                )
                if no_tools_notice not in emitted_notices:
                    emitted_notices.add(no_tools_notice)
                    render_message(no_tools_notice, role="notice")
                force_final_answer = True
                followup_tool_functions = None
                if not tools_used:
                    try:
                        _, rebuilt = prepare_turn_or_shortcut(
                            model,
                            messages,
                            raw_last_user_text,
                            request_started_ns,
                            tools_override=[],
                            include_tool_instructions=False,
                        )
                        if rebuilt is not None:
                            working_messages = rebuilt
                            last_user_text = raw_last_user_text
                    except TypeError:
                        pass
                continue

            step_stats = collect_stats(last_chunk)
            if step_stats and step_stats.get("prompt_tokens", 0) > 0:
                step_budget = ContextBudget.for_context(active_tools, num_ctx=step_num_ctx)
                est_prompt = step_budget.messages_tokens(working_messages) + step_budget.tools_tokens
                actual_prompt = int(step_stats["prompt_tokens"])
                config_mod.logger.debug(
                    "Token estimate calibration: est=%d actual=%d ratio=%.2f ctx=%d",
                    est_prompt,
                    actual_prompt,
                    est_prompt / actual_prompt,
                    step_num_ctx,
                )
            aggregate_stats = merge_stats(aggregate_stats, step_stats)
            if interrupted:
                return answer, finalize_stats(aggregate_stats, request_started_ns), True

            stream_has_done_attr = last_chunk is not None and hasattr(last_chunk, "done")
            stream_done = getattr(last_chunk, "done", None) if last_chunk is not None else None
            done_reason = (
                str(getattr(last_chunk, "done_reason", "") or "").lower()
                if last_chunk is not None
                else ""
            )
            if stream_has_done_attr and stream_done is not True:
                raise RuntimeError(
                    "Поток ответа Ollama оборвался до завершения (отсутствует done=True)."
                )
            if done_reason == "length":
                if tool_calls:
                    raise RuntimeError(
                        "Генерация вызова инструмента была обрезана по лимиту длины (done_reason=length)."
                    )
                trunc_notice = "Ответ модели обрезан по лимиту длины (MAX_RESPONSE_TOKENS)."
                if trunc_notice not in emitted_notices:
                    emitted_notices.add(trunc_notice)
                    render_message(trunc_notice, role="notice")
                trunc_suffix = "\n\n> ⚠️ Ответ модели обрезан по лимиту длины генерации."
                if answer and not answer.endswith(trunc_suffix):
                    answer += trunc_suffix
                if aggregate_stats is None:
                    aggregate_stats = {"done_reason": "length", "truncated": True}
                else:
                    aggregate_stats["done_reason"] = "length"
                    aggregate_stats["truncated"] = True
                if thinking or answer:
                    working_messages.append(
                        {
                            "role": "assistant",
                            "thinking": thinking,
                            "content": answer,
                            "tool_calls": [],
                        }
                    )
                return answer, finalize_stats(aggregate_stats, request_started_ns), False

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
                    allowed_tools=[] if active_tools is None else active_tools,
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
    final_stats = finalize_stats(aggregate_stats, request_started_ns)
    if final_stats is None:
        final_stats = {"failed": True, "error_reason": "tool_limit"}
    else:
        final_stats["failed"] = True
        final_stats["error_reason"] = "tool_limit"
    return answer, final_stats, False

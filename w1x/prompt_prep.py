"""Координатор подготовки контекста, системного промпта и shortcut-ответов."""
import inspect
from collections.abc import Sequence
from datetime import datetime
from typing import Any

from .config import FORMAT_INSTRUCTIONS, TOOL_INSTRUCTIONS, get_max_history_chars
from .context_budget import (
    MEMORY_TRUNCATION_MARKER,
    TOOL_TRUNCATION_MARKER,
    TRUNCATION_MARKER,
    ContextBudget,
    clear_tool_schema_cache,
    compute_context_budget,
    estimate_message_tokens,
    estimate_tokens,
    estimate_tools_tokens,
    fit_messages_to_budget,
    fit_tools_to_context,
    trim_memory_block,
    truncate_text_to_token_budget,
)
from .context_budget import (
    trim_messages_for_model as _trim_messages_for_model,
)
from .memory import relevant_memory_block
from .shortcuts import (
    ShortcutReply,
    precompute_math_block,
    resolve_turn_shortcut,
)
from .tools.datetime_tool import datetime_answer, split_datetime_request
from .tools.math_tool import (
    calculate_expression,
    needs_clarification,
    parse_math_request,
    previous_math_expression,
)
from .tools.registry import TOOL_FUNCTIONS
from .types import ChatMessage

__all__ = [
    "ContextBudget",
    "MEMORY_TRUNCATION_MARKER",
    "ShortcutReply",
    "TOOL_TRUNCATION_MARKER",
    "TRUNCATION_MARKER",
    "_build_runtime_system_prompt",
    "_precompute_math_block",
    "clear_tool_schema_cache",
    "compute_context_budget",
    "estimate_message_tokens",
    "estimate_tokens",
    "estimate_tools_tokens",
    "fit_messages_to_budget",
    "fit_tools_to_context",
    "prepare_turn_or_shortcut",
    "trim_memory_block",
    "trim_messages_for_model",
    "truncate_text_to_token_budget",
]


def trim_messages_for_model(
    messages: Sequence[ChatMessage],
    *,
    system_prompt: str | None = None,
    tools: Sequence[Any] | None = None,
) -> list[dict[str, Any]]:
    """Собрать историю для контекста модели с учётом бюджета токенов и лимита истории."""
    return _trim_messages_for_model(
        messages,
        system_prompt=system_prompt,
        tools=TOOL_FUNCTIONS if tools is None else tools,
        max_history_chars=get_max_history_chars(),
    )


def _precompute_math_block(last_user_text: str) -> str:
    """Извлечь и заранее вычислить точные математические подвыражения из вопроса."""
    return precompute_math_block(last_user_text, calculate_fn=calculate_expression)


def _invoke_relevant_memory_block(query: str, max_tokens: int) -> str:
    try:
        sig = inspect.signature(relevant_memory_block)
        params = sig.parameters.values()
        accepts_max_tokens = "max_tokens" in sig.parameters or any(
            param.kind == inspect.Parameter.VAR_KEYWORD for param in params
        )
    except (TypeError, ValueError):
        accepts_max_tokens = False
    if accepts_max_tokens:
        return relevant_memory_block(query, max_tokens=max_tokens)
    return relevant_memory_block(query)


def _build_runtime_system_prompt(
    model: str,
    base_prompt: str,
    last_user_text: str,
    precomputed_datetime: str | None = None,
    *,
    tools: Sequence[Any] | None = None,
    include_tool_instructions: bool = True,
) -> str:
    """Собрать системный промпт с текущей датой, правилами и памятью в рамках бюджета."""
    now_dt = datetime.now()
    date_info_block = (
        f"Текущая реальная дата и время: {now_dt.strftime('%d.%m.%Y (%A)')}, текущий {now_dt.year} год. "
        "Для актуальных вопросов (события, игры, патчи, новости 'сейчас/сегодня') всегда учитывай "
        f"{now_dt.year} год и составляй поисковые запросы с {now_dt.year} годом."
    )
    math_pre_block = _precompute_math_block(last_user_text)
    datetime_pre_block = (
        f"Точный результат вычисления даты/времени для запроса пользователя:\n"
        f"- {precomputed_datetime}\n"
        f"Обязательно включи этот точный факт в свой ответ."
        if precomputed_datetime
        else ""
    )

    effective_tool_instructions = TOOL_INSTRUCTIONS if include_tool_instructions else ""

    def _assemble(
        sys_base: str,
        mem_text: str,
        tool_inst: str = effective_tool_instructions,
        fmt_inst: str = FORMAT_INSTRUCTIONS,
    ) -> str:
        parts = [p for p in (
            sys_base,
            f"Сейчас внутри W1x работает базовая модель Ollama: {model}. Это не меняет твою личность W1x.",
            date_info_block,
            tool_inst,
            fmt_inst,
            mem_text,
            math_pre_block,
            datetime_pre_block,
        ) if p]
        return "\n\n".join(parts)

    active_tools = TOOL_FUNCTIONS if tools is None else tools
    budget = ContextBudget.for_context(active_tools)
    max_system_tokens = budget.max_system_tokens(min_conv_floor=128, min_sys_floor=64)

    cur_tool_inst = effective_tool_instructions
    cur_fmt_inst = FORMAT_INSTRUCTIONS
    base_only = _assemble(base_prompt, "", cur_tool_inst, cur_fmt_inst)
    base_only_tokens = estimate_tokens(base_only) + 4
    if base_only_tokens > max_system_tokens:
        cur_fmt_inst = ""
        base_only = _assemble(base_prompt, "", cur_tool_inst, cur_fmt_inst)
        base_only_tokens = estimate_tokens(base_only) + 4

    if base_only_tokens > max_system_tokens:
        core_overhead = estimate_tokens(_assemble("", "", "", "")) + 4
        rem_budget = max(32, max_system_tokens - core_overhead)
        if base_prompt:
            target_base = min(estimate_tokens(base_prompt), max(48, rem_budget // 2))
            base_prompt, _ = truncate_text_to_token_budget(base_prompt, target_base)
        without_tools_tokens = estimate_tokens(_assemble(base_prompt, "", "", "")) + 4
        rem_tools = max(0, max_system_tokens - without_tools_tokens)
        if rem_tools >= 48 and cur_tool_inst:
            cur_tool_inst, _ = truncate_text_to_token_budget(cur_tool_inst, rem_tools)
        else:
            cur_tool_inst = ""
        base_only = _assemble(base_prompt, "", cur_tool_inst, cur_fmt_inst)
        base_only_tokens = estimate_tokens(base_only) + 4

    memory_budget = max(0, max_system_tokens - base_only_tokens)
    memory_block = _invoke_relevant_memory_block(last_user_text, memory_budget)
    trimmed_memory = trim_memory_block(memory_block, memory_budget) if memory_block else ""
    return _assemble(base_prompt, trimmed_memory, cur_tool_inst, cur_fmt_inst)


def prepare_turn_or_shortcut(
    model: str,
    messages: Sequence[ChatMessage],
    last_user_text: str,
    request_started_ns: int,
    *,
    tools_override: Sequence[Any] | None = None,
    include_tool_instructions: bool = True,
) -> tuple[ShortcutReply | None, list[dict[str, Any]] | None]:
    """Проверить мгновенные shortcut-ответы (уточнение, калькулятор, время) или подготовить историю."""
    outcome = resolve_turn_shortcut(
        messages,
        last_user_text,
        request_started_ns,
        needs_clarification_fn=needs_clarification,
        parse_math_fn=parse_math_request,
        previous_math_fn=previous_math_expression,
        calculate_fn=calculate_expression,
        split_datetime_fn=split_datetime_request,
        datetime_answer_fn=datetime_answer,
    )
    if outcome.reply is not None:
        return outcome.reply, None

    system_messages = [item for item in messages if item.get("role") == "system"]
    base_system_prompt = (
        system_messages[0]["content"] if system_messages else "Отвечай по-русски."
    )
    effective_messages: list[ChatMessage] = [dict(item) for item in messages]  # type: ignore[misc]
    effective_user_text = last_user_text
    if outcome.remaining_request:
        effective_user_text = outcome.remaining_request
        for message in reversed(effective_messages):
            if message.get("role") == "user":
                message["content"] = outcome.remaining_request
                break

    budget_tools = TOOL_FUNCTIONS if tools_override is None else tools_override
    runtime_system_prompt = _build_runtime_system_prompt(
        model,
        base_system_prompt,
        effective_user_text,
        precomputed_datetime=outcome.precomputed_datetime,
        tools=budget_tools,
        include_tool_instructions=include_tool_instructions,
    )
    working_messages = trim_messages_for_model(
        effective_messages,
        system_prompt=runtime_system_prompt,
        tools=budget_tools,
    )
    return None, working_messages

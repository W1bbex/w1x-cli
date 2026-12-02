"""Подготовка контекста диалога, системного промпта и прямых shortcut-ответов."""
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from .config import FORMAT_INSTRUCTIONS, TOOL_INSTRUCTIONS, get_max_history_chars
from .memory import relevant_memory_block
from .stats import direct_tool_stats
from .tools.datetime_tool import datetime_answer, split_datetime_request
from .tools.math_tool import (
    _is_non_math_literal,
    calculate_expression,
    needs_clarification,
    parse_math_request,
    previous_math_expression,
)
from .types import ChatMessage, StatsRecord


@dataclass(frozen=True)
class ShortcutReply:
    """Готовый ответ без обращения к модели и опциональная подпись инструмента."""

    answer: str
    stats: StatsRecord | None
    interrupted: bool = False
    tool_label: str | None = None


def trim_messages_for_model(
    messages: Sequence[ChatMessage],
) -> list[dict[str, Any]]:
    """Собрать историю для контекста модели с сохранением последних сообщений."""
    system_messages = [item for item in messages if item.get("role") == "system"]
    conversation = [
        item
        for item in messages
        if item.get("role") in {"user", "assistant"}
        and isinstance(item.get("content"), str)
        and item["content"].strip()
    ]

    total_chars = 0
    selected: list[dict[str, Any]] = []
    max_history = get_max_history_chars()
    # Всегда гарантированно сохраняем последний запрос (idx == 0), а предыдущие реплики
    # и прошлый ответ ограничиваем общим бюджетом max_history.
    for idx, item in enumerate(reversed(conversation)):
        content = item["content"]
        content_len = len(content)
        if idx >= 2 and (total_chars + content_len > max_history):
            break
        if idx == 0 and max_history > 0 and content_len > max_history:
            content = content[-max_history:]
            content_len = len(content)
        elif idx == 1 and max_history > 0 and total_chars + content_len > max_history:
            remaining_budget = max(0, max_history - total_chars)
            if remaining_budget == 0:
                continue
            content = content[-remaining_budget:]
            content_len = len(content)
        selected.append({"role": item["role"], "content": content})
        total_chars += content_len

    selected.reverse()
    system_payload = (
        system_messages[0]["content"] if system_messages else "Отвечай по-русски."
    )
    return [{"role": "system", "content": system_payload}, *selected]


def _precompute_math_block(last_user_text: str) -> str:
    """Извлечь и заранее вычислить точные математические подвыражения из вопроса."""
    precomputed_math: list[str] = []
    has_explicit_math_intent = bool(
        re.search(
            r"(?:\b(?:посчитай|вычисли|сколько\s+будет|чему\s+равно|результат)\b|=)",
            last_user_text,
            re.IGNORECASE,
        )
    )
    normalized_text = last_user_text.replace("×", "*").replace("÷", "/")
    math_candidates = re.findall(
        r"(?<![a-zA-Z0-9_])[\d\s().,+\-*/%]{3,}(?![a-zA-Z0-9_])",
        normalized_text,
    )
    for cand in math_candidates:
        cand_clean = cand.strip(" ,.")
        if not has_explicit_math_intent and re.fullmatch(r"\d{1,3}/\d{1,3}", cand_clean):
            continue
        if _is_non_math_literal(cand_clean):
            continue
        only_hyphen_range = (
            "-" in cand_clean
            and not re.search(r"[+*/%]", cand_clean)
            and " - " not in cand_clean
        )
        if only_hyphen_range and not has_explicit_math_intent:
            continue
        normalized_expr = cand_clean.replace(",", ".")
        if (
            re.search(r"[+\-*/%]", normalized_expr)
            and re.search(r"\d", normalized_expr)
            and len(normalized_expr) >= 3
        ):
            val = calculate_expression(normalized_expr)
            if not val.startswith("Ошибка"):
                precomputed_math.append(f"{normalized_expr} = {val}")

    if not precomputed_math:
        return ""
    return (
        "Точные математические вычисления системы:\n"
        + "\n".join(f"- {item}" for item in precomputed_math)
        + "\nИспользуй эти точные результаты в ответе без повторного вызова калькулятора."
    )


def _build_runtime_system_prompt(
    model: str,
    base_prompt: str,
    last_user_text: str,
    precomputed_datetime: str | None = None,
) -> str:
    """Собрать системный промпт с текущей датой, правилами и памятью."""
    now_dt = datetime.now()
    date_info_block = (
        f"Текущая реальная дата и время: {now_dt.strftime('%d.%m.%Y (%A)')}, текущий {now_dt.year} год. "
        "Для актуальных вопросов (события, игры, патчи, новости 'сейчас/сегодня') всегда учитывай "
        f"{now_dt.year} год и составляй поисковые запросы с {now_dt.year} годом."
    )
    memory_block = relevant_memory_block(last_user_text)
    math_pre_block = _precompute_math_block(last_user_text)
    datetime_pre_block = (
        f"Точный результат вычисления даты/времени для запроса пользователя:\n"
        f"- {precomputed_datetime}\n"
        f"Обязательно включи этот точный факт в свой ответ."
        if precomputed_datetime
        else ""
    )
    return (
        f"{base_prompt}\n\n"
        f"Сейчас внутри W1x работает базовая модель Ollama: {model}. "
        "Это не меняет твою личность W1x.\n\n"
        f"{date_info_block}\n\n"
        f"{TOOL_INSTRUCTIONS}\n\n{FORMAT_INSTRUCTIONS}"
        + (f"\n\n{memory_block}" if memory_block else "")
        + (f"\n\n{math_pre_block}" if math_pre_block else "")
        + (f"\n\n{datetime_pre_block}" if datetime_pre_block else "")
    )


def prepare_turn_or_shortcut(
    model: str,
    messages: Sequence[ChatMessage],
    last_user_text: str,
    request_started_ns: int,
) -> tuple[ShortcutReply | None, list[dict[str, Any]] | None]:
    """Проверить мгновенные shortcut-ответы (уточнение, калькулятор, время) или подготовить историю."""
    if needs_clarification(last_user_text):
        answer = (
            "Уточни, пожалуйста, что именно нужно сделать: "
            "повторить прошлый ответ, изменить его или решить новую задачу?"
        )
        return (
            ShortcutReply(
                answer=answer,
                stats=direct_tool_stats("clarification", request_started_ns),
            ),
            None,
        )

    math_expression = parse_math_request(last_user_text)
    if math_expression is None and re.search(
        r"\bпроверь\w*\s+(?:это\s+)?калькулятор", last_user_text.casefold()
    ):
        math_expression = previous_math_expression(messages[:-1])
    if math_expression is not None:
        answer = calculate_expression(math_expression)
        return (
            ShortcutReply(
                answer=answer,
                stats=direct_tool_stats("calculate_expression", request_started_ns),
                tool_label=f"Считаю: {math_expression}",
            ),
            None,
        )

    datetime_arguments, remaining_request = split_datetime_request(last_user_text)
    if datetime_arguments is not None and not remaining_request:
        answer = datetime_answer(datetime_arguments)
        return (
            ShortcutReply(
                answer=answer,
                stats=direct_tool_stats("calculate_datetime", request_started_ns),
                tool_label="Вычисляю точные дату и время",
            ),
            None,
        )

    working_messages = trim_messages_for_model(messages)
    precomputed_datetime: str | None = None
    if datetime_arguments is not None and remaining_request:
        precomputed_datetime = datetime_answer(datetime_arguments)
        for message in reversed(working_messages):
            if message.get("role") == "user":
                message["content"] = remaining_request
                break
    working_messages[0]["content"] = _build_runtime_system_prompt(
        model,
        working_messages[0]["content"],
        last_user_text,
        precomputed_datetime=precomputed_datetime,
    )
    return None, working_messages

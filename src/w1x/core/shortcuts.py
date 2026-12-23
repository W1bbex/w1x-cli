"""Instant shortcut reply strategies and exact math precomputation."""
from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from ..tools.datetime_tool import datetime_answer, split_datetime_request
from ..tools.math_tool import (
    calculate_expression,
    is_non_math_literal,
    needs_clarification,
    parse_math_request,
    previous_math_expression,
)
from ..types import ChatMessage, StatsRecord
from .stats import direct_tool_stats


@dataclass(frozen=True, slots=True)
class ShortcutReply:
    """Ready reply without calling the LLM, with optional tool label."""

    answer: str
    stats: StatsRecord | None
    interrupted: bool = False
    tool_label: str | None = None


@dataclass(frozen=True, slots=True)
class ShortcutOutcome:
    """Outcome of checking direct shortcuts or precomputing datetime context."""

    reply: ShortcutReply | None = None
    precomputed_datetime: str | None = None
    remaining_request: str | None = None


def precompute_math_block(
    last_user_text: str,
    *,
    calculate_fn: Callable[[str], str] = calculate_expression,
) -> str:
    """Extract and precompute exact arithmetic subexpressions from the prompt."""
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
        r"(?<![a-zA-Z0-9_.])[\d\s().,+\-*/%]{3,}(?![a-zA-Z0-9_])",
        normalized_text,
    )
    for cand in math_candidates:
        cand_clean = cand.rstrip(" ,.").lstrip(" ,")
        if cand_clean.startswith(".") and not re.match(r"^\.\d", cand_clean):
            cand_clean = cand_clean.lstrip(".")
        if not has_explicit_math_intent and re.fullmatch(r"\d{1,3}/\d{1,3}", cand_clean):
            continue
        if is_non_math_literal(cand_clean):
            continue
        only_hyphen_range = (
            "-" in cand_clean
            and not re.search(r"[+*/%]", cand_clean)
            and " - " not in cand_clean
        )
        if only_hyphen_range and not has_explicit_math_intent:
            continue
        normalized_expr = (
            cand_clean
            if re.search(r"\b\d{1,3}(?:,\d{3})+\b", cand_clean)
            else cand_clean.replace(",", ".")
        )
        if (
            re.search(r"[+\-*/%]", normalized_expr)
            and re.search(r"\d", normalized_expr)
            and len(normalized_expr) >= 3
        ):
            val = calculate_fn(normalized_expr)
            if not val.startswith("Ошибка"):
                precomputed_math.append(f"{normalized_expr} = {val}")

    if not precomputed_math:
        return ""
    return (
        "Точные математические вычисления системы:\n"
        + "\n".join(f"- {item}" for item in precomputed_math)
        + "\nИспользуй эти точные результаты в ответе без повторного вызова калькулятора."
    )


def resolve_turn_shortcut(
    messages: Sequence[ChatMessage],
    last_user_text: str,
    request_started_ns: int,
    *,
    needs_clarification_fn: Callable[[str], bool] = needs_clarification,
    parse_math_fn: Callable[[str], str | None] = parse_math_request,
    previous_math_fn: Callable[[Sequence[ChatMessage]], str | None] = previous_math_expression,
    calculate_fn: Callable[[str], str] = calculate_expression,
    split_datetime_fn: Callable[[str], tuple[dict[str, Any] | None, str]] = split_datetime_request,
    datetime_answer_fn: Callable[[dict[str, Any]], str] = datetime_answer,
) -> ShortcutOutcome:
    """Resolve a direct shortcut reply or partial datetime context."""
    if needs_clarification_fn(last_user_text):
        answer = (
            "Уточни, пожалуйста, что именно нужно сделать: "
            "повторить прошлый ответ, изменить его или решить новую задачу?"
        )
        return ShortcutOutcome(
            reply=ShortcutReply(
                answer=answer,
                stats=direct_tool_stats("clarification", request_started_ns),
            )
        )

    math_expression = parse_math_fn(last_user_text)
    if math_expression is None and re.search(
        r"\bпроверь\w*\s+(?:это\s+)?калькулятор", last_user_text.casefold()
    ):
        math_expression = previous_math_fn(messages[:-1])
    if math_expression is not None:
        answer = calculate_fn(math_expression)
        return ShortcutOutcome(
            reply=ShortcutReply(
                answer=answer,
                stats=direct_tool_stats("calculate_expression", request_started_ns),
                tool_label=f"Считаю: {math_expression}",
            )
        )

    datetime_arguments, remaining_request = split_datetime_fn(last_user_text)
    if datetime_arguments is not None and not remaining_request:
        answer = datetime_answer_fn(datetime_arguments)
        return ShortcutOutcome(
            reply=ShortcutReply(
                answer=answer,
                stats=direct_tool_stats("calculate_datetime", request_started_ns),
                tool_label="Вычисляю точные дату и время",
            )
        )
    if datetime_arguments is not None and remaining_request:
        return ShortcutOutcome(
            precomputed_datetime=datetime_answer_fn(datetime_arguments),
            remaining_request=remaining_request,
        )
    return ShortcutOutcome()

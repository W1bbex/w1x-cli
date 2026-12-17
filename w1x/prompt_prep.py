"""Подготовка контекста диалога, системного промпта и прямых shortcut-ответов."""
import inspect
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from . import config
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
from .tools.registry import TOOL_FUNCTIONS
from .types import ChatMessage, StatsRecord

TRUNCATION_MARKER = "\n... [сокращено из-за лимита контекста] ...\n"
TOOL_TRUNCATION_MARKER = "\n... [вывод инструмента сокращён из-за лимита контекста] ...\n"
MEMORY_TRUNCATION_MARKER = "... (часть фактов памяти опущена из-за лимита контекста)"

_TOOL_SCHEMA_CACHE_MAX = 128
_TOOL_SCHEMA_TOKENS_CACHE: dict[tuple[str, str | None], int] = {}


@dataclass(frozen=True)
class ShortcutReply:
    """Готовый ответ без обращения к модели и опциональная подпись инструмента."""

    answer: str
    stats: StatsRecord | None
    interrupted: bool = False
    tool_label: str | None = None


@dataclass(frozen=True)
class ContextBudget:
    """Единый измеритель бюджета токенов ввода, схем инструментов и ответа."""

    num_ctx: int
    tools_tokens: int
    input_budget: int
    response_reserve: int

    @classmethod
    def for_context(
        cls,
        tools: Sequence[Any] | None = None,
        *,
        num_ctx: int | None = None,
    ) -> "ContextBudget":
        resolved_ctx = config.get_context_tokens() if num_ctx is None else num_ctx
        tools_tokens = estimate_tools_tokens(tools)
        input_budget, response_reserve = compute_context_budget(resolved_ctx, tools)
        return cls(
            num_ctx=resolved_ctx,
            tools_tokens=tools_tokens,
            input_budget=input_budget,
            response_reserve=response_reserve,
        )

    def messages_tokens(self, messages: Sequence[Mapping[str, Any]]) -> int:
        return sum(estimate_message_tokens(m) for m in messages)

    def fits(self, messages: Sequence[Mapping[str, Any]]) -> bool:
        return self.messages_tokens(messages) <= self.input_budget

    def excess(self, messages: Sequence[Mapping[str, Any]]) -> int:
        return max(0, self.messages_tokens(messages) - self.input_budget)

    def max_system_tokens(
        self,
        *,
        min_conv_floor: int = 64,
        min_sys_floor: int = 32,
    ) -> int:
        min_conv_reserve = max(min_conv_floor, self.input_budget // 3)
        return max(min_sys_floor, self.input_budget - min_conv_reserve)


def estimate_tokens(text: str) -> int:
    """Оценить число токенов с учётом повышенной плотности кириллицы и символов."""
    if not text:
        return 0
    units = 0.0
    for ch in text:
        if ord(ch) > 127:
            units += 0.65
        elif ch.isalpha() or ch.isspace():
            units += 0.28
        else:
            units += 0.45
    return max(1, math.ceil(units))


def estimate_message_tokens(message: Mapping[str, Any]) -> int:
    """Оценить число токенов одного сообщения (роль, текст, thinking, tool_calls)."""
    tokens = 4
    content = message.get("content")
    if isinstance(content, str) and content:
        tokens += estimate_tokens(content)
    thinking = message.get("thinking")
    if isinstance(thinking, str) and thinking:
        tokens += estimate_tokens(thinking)
    tool_calls = message.get("tool_calls")
    if tool_calls:
        tokens += estimate_tokens(
            json.dumps(tool_calls, ensure_ascii=False, default=str)
        )
    tool_name = message.get("tool_name")
    if isinstance(tool_name, str) and tool_name:
        tokens += estimate_tokens(tool_name)
    return tokens


def _build_tool_schema_for_estimate(tool_fn: Any) -> dict[str, Any]:
    """Собрать JSON-схему инструмента стандартной библиотекой для оценки бюджета."""
    doc = inspect.getdoc(tool_fn) or ""
    properties: dict[str, dict[str, str]] = {}
    required: list[str] = []
    if callable(tool_fn):
        try:
            sig = inspect.signature(tool_fn)
            for param_name, param in sig.parameters.items():
                ann = param.annotation
                type_name = "string"
                if ann is bool:
                    type_name = "boolean"
                elif ann is int:
                    type_name = "integer"
                elif ann is float:
                    type_name = "number"
                properties[param_name] = {"type": type_name, "description": ""}
                if param.default is inspect.Parameter.empty:
                    required.append(param_name)
        except Exception:
            pass
    return {
        "type": "function",
        "function": {
            "name": getattr(tool_fn, "__name__", str(tool_fn)),
            "description": doc,
            "parameters": {
                "type": "object",
                "required": required,
                "properties": properties,
            },
        },
    }


def _tool_schema_tokens(tool_fn: Any) -> int:
    doc = getattr(tool_fn, "__doc__", None)
    fn_id = getattr(tool_fn, "__qualname__", None) or getattr(tool_fn, "__name__", None) or repr(tool_fn)
    mod_name = getattr(tool_fn, "__module__", "")
    cache_key = (f"{mod_name}.{fn_id}", doc if isinstance(doc, str) else None)
    cached = _TOOL_SCHEMA_TOKENS_CACHE.get(cache_key)
    if cached is not None:
        return cached

    schema_obj = _build_tool_schema_for_estimate(tool_fn)
    tokens = estimate_tokens(json.dumps(schema_obj, ensure_ascii=False, default=str))
    if len(_TOOL_SCHEMA_TOKENS_CACHE) >= _TOOL_SCHEMA_CACHE_MAX:
        _TOOL_SCHEMA_TOKENS_CACHE.clear()
    _TOOL_SCHEMA_TOKENS_CACHE[cache_key] = tokens
    return tokens


def estimate_tools_tokens(tools: Sequence[Any] | None = None) -> int:
    """Оценить суммарный бюджет JSON-схем передаваемых инструментов."""
    if not tools:
        return 0
    return sum(_tool_schema_tokens(tool_fn) for tool_fn in tools)


def _effective_response_reserve(num_ctx: int) -> int:
    return min(config.MAX_RESPONSE_TOKENS, max(128, num_ctx // 2))


def compute_context_budget(
    num_ctx: int,
    tools: Sequence[Any] | None = None,
) -> tuple[int, int]:
    """Вычислить согласованные бюджеты (input_budget, response_reserve) в рамках num_ctx."""
    tools_tokens = estimate_tools_tokens(tools)
    if tools_tokens == 0:
        response_reserve = _effective_response_reserve(num_ctx)
        input_budget = max(64, num_ctx - response_reserve)
        return input_budget, response_reserve

    remaining = num_ctx - tools_tokens
    if remaining >= 256:
        response_reserve = min(config.MAX_RESPONSE_TOKENS, max(128, remaining // 2))
        if remaining - response_reserve < 128:
            response_reserve = max(64, remaining - 128)
        input_budget = max(64, remaining - response_reserve)
        return input_budget, response_reserve

    response_reserve = max(64, min(config.MAX_RESPONSE_TOKENS, num_ctx // 4))
    input_budget = max(64, num_ctx - response_reserve - tools_tokens)
    return input_budget, response_reserve


def fit_tools_to_context(
    tools: Sequence[Any] | None,
    num_ctx: int,
) -> tuple[list[Any], bool]:
    """Отфильтровать схемы инструментов, чтобы схемы + диалог + ответ уместились в num_ctx."""
    if not tools:
        return [], False
    min_reserve = max(128, min(config.MAX_RESPONSE_TOKENS, num_ctx // 4))
    min_input = max(128, num_ctx // 4)
    max_tools_budget = max(0, num_ctx - min_reserve - min_input)
    kept: list[Any] = []
    used = 0
    for fn in tools:
        tok = _tool_schema_tokens(fn)
        if used + tok <= max_tools_budget:
            kept.append(fn)
            used += tok
    return kept, len(kept) < len(tools)


def truncate_text_to_token_budget(
    text: str,
    max_tokens: int,
    *,
    marker: str = TRUNCATION_MARKER,
) -> tuple[str, bool]:
    """Предсказуемо сократить текст (начало + маркер + конец) под лимит токенов."""
    if not text:
        return "", False
    if max_tokens <= 0:
        return "", True
    if estimate_tokens(text) <= max_tokens:
        return text, False

    marker_tokens = estimate_tokens(marker)
    if max_tokens <= marker_tokens + 4:
        lo, hi = 0, len(text)
        best = ""
        ellipsis = "..."
        use_ellipsis = estimate_tokens(ellipsis) < max_tokens
        while lo <= hi:
            mid = (lo + hi) // 2
            candidate = (text[:mid] + ellipsis) if use_ellipsis else text[:mid]
            if estimate_tokens(candidate) <= max_tokens:
                best = candidate
                lo = mid + 1
            else:
                hi = mid - 1
        return best, True

    lo, hi = 0, len(text)
    best = marker.strip()
    while lo <= hi:
        mid = (lo + hi) // 2
        head_len = int(mid * 0.65)
        tail_len = mid - head_len
        head = text[:head_len]
        tail = text[-tail_len:] if tail_len > 0 else ""
        candidate = f"{head}{marker}{tail}"
        if estimate_tokens(candidate) <= max_tokens:
            best = candidate
            lo = mid + 1
        else:
            hi = mid - 1
    return best, True


def _truncate_text_to_char_budget(
    text: str,
    max_chars: int,
    *,
    marker: str = TRUNCATION_MARKER,
) -> tuple[str, bool]:
    """Сократить текст под жёсткий символьный лимит с сохранением начала и конца."""
    if max_chars <= 0:
        return "", bool(text)
    if len(text) <= max_chars:
        return text, False
    if max_chars <= len(marker) + 8:
        if max_chars <= 3:
            return text[:max_chars], True
        return text[: max_chars - 3] + "...", True
    avail = max_chars - len(marker)
    head_len = int(avail * 0.65)
    tail_len = avail - head_len
    tail = text[-tail_len:] if tail_len > 0 else ""
    return f"{text[:head_len]}{marker}{tail}", True


def _trim_memory_block(memory_block: str, max_tokens: int) -> str:
    """Ограничить блок постоянной памяти по лимиту токенов без обрыва строк."""
    if not memory_block or max_tokens <= 0:
        return ""
    if estimate_tokens(memory_block) <= max_tokens:
        return memory_block

    lines = memory_block.splitlines()
    if len(lines) <= 1:
        trimmed, _ = truncate_text_to_token_budget(memory_block, max_tokens)
        return trimmed

    header = lines[0]
    marker_tokens = estimate_tokens(MEMORY_TRUNCATION_MARKER) + 1
    kept_lines = [header]
    used_tokens = estimate_tokens(header)
    dropped = False
    for line in lines[1:]:
        line_tokens = estimate_tokens(line) + 1
        if used_tokens + line_tokens + marker_tokens <= max_tokens:
            kept_lines.append(line)
            used_tokens += line_tokens
        else:
            dropped = True
            break

    if len(kept_lines) == 1:
        return ""
    if dropped:
        kept_lines.append(MEMORY_TRUNCATION_MARKER)
    return "\n".join(kept_lines)


def _trim_conversation_with_notices(
    messages: Sequence[ChatMessage],
    *,
    system_payload: str,
    tools: Sequence[Any] | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Собрать диалог под полный бюджет токенов и вернуть список предупреждений."""
    conversation = [
        item
        for item in messages
        if item.get("role") in {"user", "assistant"}
        and isinstance(item.get("content"), str)
        and item["content"].strip()
    ]

    active_tools = TOOL_FUNCTIONS if tools is None else tools
    budget = ContextBudget.for_context(active_tools)
    input_budget = budget.input_budget
    sys_tokens = estimate_message_tokens({"role": "system", "content": system_payload})
    max_sys = budget.max_system_tokens(min_conv_floor=64, min_sys_floor=32)
    if sys_tokens + max(64, input_budget // 3) > input_budget:
        system_payload, _ = truncate_text_to_token_budget(system_payload, max_sys)
        sys_tokens = estimate_message_tokens({"role": "system", "content": system_payload})
    conv_token_budget = max(64, input_budget - sys_tokens)
    char_budget = get_max_history_chars()

    used_tokens = 0
    used_chars = 0
    selected: list[dict[str, Any]] = []
    notices: list[str] = []

    for idx, item in enumerate(reversed(conversation)):
        content = item["content"]
        if idx == 0:
            max_msg_tokens = max(16, conv_token_budget - 4)
            content, was_tok_trimmed = truncate_text_to_token_budget(
                content, max_msg_tokens
            )
            was_char_trimmed = False
            if char_budget > 0 and len(content) > char_budget:
                content, was_char_trimmed = _truncate_text_to_char_budget(
                    content, char_budget
                )
            if was_tok_trimmed or was_char_trimmed:
                notices.append(
                    "Сообщение превысило доступный бюджет контекста и было сокращено (начало и конец сохранены)."
                )
            msg_tokens = estimate_message_tokens({"role": item["role"], "content": content})
            selected.append({"role": item["role"], "content": content})
            used_tokens += msg_tokens
            used_chars += len(content)
            continue

        rem_tokens = conv_token_budget - used_tokens
        rem_chars = char_budget - used_chars if char_budget > 0 else len(content)
        msg_tokens = estimate_message_tokens({"role": item["role"], "content": content})

        if idx >= 2 and (msg_tokens > rem_tokens or (char_budget > 0 and len(content) > rem_chars)):
            break

        if idx == 1 and (msg_tokens > rem_tokens or (char_budget > 0 and len(content) > rem_chars)):
            if rem_tokens < 24 or (char_budget > 0 and rem_chars < 24):
                break
            content, _ = truncate_text_to_token_budget(content, max(16, rem_tokens - 4))
            if char_budget > 0 and len(content) > rem_chars:
                content, _ = _truncate_text_to_char_budget(content, rem_chars)
            if not content.strip():
                break
            msg_tokens = estimate_message_tokens({"role": item["role"], "content": content})

        selected.append({"role": item["role"], "content": content})
        used_tokens += msg_tokens
        used_chars += len(content)

    selected.reverse()
    return [{"role": "system", "content": system_payload}, *selected], notices


def trim_messages_for_model(
    messages: Sequence[ChatMessage],
    *,
    system_prompt: str | None = None,
    tools: Sequence[Any] | None = None,
) -> list[dict[str, Any]]:
    """Собрать историю для контекста модели с учётом бюджета токенов и лимита истории."""
    system_messages = [item for item in messages if item.get("role") == "system"]
    system_payload = (
        system_prompt
        if system_prompt is not None
        else (system_messages[0]["content"] if system_messages else "Отвечай по-русски.")
    )
    active_tools = TOOL_FUNCTIONS if tools is None else tools
    trimmed, _ = _trim_conversation_with_notices(
        messages,
        system_payload=system_payload,
        tools=active_tools,
    )
    return trimmed


def fit_messages_to_budget(
    working_messages: Sequence[Mapping[str, Any]],
    *,
    tools: Sequence[Any] | None = None,
    num_ctx: int | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Пересчитать и сжать историю и выводы инструментов под доступный бюджет контекста."""
    msgs: list[dict[str, Any]] = [dict(m) for m in working_messages]
    if not msgs:
        return msgs, []

    budget = ContextBudget.for_context(tools, num_ctx=num_ctx)
    input_budget = budget.input_budget

    def _total_tokens() -> int:
        return budget.messages_tokens(msgs)

    if budget.fits(msgs):
        return msgs, []

    notices: list[str] = []

    first_loop_idx = next(
        (
            idx
            for idx, m in enumerate(msgs)
            if idx > 0 and (m.get("role") == "tool" or m.get("tool_calls"))
        ),
        None,
    )
    anchor_search_end = first_loop_idx if first_loop_idx is not None else len(msgs)
    active_user_idx = next(
        (
            idx
            for idx in range(anchor_search_end - 1, 0, -1)
            if msgs[idx].get("role") == "user"
        ),
        None,
    )

    # 1. Удаляем старые ходы диалога до активного запроса
    if active_user_idx is not None and active_user_idx > 1:
        while active_user_idx > 1 and _total_tokens() > input_budget:
            msgs.pop(1)
            active_user_idx -= 1

    if _total_tokens() <= input_budget:
        return msgs, notices

    # 2. Убираем промежуточный thinking из прошлых шагов ассистента
    for m in msgs:
        if _total_tokens() <= input_budget:
            break
        if m.get("role") == "assistant" and m.get("thinking"):
            m["thinking"] = ""

    if _total_tokens() <= input_budget:
        return msgs, notices

    # 3. Сжимаем слишком длинные выводы инструментов
    tool_indices = [idx for idx, m in enumerate(msgs) if m.get("role") == "tool"]
    if tool_indices:
        tool_trimmed = False
        for idx in sorted(
            tool_indices,
            key=lambda i: len(str(msgs[i].get("content") or "")),
            reverse=True,
        ):
            total_now = _total_tokens()
            if total_now <= input_budget:
                break
            content = str(msgs[idx].get("content") or "")
            cur_tok = estimate_tokens(content)
            excess = total_now - input_budget
            target_tok = max(48, cur_tok - excess)
            if target_tok < cur_tok:
                new_content, changed = truncate_text_to_token_budget(
                    content,
                    target_tok,
                    marker=TOOL_TRUNCATION_MARKER,
                )
                if changed:
                    msgs[idx]["content"] = new_content
                    tool_trimmed = True
        if tool_trimmed:
            notices.append(
                "Вывод инструмента превысил лимит контекста и был сокращён."
            )

    if _total_tokens() <= input_budget:
        return msgs, notices

    # 4. Сначала сжимаем system, active_user и текстовые сообщения до удаления tool-шагов.
    if msgs[0].get("role") == "system":
        max_sys_tokens = budget.max_system_tokens(min_conv_floor=256, min_sys_floor=128)
        sys_tok = estimate_message_tokens(msgs[0])
        if sys_tok > max_sys_tokens:
            sys_content = str(msgs[0].get("content") or "")
            new_sys, changed = truncate_text_to_token_budget(
                sys_content, max(64, max_sys_tokens - 4)
            )
            if changed:
                msgs[0]["content"] = new_sys

    def _compress_message_index(idx: int) -> None:
        total_now = _total_tokens()
        if total_now <= input_budget:
            return
        content = str(msgs[idx].get("content") or "")
        if not content:
            return
        cur_tok = estimate_tokens(content)
        excess = total_now - input_budget
        target_tok = max(16, cur_tok - excess)
        marker = (
            TOOL_TRUNCATION_MARKER
            if msgs[idx].get("role") == "tool"
            else TRUNCATION_MARKER
        )
        new_content, changed = truncate_text_to_token_budget(
            content, target_tok, marker=marker
        )
        if changed:
            msgs[idx]["content"] = new_content
            if msgs[idx].get("role") == "user":
                notices.append(
                    "Сообщение превысило доступный бюджет контекста и было сокращено (начало и конец сохранены)."
                )
            elif msgs[idx].get("role") == "tool":
                notices.append(
                    "Вывод инструмента превысил лимит контекста и был сокращён."
                )

    if _total_tokens() > input_budget:
        non_tool_indices = [
            idx
            for idx in range(1, len(msgs))
            if msgs[idx].get("role") != "tool"
        ]
        if non_tool_indices and len(msgs) - 1 in non_tool_indices:
            non_tool_indices = [i for i in non_tool_indices if i != len(msgs) - 1] + [len(msgs) - 1]
        for idx in non_tool_indices:
            if _total_tokens() <= input_budget:
                break
            _compress_message_index(idx)

    if _total_tokens() > input_budget:
        for idx in range(1, len(msgs)):
            if _total_tokens() <= input_budget:
                break
            if msgs[idx].get("role") == "tool":
                _compress_message_index(idx)

    # 5. Если даже после сжатия текстов бюджет превышен — удаляем старые промежуточные шаги,
    #    сохраняя самый свежий/единственный раунд tool-выводов; при необходимости дожимаем system.
    start_protect = active_user_idx if active_user_idx is not None else 1
    evicted_steps = False
    while _total_tokens() > input_budget and len(msgs) > start_protect + 2:
        last_tool_group_start = next(
            (
                i
                for i in range(len(msgs) - 1, start_protect, -1)
                if msgs[i].get("role") == "assistant" and msgs[i].get("tool_calls")
            ),
            None,
        )
        if last_tool_group_start is not None and start_protect + 1 >= last_tool_group_start:
            break
        popped = msgs.pop(start_protect + 1)
        evicted_steps = True
        if popped.get("role") == "assistant" and popped.get("tool_calls"):
            while (
                len(msgs) > start_protect + 1
                and msgs[start_protect + 1].get("role") == "tool"
            ):
                msgs.pop(start_protect + 1)

    if _total_tokens() > input_budget and msgs[0].get("role") == "system":
        excess = _total_tokens() - input_budget
        sys_content = str(msgs[0].get("content") or "")
        sys_content_tok = estimate_tokens(sys_content)
        target_sys_tok = max(32, sys_content_tok - excess)
        if target_sys_tok < sys_content_tok:
            new_sys, changed = truncate_text_to_token_budget(sys_content, target_sys_tok)
            if changed:
                msgs[0]["content"] = new_sys

    while _total_tokens() > input_budget and len(msgs) > start_protect + 2:
        popped = msgs.pop(start_protect + 1)
        evicted_steps = True
        if popped.get("role") == "assistant" and popped.get("tool_calls"):
            while (
                len(msgs) > start_protect + 1
                and msgs[start_protect + 1].get("role") == "tool"
            ):
                msgs.pop(start_protect + 1)

    if evicted_steps:
        notices.append(
            "Часть промежуточных шагов истории была удалена из-за лимита контекста."
        )

    return msgs, list(dict.fromkeys(notices))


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
        r"(?<![a-zA-Z0-9_.])[\d\s().,+\-*/%]{3,}(?![a-zA-Z0-9_])",
        normalized_text,
    )
    for cand in math_candidates:
        cand_clean = cand.rstrip(" ,.").lstrip(" ,")
        if cand_clean.startswith(".") and not re.match(r"^\.\d", cand_clean):
            cand_clean = cand_clean.lstrip(".")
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
    memory_block = relevant_memory_block(last_user_text)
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
    trimmed_memory = _trim_memory_block(memory_block, memory_budget) if memory_block else ""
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

    system_messages = [item for item in messages if item.get("role") == "system"]
    base_system_prompt = (
        system_messages[0]["content"] if system_messages else "Отвечай по-русски."
    )
    precomputed_datetime: str | None = None
    effective_messages: list[ChatMessage] = [dict(item) for item in messages]  # type: ignore[misc]
    effective_user_text = last_user_text
    if datetime_arguments is not None and remaining_request:
        precomputed_datetime = datetime_answer(datetime_arguments)
        effective_user_text = remaining_request
        for message in reversed(effective_messages):
            if message.get("role") == "user":
                message["content"] = remaining_request
                break

    budget_tools = TOOL_FUNCTIONS if tools_override is None else tools_override
    runtime_system_prompt = _build_runtime_system_prompt(
        model,
        base_system_prompt,
        effective_user_text,
        precomputed_datetime=precomputed_datetime,
        tools=budget_tools,
        include_tool_instructions=include_tool_instructions,
    )
    working_messages = trim_messages_for_model(
        effective_messages,
        system_prompt=runtime_system_prompt,
        tools=budget_tools,
    )
    return None, working_messages

"""Token budget accounting, message truncation, and context packing."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .. import config
from ..config import get_max_history_chars
from ..types import ChatMessage
from .context_compaction import (
    USER_TRUNCATED_NOTICE as _USER_TRUNCATED_NOTICE,
)
from .context_compaction import (
    compact_messages_in_place,
)
from .token_estimator import (
    MEMORY_TRUNCATION_MARKER,
    estimate_message_tokens,
    estimate_tokens,
    estimate_tools_tokens,
    tool_schema_tokens,
    truncate_text_to_char_budget,
    truncate_text_to_token_budget,
)


@dataclass(frozen=True, slots=True)
class ContextBudget:
    """Unified estimator for input, tool-schema, and response token budgets."""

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
    ) -> ContextBudget:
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
        min_conv_floor: int = 128,
        min_sys_floor: int = 64,
    ) -> int:
        min_conv_reserve = max(min_conv_floor, self.input_budget // 3)
        return max(min_sys_floor, self.input_budget - min_conv_reserve)


def _effective_response_reserve(num_ctx: int) -> int:
    return min(config.MAX_RESPONSE_TOKENS, max(128, num_ctx // 2))


def compute_context_budget(
    num_ctx: int,
    tools: Sequence[Any] | None = None,
) -> tuple[int, int]:
    """Compute consistent (input_budget, response_reserve) within num_ctx."""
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
    """Filter tool schemas so schemas, history, and response fit in num_ctx."""
    if not tools:
        return [], False
    min_reserve = max(128, min(config.MAX_RESPONSE_TOKENS, num_ctx // 4))
    min_input = max(128, num_ctx // 4)
    max_tools_budget = max(0, num_ctx - min_reserve - min_input)
    kept: list[Any] = []
    used = 0
    for fn in tools:
        tok = tool_schema_tokens(fn)
        if used + tok <= max_tools_budget:
            kept.append(fn)
            used += tok
    return kept, len(kept) < len(tools)


def trim_memory_block(memory_block: str, max_tokens: int) -> str:
    """Trim the persistent memory block to a token budget on line boundaries."""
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


def _truncate_latest_item(
    content: str,
    conv_token_budget: int,
    char_budget: int,
) -> tuple[str, bool]:
    content, tok_trimmed = truncate_text_to_token_budget(content, max(16, conv_token_budget - 4))
    char_trimmed = False
    if char_budget > 0 and len(content) > char_budget:
        content, char_trimmed = truncate_text_to_char_budget(content, char_budget)
    return content, (tok_trimmed or char_trimmed)


def _fit_previous_item(
    content: str,
    idx: int,
    msg_tokens: int,
    rem_tokens: int,
    rem_chars: int,
    char_budget: int,
) -> tuple[str, int] | None:
    exceeds = msg_tokens > rem_tokens or (char_budget > 0 and len(content) > rem_chars)
    if not exceeds:
        return content, msg_tokens
    if idx >= 2 or rem_tokens < 24 or (char_budget > 0 and rem_chars < 24):
        return None
    trimmed, _ = truncate_text_to_token_budget(content, max(16, rem_tokens - 4))
    if char_budget > 0 and len(trimmed) > rem_chars:
        trimmed, _ = truncate_text_to_char_budget(trimmed, rem_chars)
    if not trimmed.strip():
        return None
    return trimmed, estimate_message_tokens({"role": "assistant", "content": trimmed})


def _trim_conversation_with_notices(
    messages: Sequence[ChatMessage],
    *,
    system_payload: str,
    tools: Sequence[Any] | None = None,
    max_history_chars: int | None = None,
    num_ctx: int | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Pack conversation history into the token budget and collect notices."""
    conversation = [
        item
        for item in messages
        if item.get("role") in {"user", "assistant"}
        and isinstance(item.get("content"), str)
        and item["content"].strip()
    ]

    budget = ContextBudget.for_context(() if tools is None else tools, num_ctx=num_ctx)
    input_budget = budget.input_budget
    sys_tokens = estimate_message_tokens({"role": "system", "content": system_payload})
    if sys_tokens + max(128, input_budget // 3) > input_budget:
        max_sys = budget.max_system_tokens()
        system_payload, _ = truncate_text_to_token_budget(system_payload, max_sys)
        sys_tokens = estimate_message_tokens({"role": "system", "content": system_payload})
    conv_token_budget = max(64, input_budget - sys_tokens)
    char_budget = get_max_history_chars() if max_history_chars is None else max_history_chars

    used_tokens = 0
    used_chars = 0
    selected: list[dict[str, Any]] = []
    notices: list[str] = []

    for idx, item in enumerate(reversed(conversation)):
        content = item["content"]
        if idx == 0:
            content, was_trimmed = _truncate_latest_item(content, conv_token_budget, char_budget)
            if was_trimmed:
                notices.append(_USER_TRUNCATED_NOTICE)
            msg_tokens = estimate_message_tokens({"role": item["role"], "content": content})
        else:
            rem_tokens = conv_token_budget - used_tokens
            rem_chars = char_budget - used_chars if char_budget > 0 else len(content)
            raw_tokens = estimate_message_tokens({"role": item["role"], "content": content})
            fitted = _fit_previous_item(content, idx, raw_tokens, rem_tokens, rem_chars, char_budget)
            if fitted is None:
                break
            content, msg_tokens = fitted

        selected.append({"role": item["role"], "content": content})
        used_tokens += msg_tokens
        used_chars += len(content)

    selected.reverse()
    return [{"role": "system", "content": system_payload}, *selected], notices


def trim_messages_with_notices(
    messages: Sequence[ChatMessage],
    *,
    system_prompt: str | None = None,
    tools: Sequence[Any] | None = None,
    max_history_chars: int | None = None,
    num_ctx: int | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Build model message history respecting token/history limits and return notices."""
    system_messages = [item for item in messages if item.get("role") == "system"]
    system_payload = (
        system_prompt
        if system_prompt is not None
        else (system_messages[0]["content"] if system_messages else "Отвечай по-русски.")
    )
    active_tools: Sequence[Any] = () if tools is None else tools
    return _trim_conversation_with_notices(
        messages,
        system_payload=system_payload,
        tools=active_tools,
        max_history_chars=max_history_chars,
        num_ctx=num_ctx,
    )


def trim_messages_for_model(
    messages: Sequence[ChatMessage],
    *,
    system_prompt: str | None = None,
    tools: Sequence[Any] | None = None,
    max_history_chars: int | None = None,
    num_ctx: int | None = None,
) -> list[dict[str, Any]]:
    """Build model message history respecting token and history limits."""
    trimmed, _ = trim_messages_with_notices(
        messages,
        system_prompt=system_prompt,
        tools=tools,
        max_history_chars=max_history_chars,
        num_ctx=num_ctx,
    )
    return trimmed


def fit_messages_to_budget(
    working_messages: Sequence[Mapping[str, Any]],
    *,
    tools: Sequence[Any] | None = None,
    num_ctx: int | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Recalculate and compress history and tool outputs to fit the budget."""
    msgs: list[dict[str, Any]] = [dict(m) for m in working_messages]
    if not msgs:
        return msgs, []

    budget = ContextBudget.for_context(tools, num_ctx=num_ctx)
    if budget.fits(msgs):
        return msgs, []

    notices = compact_messages_in_place(msgs, budget)
    return msgs, list(dict.fromkeys(notices))

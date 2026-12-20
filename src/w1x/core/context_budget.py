"""Token budget accounting, message truncation, and context packing."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .. import config
from ..config import get_max_history_chars
from ..types import ChatMessage
from .token_estimator import (
    MEMORY_TRUNCATION_MARKER,
    TOOL_TRUNCATION_MARKER,
    TRUNCATION_MARKER,
    estimate_message_tokens,
    estimate_tokens,
    estimate_tools_tokens,
    tool_schema_tokens,
    truncate_text_to_char_budget,
    truncate_text_to_token_budget,
)

_USER_TRUNCATED_NOTICE = (
    "Сообщение превысило доступный бюджет контекста и было сокращено (начало и конец сохранены)."
)
_TOOL_TRUNCATED_NOTICE = "Вывод инструмента превысил лимит контекста и был сокращён."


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
        min_conv_floor: int = 64,
        min_sys_floor: int = 32,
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
) -> tuple[list[dict[str, Any]], list[str]]:
    """Pack conversation history into the token budget and collect notices."""
    conversation = [
        item
        for item in messages
        if item.get("role") in {"user", "assistant"}
        and isinstance(item.get("content"), str)
        and item["content"].strip()
    ]

    budget = ContextBudget.for_context(() if tools is None else tools)
    input_budget = budget.input_budget
    sys_tokens = estimate_message_tokens({"role": "system", "content": system_payload})
    if sys_tokens + max(64, input_budget // 3) > input_budget:
        max_sys = budget.max_system_tokens(min_conv_floor=64, min_sys_floor=32)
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


def trim_messages_for_model(
    messages: Sequence[ChatMessage],
    *,
    system_prompt: str | None = None,
    tools: Sequence[Any] | None = None,
    max_history_chars: int | None = None,
) -> list[dict[str, Any]]:
    """Build model message history respecting token and history limits."""
    system_messages = [item for item in messages if item.get("role") == "system"]
    system_payload = (
        system_prompt
        if system_prompt is not None
        else (system_messages[0]["content"] if system_messages else "Отвечай по-русски.")
    )
    active_tools: Sequence[Any] = () if tools is None else tools
    trimmed, _ = _trim_conversation_with_notices(
        messages,
        system_payload=system_payload,
        tools=active_tools,
        max_history_chars=max_history_chars,
    )
    return trimmed


def _find_active_user_index(msgs: Sequence[Mapping[str, Any]]) -> int | None:
    first_loop_idx = next(
        (
            idx
            for idx, m in enumerate(msgs)
            if idx > 0 and (m.get("role") == "tool" or m.get("tool_calls"))
        ),
        None,
    )
    anchor_search_end = first_loop_idx if first_loop_idx is not None else len(msgs)
    return next(
        (
            idx
            for idx in range(anchor_search_end - 1, 0, -1)
            if msgs[idx].get("role") == "user"
        ),
        None,
    )


def _drop_old_turns(
    msgs: list[dict[str, Any]],
    active_user_idx: int | None,
    budget: ContextBudget,
) -> int | None:
    if active_user_idx is None or active_user_idx <= 1:
        return active_user_idx
    while active_user_idx > 1 and not budget.fits(msgs):
        msgs.pop(1)
        active_user_idx -= 1
    return active_user_idx


def _strip_assistant_thinking(msgs: list[dict[str, Any]], budget: ContextBudget) -> None:
    for m in msgs:
        if budget.fits(msgs):
            break
        if m.get("role") == "assistant" and m.get("thinking"):
            m["thinking"] = ""


def _compress_tool_outputs(
    msgs: list[dict[str, Any]],
    budget: ContextBudget,
    notices: list[str],
) -> None:
    tool_indices = [idx for idx, m in enumerate(msgs) if m.get("role") == "tool"]
    if not tool_indices:
        return
    tool_trimmed = False
    for idx in sorted(
        tool_indices,
        key=lambda i: len(str(msgs[i].get("content") or "")),
        reverse=True,
    ):
        excess = budget.excess(msgs)
        if excess == 0:
            break
        content = str(msgs[idx].get("content") or "")
        cur_tok = estimate_tokens(content)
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
        notices.append(_TOOL_TRUNCATED_NOTICE)


def _compress_message_at(
    msgs: list[dict[str, Any]],
    idx: int,
    budget: ContextBudget,
    notices: list[str],
) -> None:
    excess = budget.excess(msgs)
    if excess == 0:
        return
    content = str(msgs[idx].get("content") or "")
    if not content:
        return
    cur_tok = estimate_tokens(content)
    target_tok = max(16, cur_tok - excess)
    role = msgs[idx].get("role")
    marker = TOOL_TRUNCATION_MARKER if role == "tool" else TRUNCATION_MARKER
    new_content, changed = truncate_text_to_token_budget(
        content, target_tok, marker=marker
    )
    if not changed:
        return
    msgs[idx]["content"] = new_content
    if role == "user":
        notices.append(_USER_TRUNCATED_NOTICE)
    elif role == "tool":
        notices.append(_TOOL_TRUNCATED_NOTICE)


def _compress_indices(
    msgs: list[dict[str, Any]],
    indices: Sequence[int],
    budget: ContextBudget,
    notices: list[str],
) -> None:
    for idx in indices:
        if budget.fits(msgs):
            break
        _compress_message_at(msgs, idx, budget, notices)


def _compress_messages_in_place(
    msgs: list[dict[str, Any]],
    budget: ContextBudget,
    notices: list[str],
) -> None:
    if msgs[0].get("role") == "system":
        max_sys_tokens = budget.max_system_tokens(min_conv_floor=256, min_sys_floor=128)
        if estimate_message_tokens(msgs[0]) > max_sys_tokens:
            new_sys, changed = truncate_text_to_token_budget(
                str(msgs[0].get("content") or ""), max(64, max_sys_tokens - 4)
            )
            if changed:
                msgs[0]["content"] = new_sys

    if budget.fits(msgs):
        return
    non_tool = [idx for idx in range(1, len(msgs)) if msgs[idx].get("role") != "tool"]
    if non_tool and len(msgs) - 1 in non_tool:
        non_tool = [i for i in non_tool if i != len(msgs) - 1] + [len(msgs) - 1]
    _compress_indices(msgs, non_tool, budget, notices)

    if budget.fits(msgs):
        return
    tool_indices = [idx for idx in range(1, len(msgs)) if msgs[idx].get("role") == "tool"]
    _compress_indices(msgs, tool_indices, budget, notices)


def _pop_step_group(msgs: list[dict[str, Any]], index: int) -> None:
    popped = msgs.pop(index)
    if popped.get("role") == "assistant" and popped.get("tool_calls"):
        while len(msgs) > index and msgs[index].get("role") == "tool":
            msgs.pop(index)


def _evict_intermediate_steps(
    msgs: list[dict[str, Any]],
    active_user_idx: int | None,
    budget: ContextBudget,
    notices: list[str],
) -> None:
    start_protect = active_user_idx if active_user_idx is not None else 1
    evicted_steps = False
    while not budget.fits(msgs) and len(msgs) > start_protect + 2:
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
        _pop_step_group(msgs, start_protect + 1)
        evicted_steps = True

    if not budget.fits(msgs) and msgs[0].get("role") == "system":
        excess = budget.excess(msgs)
        sys_content = str(msgs[0].get("content") or "")
        sys_content_tok = estimate_tokens(sys_content)
        target_sys_tok = max(32, sys_content_tok - excess)
        if target_sys_tok < sys_content_tok:
            new_sys, changed = truncate_text_to_token_budget(sys_content, target_sys_tok)
            if changed:
                msgs[0]["content"] = new_sys

    while not budget.fits(msgs) and len(msgs) > start_protect + 2:
        _pop_step_group(msgs, start_protect + 1)
        evicted_steps = True

    if evicted_steps:
        notices.append(
            "Часть промежуточных шагов истории была удалена из-за лимита контекста."
        )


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

    notices: list[str] = []
    active_user_idx = _find_active_user_index(msgs)

    active_user_idx = _drop_old_turns(msgs, active_user_idx, budget)
    if budget.fits(msgs):
        return msgs, notices

    _strip_assistant_thinking(msgs, budget)
    if budget.fits(msgs):
        return msgs, notices

    _compress_tool_outputs(msgs, budget, notices)
    if budget.fits(msgs):
        return msgs, notices

    _compress_messages_in_place(msgs, budget, notices)
    if not budget.fits(msgs):
        _evict_intermediate_steps(msgs, active_user_idx, budget, notices)

    return msgs, list(dict.fromkeys(notices))

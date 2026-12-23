"""In-place compaction and step eviction helpers for active tool-loop histories."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from .token_estimator import (
    TOOL_TRUNCATION_MARKER,
    TRUNCATION_MARKER,
    estimate_message_tokens,
    estimate_tokens,
    truncate_text_to_token_budget,
)

if TYPE_CHECKING:
    from .context_budget import ContextBudget

USER_TRUNCATED_NOTICE = (
    "Сообщение превысило доступный бюджет контекста и было сокращено (начало и конец сохранены)."
)
TOOL_TRUNCATED_NOTICE = "Вывод инструмента превысил лимит контекста и был сокращён."

_SYNTHETIC_USER_PREFIXES = (
    "Теперь сформулируй итоговый",
    "Твой предыдущий ответ пустой или содержит отказ",
    "Используй полученные данные",
)


def is_synthetic_user_message(msg: Mapping[str, Any]) -> bool:
    """Return True for engine-generated follow-up or recovery user instructions."""
    if msg.get("role") != "user":
        return False
    return str(msg.get("content") or "").startswith(_SYNTHETIC_USER_PREFIXES)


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
        notices.append(TOOL_TRUNCATED_NOTICE)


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
    new_content, changed = truncate_text_to_token_budget(content, target_tok, marker=marker)
    if not changed:
        return
    msgs[idx]["content"] = new_content
    if role == "user" and not is_synthetic_user_message(msgs[idx]):
        notices.append(USER_TRUNCATED_NOTICE)
    elif role == "tool":
        notices.append(TOOL_TRUNCATED_NOTICE)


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
        max_sys_tokens = budget.max_system_tokens()
        if estimate_message_tokens(msgs[0]) > max_sys_tokens:
            new_sys, changed = truncate_text_to_token_budget(
                str(msgs[0].get("content") or ""), max(64, max_sys_tokens - 4)
            )
            if changed:
                msgs[0]["content"] = new_sys

    if budget.fits(msgs):
        return
    non_tool = [idx for idx in range(1, len(msgs)) if msgs[idx].get("role") != "tool"]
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
    start_protect = active_user_idx if active_user_idx is not None else 0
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
        if (
            msgs[-1].get("role") == "user"
            and is_synthetic_user_message(msgs[-1])
            and msgs[start_protect + 1].get("role") == "assistant"
            and msgs[start_protect + 1].get("tool_calls")
        ):
            break
        _pop_step_group(msgs, start_protect + 1)
        evicted_steps = True

    if evicted_steps:
        notices.append(
            "Часть промежуточных шагов истории была удалена из-за лимита контекста."
        )


def compact_messages_in_place(
    msgs: list[dict[str, Any]],
    budget: ContextBudget,
) -> list[str]:
    """Run staged history compaction and eviction until messages fit the budget."""
    notices: list[str] = []
    active_user_idx = _find_active_user_index(msgs)

    active_user_idx = _drop_old_turns(msgs, active_user_idx, budget)
    if budget.fits(msgs):
        return notices

    _strip_assistant_thinking(msgs, budget)
    if budget.fits(msgs):
        return notices

    _compress_tool_outputs(msgs, budget, notices)
    if budget.fits(msgs):
        return notices

    _compress_messages_in_place(msgs, budget, notices)
    if not budget.fits(msgs):
        _evict_intermediate_steps(msgs, active_user_idx, budget, notices)

    return notices

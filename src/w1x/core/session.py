"""Session state management and persistence coordination without UI dependencies."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from ..storage import chat_store
from ..storage.chat_store import SaveChatResult, new_context
from ..types import ChatMessage, SessionTotals, StatsRecord
from .stats import add_to_totals, empty_totals


@dataclass(slots=True)
class SessionState:
    """Mutable state of an active interactive W1x session."""

    model: str
    system_prompt: str
    messages: list[ChatMessage]
    think_mode: bool | str = False
    stats_enabled: bool = False
    stats_session_override: bool = False
    last_stats: StatsRecord | None = None
    totals: SessionTotals = field(default_factory=empty_totals)
    stats_history: list[StatsRecord | None] = field(default_factory=list)
    last_response: str = ""
    cancelled_prompt: str = ""
    cancelled_allow_antigravity: bool = False
    chat_loaded_ok: bool = True
    last_persist_error: bool = False

    @property
    def allow_antigravity_for_last_turn(self) -> bool:
        if self.cancelled_prompt:
            return self.cancelled_allow_antigravity
        for msg in reversed(self.messages):
            if msg.get("role") == "user":
                return msg.get("allow_antigravity") is True
        return False

    def set_cancelled_prompt(self, prompt: str, *, allow_antigravity: bool = False) -> None:
        self.cancelled_prompt = prompt
        self.cancelled_allow_antigravity = allow_antigravity

    def pop_cancelled_turn(self) -> tuple[str, bool]:
        res = self.cancelled_prompt
        allow_agy = self.cancelled_allow_antigravity
        self.cancelled_prompt = ""
        self.cancelled_allow_antigravity = False
        return res, allow_agy

    def pop_cancelled_prompt(self) -> str:
        return self.pop_cancelled_turn()[0]

    def append_user_message(self, prompt: str, *, allow_antigravity: bool = False) -> None:
        self.pop_cancelled_prompt()
        if self.messages and self.messages[-1].get("role") == "user":
            self.messages.pop()
        msg: ChatMessage = {"role": "user", "content": prompt}
        if allow_antigravity is False:
            msg["allow_antigravity"] = False
        elif allow_antigravity is True:
            msg["allow_antigravity"] = True
        self.messages.append(msg)

    def append_assistant_reply(self, reply: str, stats: StatsRecord | None, *, replace_last: bool = False) -> None:
        if replace_last and self.messages and self.messages[-1].get("role") == "assistant":
            self.messages.pop()
            if self.stats_history:
                self.stats_history.pop()
        self.pop_cancelled_prompt()
        self.messages.append({"role": "assistant", "content": reply})
        self.last_response = reply
        self.last_stats = stats
        self.stats_history.append(stats)
        if stats:
            add_to_totals(self.totals, stats)

    def reset_context(self) -> None:
        self.pop_cancelled_prompt()
        self.messages = new_context(self.system_prompt)
        self.last_stats = None
        self.last_response = ""
        self.totals = empty_totals()
        self.stats_history.clear()

    def undo_turn(self) -> bool:
        self.pop_cancelled_prompt()
        removed = False
        removed_assistant = False
        if self.messages and self.messages[-1].get("role") == "assistant":
            self.messages.pop()
            removed = True
            removed_assistant = True
        if self.messages and self.messages[-1].get("role") == "user":
            self.messages.pop()
            removed = True
        if removed:
            if removed_assistant:
                if self.stats_history:
                    self.stats_history.pop()
                self.last_stats = self.stats_history[-1] if self.stats_history else None
            self.last_response = next(
                (item["content"] for item in reversed(self.messages) if item["role"] == "assistant"),
                "",
            )
        return removed


def persist_session_chat_with_status(
    system_prompt: str,
    messages: Sequence[ChatMessage],
    *,
    save_fn: Callable[[str, Sequence[ChatMessage]], bool | SaveChatResult] | None = None,
    consume_notice_fn: Callable[[], Path | None] | None = None,
) -> SaveChatResult:
    """Persist the current conversation and return structured save and conflict status."""
    if save_fn is not None:
        raw_result = save_fn(system_prompt, list(messages))
        if isinstance(raw_result, SaveChatResult):
            conflict_path = raw_result.conflict_path
            if conflict_path is None and consume_notice_fn is not None:
                conflict_path = consume_notice_fn()
            return SaveChatResult(
                saved=raw_result.saved,
                active_path=raw_result.active_path,
                conflict_path=conflict_path,
            )
        saved = bool(raw_result)
        conflict_path = consume_notice_fn() if consume_notice_fn is not None else None
        return SaveChatResult(
            saved=saved,
            active_path=conflict_path or chat_store.get_active_chat_path(),
            conflict_path=conflict_path,
        )
    result = chat_store.save_current_chat_with_result(system_prompt, list(messages), consume_notice=True)
    if result.conflict_path is None and consume_notice_fn is not None:
        pending_conflict = consume_notice_fn()
        if pending_conflict is not None:
            return SaveChatResult(
                saved=result.saved,
                active_path=result.active_path,
                conflict_path=pending_conflict,
            )
    return result


def persist_session_chat(
    system_prompt: str,
    messages: Sequence[ChatMessage],
    *,
    save_fn: Callable[[str, Sequence[ChatMessage]], bool | SaveChatResult] | None = None,
    consume_notice_fn: Callable[[], Path | None] | None = None,
    on_result: Callable[[bool, Path | None], None] | None = None,
) -> bool:
    """Persist the current conversation and optionally notify a UI callback."""
    result = persist_session_chat_with_status(
        system_prompt,
        messages,
        save_fn=save_fn,
        consume_notice_fn=consume_notice_fn,
    )
    if on_result is not None:
        on_result(result.saved, result.conflict_path)
    return result.saved

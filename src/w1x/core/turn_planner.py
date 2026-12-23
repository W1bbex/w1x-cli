"""Pure state-machine planning and outcome transitions for chat turns."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from ..types import ChatMessage, StatsRecord
from .session import SessionState

TurnMode = Literal["new", "retry_cancelled", "retry_replace", "retry_unanswered"]
FailureReason = Literal["interrupt", "error", "failed_stats", "empty"]


@dataclass(frozen=True, slots=True)
class TurnPlan:
    """Immutable execution plan for the next conversation turn."""

    mode: TurnMode
    user_prompt: str
    allow_antigravity: bool
    request_messages: list[ChatMessage]


@dataclass(frozen=True, slots=True)
class TurnEffect:
    """Post-turn persistence and plain-text notification effect."""

    persist: bool
    notices: tuple[str, ...] = ()
    notice_kinds: tuple[str, ...] = ()


def plan_chat_turn(
    prompt: str,
    *,
    retrying: bool,
    state: SessionState,
    allow_antigravity: bool = False,
) -> TurnPlan | None:
    """Build the next turn plan without mutating conversation history or doing I/O."""
    messages = [msg.copy() for msg in state.messages]
    mode: TurnMode = "new"
    if retrying:
        if state.cancelled_prompt:
            mode = "retry_cancelled"
            prompt = state.cancelled_prompt
            allow_antigravity = state.cancelled_allow_antigravity
        else:
            mode = "retry_unanswered"
            if len(messages) >= 2 and messages[-1]["role"] == "assistant":
                messages.pop()
                mode = "retry_replace"
            if not messages or messages[-1]["role"] != "user":
                return None
            previous = messages[-1]
            return TurnPlan(mode, previous["content"], previous.get("allow_antigravity") is True, messages)

    if messages and messages[-1]["role"] == "user":
        messages.pop()
    messages.append({"role": "user", "content": prompt, "allow_antigravity": allow_antigravity})
    return TurnPlan(mode, prompt, allow_antigravity, messages)


def apply_turn_failure(
    plan: TurnPlan,
    state: SessionState,
    *,
    reason: FailureReason,
    error_text: str = "",
) -> TurnEffect:
    """Keep the original conversation intact until a reply succeeds."""
    if plan.mode == "new":
        if reason == "interrupt":
            state.set_cancelled_prompt(plan.user_prompt, allow_antigravity=plan.allow_antigravity)
        else:
            state.pop_cancelled_prompt()

    notices: list[str] = []
    kinds: list[str] = []
    if reason == "interrupt":
        if plan.mode == "retry_replace":
            notices.append("Генерация остановлена. Предыдущие вопрос и ответ сохранены.")
            kinds.append("warn")
        elif plan.mode == "retry_unanswered":
            notices.append("Генерация остановлена. Сохранённый вопрос остался в истории.")
            kinds.append("warn")
        elif plan.mode == "retry_cancelled":
            notices.append(
                "Генерация остановлена. Исходный вопрос сохранён — "
                "можешь нажать Ctrl+S или повторить /retry."
            )
            kinds.append("warn")
        else:
            notices.append("Генерация остановлена. Запрос удалён из памяти модели (будто не писали).")
            kinds.append("warn")
            notices.append("Нажми Ctrl+S, чтобы вернуть отменённый запрос в строку ввода.")
            kinds.append("hint")
        return TurnEffect(persist=False, notices=tuple(notices), notice_kinds=tuple(kinds))

    if reason == "error":
        notices.append(f"Ошибка Ollama: {error_text}")
        kinds.append("error")
    elif reason == "empty":
        notices.append("Модель не вернула текст.")
        kinds.append("warn")

    if plan.mode == "retry_replace":
        notices.append("Предыдущие вопрос и ответ сохранены.")
        kinds.append("hint")
    return TurnEffect(persist=False, notices=tuple(notices), notice_kinds=tuple(kinds))


def apply_turn_success(
    plan: TurnPlan,
    state: SessionState,
    response: str,
    response_stats: StatsRecord | None,
) -> TurnEffect:
    """Commit a successful model reply to session state."""
    if plan.mode in ("new", "retry_cancelled"):
        state.append_user_message(
            plan.user_prompt,
            allow_antigravity=plan.allow_antigravity,
        )
    state.append_assistant_reply(
        response,
        response_stats,
        replace_last=(plan.mode == "retry_replace"),
    )
    return TurnEffect(persist=True)

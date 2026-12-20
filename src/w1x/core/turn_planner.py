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
    """Post-turn persistence and notification effect."""

    persist: bool
    notices: tuple[str, ...] = ()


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
    persist = plan.mode == "new"

    notices: list[str] = []
    if reason == "interrupt":
        if plan.mode == "retry_replace":
            notices.append("[yellow]Генерация остановлена. Предыдущие вопрос и ответ сохранены.[/yellow]")
        elif plan.mode == "retry_unanswered":
            notices.append("[yellow]Генерация остановлена. Сохранённый вопрос остался в истории.[/yellow]")
        elif plan.mode == "retry_cancelled":
            notices.append(
                "[yellow]Генерация остановлена. Исходный вопрос сохранён — "
                "можешь нажать [cyan]Ctrl+S[/cyan] или повторить `/retry`.[/yellow]"
            )
        else:
            notices.append("[yellow]Генерация остановлена. Запрос удалён из памяти модели (будто не писали).[/yellow]")
            notices.append("[dim]💡 Нажми [cyan]Ctrl+S[/cyan], чтобы вернуть отменённый запрос в строку ввода.[/dim]")
        return TurnEffect(persist=persist, notices=tuple(notices))

    if reason == "error":
        notices.append(f"\n[bold red]Ошибка Ollama:[/bold red] {error_text}")
    elif reason == "empty":
        notices.append("[yellow]Модель не вернула текст.[/yellow]")

    if plan.mode == "retry_replace":
        notices.append("[dim]Предыдущие вопрос и ответ сохранены.[/dim]")
    return TurnEffect(persist=persist, notices=tuple(notices))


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

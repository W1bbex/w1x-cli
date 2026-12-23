"""Terminal UI adapters implementing core engine presenter and tool UI callbacks."""
from __future__ import annotations

import logging
import re
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from typing import Any
from urllib.parse import urlparse

from prompt_toolkit.formatted_text import HTML
from rich.markup import escape as escape_markup
from rich.panel import Panel
from rich.syntax import Syntax
from rich.tree import Tree

from ..tools.antigravity import (
    AgyResult,
    agy_cancellation_scope,
    recent_context_for_agy,
    run_agy_task,
)
from ..types import ChatMessage
from .prompts import secondary_session
from .terminal import (
    console,
    live_response_stream,
    render_assistant_header,
    render_message,
    render_passthrough_reply,
    render_shortcut_reply,
    run_with_spinner,
)

_logger = logging.getLogger("w1x")


def confirm_python_execution(code: str, purpose: str, inputs: str) -> bool:
    """Display Python code to the user and require explicit y/yes confirmation."""
    console.print()
    render_message("Зачем нужен Python ›", role="assistant_label")
    render_message(purpose[:600], role="assistant")
    if inputs is not None and str(inputs) != "":
        formatted_inputs = ", ".join(repr(line) for line in (str(inputs).splitlines() or [""]))
        render_message(f"Входные данные для input() › {formatted_inputs}", role="assistant_label")
    console.print()
    console.print(
        Panel(
            Syntax(code, "python", theme="monokai", word_wrap=True, padding=0),
            title="Python просит разрешение на запуск",
            border_style="yellow",
        )
    )
    console.print(
        "[yellow]Для подтверждения введите [bold]y[/bold] или [bold]да[/bold]. "
        "Нажатие Enter или любой другой ввод отклонит запуск.[/yellow]"
    )
    try:
        confirmation = secondary_session.prompt(
            HTML("<b><ansiyellow>Разрешить запуск кода? [y/N] › </ansiyellow></b>"),
            multiline=False,
        ).strip().lower()
    except (KeyboardInterrupt, EOFError):
        return False
    return confirmation in {"y", "yes", "д", "да"}


def render_search_tree(query: str, results: Sequence[Mapping[str, object]]) -> None:
    """Render web search results as a Rich tree in the terminal."""
    try:
        tree = Tree(f"[bold cyan]🔍 Поиск в интернете:[/bold cyan] [white]{escape_markup(query)}[/white]")
        for item in results:
            url = str(item.get("href") or item.get("url") or "").strip()
            domain = urlparse(url).netloc.removeprefix("www.") or url
            title = str(item.get("title") or domain).strip()
            snippet = " ".join(str(item.get("body") or "").split()).strip()
            if len(snippet) > 130:
                snippet = snippet[:130] + "…"
            branch = tree.add(
                f"[bold green]🌐 {escape_markup(domain)}[/bold green] — [dim]{escape_markup(title)}[/dim]"
            )
            if snippet:
                branch.add(f"[dim italic]«{escape_markup(snippet)}»[/dim italic]")
        console.print()
        console.print(tree)
        console.print()
    except Exception as exc:
        _logger.debug("Search tree render skipped: %s", exc)


def run_agy_for_user(
    task: str,
    messages: Sequence[ChatMessage],
    *,
    include_context: bool = False,
) -> AgyResult:
    """Run an Antigravity escalation with terminal spinner and result rendering."""
    render_message("Передаю задачу старшей модели Antigravity", role="tool")
    ctx_payload = recent_context_for_agy(messages) if include_context else ""
    with agy_cancellation_scope() as (cancel_event, cancel_agy):
        result: AgyResult = run_with_spinner(
            "Antigravity думает...",
            lambda: (
                AgyResult(ok=False, error="Antigravity отменена пользователем.", cancelled=True)
                if cancel_event.is_set()
                else run_agy_task(task, ctx_payload)
            ),
            on_interrupt=cancel_agy,
        )
    if result.trimmed:
        render_message(
            "Передаётся усечённый запрос в Antigravity (превышен лимит длины).",
            role="notice",
        )
    if not result.ok:
        render_message(result.to_tool_text(), role="notice")
    else:
        render_message("Antigravity ›", role="assistant_label")
        render_message(result.text, role="assistant")
    return result


class TerminalEnginePresenter:
    """EnginePresenter implementation backed by the Rich terminal renderer."""

    def notice(self, text: str) -> None:
        render_message(text, role="notice")

    def assistant_header(self) -> None:
        render_assistant_header()

    def tool_label(self, label: str) -> None:
        console.print()
        render_message(label, role="tool")

    def assistant_label(self, label: str) -> None:
        render_message(label, role="assistant_label")

    def assistant_message(self, text: str) -> None:
        render_message(text, role="assistant")

    def shortcut_reply(self, answer: str, *, tool_label: str | None = None) -> None:
        render_shortcut_reply(answer, tool_label=tool_label)

    def passthrough_reply(self, answer: str, *, label: str = "Ответ ›") -> None:
        render_passthrough_reply(answer, label=label)

    def response_stream(self) -> AbstractContextManager[Callable[[str, str], None]]:
        return live_response_stream()

    def run_with_spinner(
        self,
        label: str,
        action: Callable[[], Any],
        *,
        on_interrupt: Callable[[], None] | None = None,
    ) -> Any:
        return run_with_spinner(label, action, on_interrupt=on_interrupt)

    def confirm_python(self, code: str, purpose: str, inputs: str) -> bool:
        return confirm_python_execution(code, purpose, inputs)

    def show_search_results(self, query: str, results: Sequence[Mapping[str, object]]) -> None:
        render_search_tree(query, results)


def render_model_list_error(error: Exception) -> None:
    """Render an Ollama model listing error panel or concise message."""
    err_str = str(error).lower()
    if any(w in err_str for w in ("connection", "connect", "refused")) or re.search(r"\b(?:111|10061)\b", err_str):
        console.print(
            Panel(
                "[bold red]❌ Не удалось подключиться к серверу Ollama.[/bold red]\n\n"
                "• Убедитесь, что [bold green]Ollama[/bold green] запущена в Windows (значок в трее рядом с часами).\n"
                "• Если Ollama ещё не установлена — скачайте её с официального сайта: [bold cyan]https://ollama.com[/bold cyan]",
                title="[bold]Сервер Ollama недоступен[/bold]",
                border_style="red",
                padding=(1, 2),
            )
        )
    else:
        console.print(f"[red]Не удалось получить список моделей: {escape_markup(str(error))}[/red]")


def render_reset_outcome(
    unloaded: list[str],
    error: Exception | None,
    has_pending: bool,
) -> None:
    """Render the outcome of unloading active Ollama models from VRAM."""
    if unloaded:
        safe_names = ", ".join(escape_markup(name) for name in unloaded)
        console.print(f"[green]✓ Модели выгружены из VRAM:[/green] {safe_names}")
    if error is not None:
        console.print(f"[yellow]Не удалось связаться с Ollama для выгрузки VRAM: {escape_markup(str(error))}[/yellow]")
    elif not unloaded and has_pending:
        console.print("[dim]Отменяю фоновый прогрев модели — выгрузка завершится автоматически.[/dim]")
    elif not unloaded:
        console.print("[dim]Активных моделей в VRAM не найдено.[/dim]")

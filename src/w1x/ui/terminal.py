"""Terminal UI, Rich themes, Markdown rendering, and wait spinners."""
from __future__ import annotations

import logging
import os
import shutil
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any, TypeVar, cast

from rich.console import Console, ConsoleOptions, Group, RenderableType, RenderResult
from rich.live import Live
from rich.markdown import CodeBlock, Markdown
from rich.markup import escape as escape_markup
from rich.panel import Panel
from rich.syntax import Syntax
from rich.text import Text
from rich.theme import Theme

from ..config import SPINNER, SPINNER_DELAY, supports_ansi_from_env
from ..core.stats import format_duration
from ..types import StatsRecord

_T = TypeVar("_T")
_logger = logging.getLogger("w1x")


def configure_utf8_console() -> None:
    """Enable UTF-8 and Virtual Terminal Processing on Windows consoles."""
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            ctypes_mod: Any = ctypes
            kernel32 = ctypes_mod.windll.kernel32
            kernel32.SetConsoleCP.argtypes = [wintypes.UINT]
            kernel32.SetConsoleCP.restype = wintypes.BOOL
            kernel32.SetConsoleOutputCP.argtypes = [wintypes.UINT]
            kernel32.SetConsoleOutputCP.restype = wintypes.BOOL
            kernel32.GetStdHandle.argtypes = [wintypes.DWORD]
            kernel32.GetStdHandle.restype = wintypes.HANDLE
            kernel32.GetConsoleMode.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
            kernel32.GetConsoleMode.restype = wintypes.BOOL
            kernel32.SetConsoleMode.argtypes = [wintypes.HANDLE, wintypes.DWORD]
            kernel32.SetConsoleMode.restype = wintypes.BOOL

            kernel32.SetConsoleCP(65001)
            kernel32.SetConsoleOutputCP(65001)
            invalid_handle = ctypes.c_void_p(-1).value
            for handle_id in (-11, -12):
                handle = kernel32.GetStdHandle(wintypes.DWORD(handle_id))
                if not handle or handle == invalid_handle:
                    continue
                mode = wintypes.DWORD(0)
                if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
                    mode.value |= 0x0004 | 0x0001
                    kernel32.SetConsoleMode(handle, mode)
        except (OSError, AttributeError) as exc:
            _logger.debug("Windows UTF-8 console setup skipped: %s", exc)

    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError, AttributeError) as exc:
                _logger.debug("Stream UTF-8 reconfigure skipped: %s", exc)


CHAT_THEME = Theme(
    {
        "markdown.bold": "bold bright_white",
        "markdown.code": "bold bright_cyan on grey11",
        "markdown.item.bullet": "bright_cyan",
        "markdown.link": "underline bright_blue",
        "markdown.h1": "bold bright_cyan",
        "markdown.h2": "bold cyan",
        "markdown.h3": "bold cyan",
    }
)
console = Console(theme=CHAT_THEME)


class CopyableCodeBlock(CodeBlock):
    """Markdown code block without decorative padding that breaks copying."""

    def __rich_console__(
        self,
        console_: Console,
        options: ConsoleOptions,
    ) -> RenderResult:
        code = str(self.text).rstrip()
        yield Syntax(
            code,
            self.lexer_name,
            theme=self.theme,
            word_wrap=True,
            padding=0,
        )


class ChatMarkdown(Markdown):
    elements = Markdown.elements.copy()
    elements["fence"] = CopyableCodeBlock
    elements["code_block"] = CopyableCodeBlock


def _stream_preview(text: str | None, role: str) -> Text:
    flattened = " ".join((text or "").split())
    preview = flattened[-48:] if flattened else "…"
    label = "Размышляет › " if role == "thinking" else "Печатает › "
    style = "dim" if role == "thinking" else "cyan"
    return Text(f"{label}{preview}", style=style, overflow="ellipsis", no_wrap=True)


def render_message(
    text: object,
    role: str = "assistant",
    *,
    streaming: bool = False,
    live: Live | None = None,
) -> None:
    """Unified output helper for assistant, thinking, and tool messages."""
    text = "" if text is None else str(text)

    if streaming:
        preview_renderable = _stream_preview(text, role)
        if live is not None:
            live.update(preview_renderable, refresh=True)
        else:
            console.print(preview_renderable)
        return

    renderable: RenderableType
    if role == "assistant":
        renderable = ChatMarkdown(text)
    elif role == "thinking":
        renderable = Panel(
            ChatMarkdown(text),
            title="Размышление",
            border_style="bright_black",
            padding=(0, 1),
        )
    elif role == "tool":
        tool_text = Text()
        tool_text.append("Инструмент › ", style="bold magenta")
        tool_text.append(text)
        renderable = tool_text
    elif role == "assistant_label":
        renderable = Text(text, style="bold cyan")
    elif role == "notice":
        renderable = Text(text, style="yellow")
    else:
        renderable = Text(text)

    console.print(renderable)


def build_live_renderable(thinking: str, answer: str) -> RenderableType | None:
    """Build the Rich renderable for live streaming output."""
    renderables: list[RenderableType] = []
    if thinking:
        renderables.append(
            Panel(
                ChatMarkdown(thinking),
                title="Размышление",
                border_style="bright_black",
                padding=(0, 1),
            )
        )
    if answer:
        renderables.append(ChatMarkdown(answer))
    if len(renderables) == 1:
        return renderables[0]
    if len(renderables) > 1:
        return Group(*renderables)
    return None


@contextmanager
def live_response_stream() -> Iterator[Callable[[str, str], None]]:
    """Open a throttled Rich Live session with clean rollback on interruption."""
    is_tty = bool(getattr(console, "is_terminal", False))
    state: dict[str, Any] = {"renderable": None, "last_draw": 0.0}
    with Live(console=console, auto_refresh=False, transient=True) as live:
        def _update(thinking: str, answer: str) -> None:
            renderable = build_live_renderable(thinking, answer)
            if renderable is None:
                return
            state["renderable"] = renderable
            if not is_tty:
                return
            now = time.monotonic()
            if (now - state["last_draw"]) >= 0.06:
                live.update(renderable, refresh=True)
                state["last_draw"] = now

        try:
            yield _update
        except BaseException:
            if is_tty:
                live.update(Text(""), refresh=True)
            raise
    if state["renderable"] is not None:
        console.print(state["renderable"])


def render_assistant_header() -> None:
    """Render the header for a new assistant reply."""
    console.print()
    render_message("ИИ ›", role="assistant_label")


def render_shortcut_reply(answer: str, *, tool_label: str | None = None) -> None:
    """Render an instant shortcut reply with an optional tool label."""
    render_assistant_header()
    if tool_label is not None:
        console.print()
        render_message(tool_label, role="tool")
        render_message("Ответ ›", role="assistant_label")
    render_message(answer, role="assistant")


def render_passthrough_reply(answer: str, *, label: str) -> None:
    """Render a direct tool reply without invoking the LLM again."""
    console.print()
    render_message(label, role="assistant_label")
    render_message(answer, role="assistant")


def uses_modern_windows_terminal() -> bool:
    if os.name != "nt":
        return True
    return supports_ansi_from_env()


def show_terminal_emoji_hint() -> None:
    if not uses_modern_windows_terminal():
        render_message(
            "Для корректного отображения emoji рекомендуется Windows Terminal.",
            role="notice",
        )


def _write_spinner_stdout(chunk: str) -> None:
    stream = sys.stdout
    if stream is None:
        return
    try:
        stream.write(chunk)
        stream.flush()
    except OSError:
        pass


def _invoke_interrupt_handler(on_interrupt: Callable[[], Any] | None) -> None:
    if not callable(on_interrupt):
        return
    try:
        on_interrupt()
    except Exception as err:
        _logger.debug("Spinner interrupt handler failed: %s", err)


def _spin_loop(finished: threading.Event, display_text: str) -> None:
    frame = 0
    while not finished.is_set():
        symbol = SPINNER[frame % len(SPINNER)]
        _write_spinner_stdout(f"\r{symbol} {display_text}")
        frame += 1
        time.sleep(0)
        if finished.wait(SPINNER_DELAY):
            break


def run_with_spinner(
    text: str,
    function: Callable[[], _T],
    on_interrupt: Callable[[], Any] | None = None,
) -> _T:
    finished = threading.Event()
    result: dict[str, Any] = {"value": None, "error": None}
    terminal_width = shutil.get_terminal_size(fallback=(80, 24)).columns
    max_text_width = max(12, terminal_width - 4)
    display_text = text if len(text) <= max_text_width else text[: max_text_width - 1] + "…"

    def worker() -> None:
        try:
            result["value"] = function()
        except BaseException as error:
            result["error"] = error
        finally:
            finished.set()

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    interrupted = False
    try:
        _spin_loop(finished, display_text)
    except KeyboardInterrupt:
        interrupted = True
        _invoke_interrupt_handler(on_interrupt)
        raise
    finally:
        _write_spinner_stdout("\r" + " " * (len(display_text) + 4) + "\r")
        if not interrupted or on_interrupt is not None:
            thread.join(timeout=2.0)

    if result["error"] is not None:
        raise result["error"]
    return cast(_T, result["value"])


def print_stats(stats: StatsRecord | None, *, console_obj: Any | None = None) -> None:
    """Print token and latency telemetry for the last reply."""
    if stats is None:
        return
    out = console if console_obj is None else console_obj

    if stats.get("source") == "direct_tool":
        duration = format_duration(stats.get("total_duration"))
        tool_label = escape_markup(str(stats.get("tool_name") or "инструмент"))
        out.print(f"[dim]Ответ: {tool_label}  •  время: {duration}[/dim]")
        return

    duration = format_duration(stats.get("total_duration"))
    eval_time = format_duration(stats.get("eval_duration"))
    prompt_tokens = stats.get("prompt_tokens") or 0
    output_tokens = stats.get("output_tokens") or 0
    speed = stats.get("speed") or 0.0
    out.print(
        f"[dim]Токены: {prompt_tokens} ввод + {output_tokens} ответ  •  "
        f"скорость: {speed:.1f} т/с  •  время: {duration} (генерация {eval_time})[/dim]"
    )

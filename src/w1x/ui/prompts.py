"""prompt_toolkit sessions, key bindings, suggestions, and user input."""
from __future__ import annotations

import io
import logging
import os
import sys
from collections.abc import Callable, Iterable
from typing import Any, cast

from prompt_toolkit import PromptSession
from prompt_toolkit.auto_suggest import AutoSuggest, Suggestion
from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.formatted_text import HTML, to_plain_text
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.input.ansi_escape_sequences import ANSI_SEQUENCES
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.key_binding.key_processor import KeyPress
from prompt_toolkit.keys import Keys
from prompt_toolkit.selection import SelectionType

from ..config import COMMAND_HINTS
from ..types import ChatMessage
from .clipboard import copy_to_clipboard, read_clipboard_text
from .paste_detector import PasteBurstDetector

_logger = logging.getLogger("w1x")


class _PromptRuntimeState:
    """Mutable owner for prompt sessions, bindings, and paste detection state."""

    def __init__(self) -> None:
        self.bound_session_state: Any | None = None
        self.undo_persist_callback: Callable[[str, list[ChatMessage]], Any] | None = None
        self.win32_patch_installed = False
        self.paste_detector = PasteBurstDetector()
        self.session: PromptSession[str] | None = None
        self.secondary_session: PromptSession[str] | None = None

    def reset(self) -> None:
        self.bound_session_state = None
        self.undo_persist_callback = None
        self.paste_detector.reset()
        self.session = None
        self.secondary_session = None


_PROMPT_STATE = _PromptRuntimeState()


def reset_prompt_state() -> None:
    """Reset cached prompt sessions, session binding, and paste detector timer."""
    _PROMPT_STATE.reset()


def reset_paste_burst_state() -> None:
    """Reset the monotonic timestamp used for multiline paste burst detection."""
    _PROMPT_STATE.paste_detector.reset()


def bind_session_state(
    state: Any | None,
    *,
    persist_fn: Callable[[str, list[ChatMessage]], Any] | None = None,
) -> None:
    """Bind active session state (and optional persist callback) for Ctrl+S."""
    _PROMPT_STATE.bound_session_state = state
    if persist_fn is not None or state is None:
        _PROMPT_STATE.undo_persist_callback = persist_fn


def get_session_binding() -> tuple[Any | None, Callable[[str, list[ChatMessage]], Any] | None]:
    """Return the current bound session state and persist callback."""
    return _PROMPT_STATE.bound_session_state, _PROMPT_STATE.undo_persist_callback


def restore_session_binding(
    binding: tuple[Any | None, Callable[[str, list[ChatMessage]], Any] | None],
) -> None:
    """Restore a previously saved session state binding and callback."""
    _PROMPT_STATE.bound_session_state, _PROMPT_STATE.undo_persist_callback = binding


ANSI_SEQUENCES["\x1b[13;2u"] = Keys.ControlJ
ANSI_SEQUENCES["\x1b[13;5u"] = Keys.ControlJ
ANSI_SEQUENCES["\x1b[27;2;13~"] = Keys.ControlJ
ANSI_SEQUENCES["\x1b[27;5;13~"] = Keys.ControlJ
ANSI_SEQUENCES["\x1b[3;5~"] = Keys.ControlDelete

def install_win32_key_bindings() -> None:
    """Idempotently install Ctrl+Backspace and Shift+Enter fixes on Windows."""
    if os.name != "nt" or _PROMPT_STATE.win32_patch_installed:
        return
    try:
        import prompt_toolkit.input.win32 as win32_input

        win32_mod: Any = win32_input
        console_input_reader = win32_mod.ConsoleInputReader
        original_event_to_key_presses = console_input_reader._event_to_key_presses

        def _event_to_key_presses_with_ctrl_backspace(
            self: Any, event: Any
        ) -> list[KeyPress]:
            if not getattr(event, "KeyDown", getattr(event, "bKeyDown", True)):
                return []
            ctrl_pressed = event.ControlKeyState & (
                self.LEFT_CTRL_PRESSED | self.RIGHT_CTRL_PRESSED
            )
            shift_pressed = bool(event.ControlKeyState & self.SHIFT_PRESSED)
            if event.VirtualKeyCode == 8 and ctrl_pressed:
                return [KeyPress(Keys.ControlW, "")]
            if event.VirtualKeyCode == 13 and shift_pressed:
                return [KeyPress(Keys.ControlJ, "\n")]
            return cast(list[KeyPress], original_event_to_key_presses(self, event))

        cast(Any, console_input_reader)._event_to_key_presses = _event_to_key_presses_with_ctrl_backspace
        _PROMPT_STATE.win32_patch_installed = True
    except Exception as err:
        _logger.debug("Failed to install Win32 key bindings: %s", err)


def _windows_shift_is_pressed() -> bool:
    """Check Shift key state directly via the Win32 API."""
    if os.name != "nt":
        return False
    try:
        import ctypes
        from ctypes import wintypes

        ctypes_mod: Any = ctypes
        get_key_state = ctypes_mod.windll.user32.GetAsyncKeyState
        get_key_state.argtypes = [ctypes.c_int]
        get_key_state.restype = wintypes.SHORT
        return bool(get_key_state(0x10) & 0x8000)
    except Exception:
        return False


def _windows_ctrl_is_pressed() -> bool:
    """Check Ctrl key state directly via the Win32 API."""
    if os.name != "nt":
        return False
    try:
        import ctypes
        from ctypes import wintypes

        ctypes_mod: Any = ctypes
        get_key_state = ctypes_mod.windll.user32.GetAsyncKeyState
        get_key_state.argtypes = [ctypes.c_int]
        get_key_state.restype = wintypes.SHORT
        return bool(get_key_state(0x11) & 0x8000)
    except Exception:
        return False


bindings = KeyBindings()


def _is_multiline_paste_event(event: Any) -> bool:
    return _PROMPT_STATE.paste_detector.is_multiline_paste(event)


@bindings.add("enter")
def submit_message(event: Any) -> None:
    """Handle Enter: accept suggestion, insert newline on Shift/paste, or submit."""
    buffer = event.current_buffer
    completion_state = buffer.complete_state
    if completion_state is not None and completion_state.current_completion:
        buffer.apply_completion(completion_state.current_completion)
        return
    raw_typed = buffer.document.text_before_cursor.strip().casefold()
    is_exact_command = raw_typed in {cmd.casefold() for cmd in COMMAND_HINTS}
    if not is_exact_command and buffer.suggestion is not None and buffer.suggestion.text:
        buffer.insert_text(buffer.suggestion.text)
        return

    if _windows_shift_is_pressed():
        buffer.insert_text("\n")
        return

    if _is_multiline_paste_event(event):
        buffer.insert_text("\n")
        return

    buffer.validate_and_handle()


@bindings.add(Keys.BracketedPaste)
def bracketed_paste_handler(event: Any) -> None:
    text = event.data.replace("\r\n", "\n").replace("\r", "\n")
    event.current_buffer.insert_text(text)


@bindings.add("c-j")
def insert_line_ctrl_j(event: Any) -> None:
    event.current_buffer.insert_text("\n")


@bindings.add("escape", "c-j")
def insert_line_ctrl_enter(event: Any) -> None:
    event.current_buffer.insert_text("\n")


@bindings.add("escape", "enter")
def insert_line_alt_enter(event: Any) -> None:
    event.current_buffer.insert_text("\n")


@bindings.add("c-q")
def exit_app_ctrl_q(event: Any) -> None:
    event.app.exit(result="/exit")


@bindings.add("c-s")
def undo_and_restore_prompt(event: Any) -> None:
    session_state = _PROMPT_STATE.bound_session_state
    if session_state is None:
        return
    cancelled_prompt = session_state.pop_cancelled_prompt()
    if cancelled_prompt:
        buffer = event.app.current_buffer
        buffer.text = cancelled_prompt
        buffer.cursor_position = len(buffer.text)
        return

    state_messages: list[ChatMessage] = session_state.messages
    if state_messages and state_messages[-1].get("role") == "user":
        last_user_prompt = state_messages[-1].get("content", "")
    elif (
        len(state_messages) >= 2
        and state_messages[-1].get("role") == "assistant"
        and state_messages[-2].get("role") == "user"
    ):
        last_user_prompt = state_messages[-2].get("content", "")
    else:
        return
    if session_state.undo_turn():
        persist_cb = _PROMPT_STATE.undo_persist_callback
        if callable(persist_cb) and getattr(
            session_state, "chat_loaded_ok", True
        ):
            saved = persist_cb(session_state.system_prompt, session_state.messages)
            saved_ok = saved.saved if hasattr(saved, "saved") else (saved is not False)
            session_state.last_persist_error = not saved_ok
        if last_user_prompt:
            buffer = event.app.current_buffer
            buffer.text = last_user_prompt
            buffer.cursor_position = len(buffer.text)


@bindings.add("c-delete")
def delete_word_right(event: Any) -> None:
    buffer = event.app.current_buffer
    if buffer.selection_state is not None:
        buffer.cut_selection()
        return

    position = buffer.document.find_next_word_ending(
        include_current_position=True
    )
    count = (
        len(buffer.document.text_after_cursor)
        if position is None
        else position
    )
    buffer.delete(count=count)


@bindings.add("c-a")
def select_all_input(event: Any) -> None:
    buffer = event.app.current_buffer
    if not buffer.text:
        return

    buffer.cursor_position = 0
    buffer.start_selection(selection_type=SelectionType.CHARACTERS)
    buffer.cursor_position = len(buffer.text)


@bindings.add("c-x")
def cut_selection_to_clipboard(event: Any) -> None:
    """Handle Ctrl+X: cut selection (or full buffer) to the clipboard."""
    buffer = event.app.current_buffer
    if buffer.selection_state is not None:
        doc = buffer.document
        selected_chunks = [
            doc.text[start:end]
            for start, end in doc.selection_ranges()
        ]
        selected_text = "\n".join(selected_chunks)
        if selected_text:
            try:
                copy_to_clipboard(selected_text)
            except Exception:
                event.app.output.bell()
                return
            buffer.cut_selection()
    elif buffer.text:
        text_to_cut = buffer.text
        try:
            copy_to_clipboard(text_to_cut)
        except Exception:
            event.app.output.bell()
            return
        buffer.text = ""
        buffer.cursor_position = 0


@bindings.add("c-c")
def copy_selection_or_abort(event: Any) -> None:
    """Handle Ctrl+C: copy selection to clipboard if active, else abort."""
    buffer = event.app.current_buffer
    if buffer.selection_state is not None:
        data = buffer.copy_selection()
        if data and data.text:
            try:
                copy_to_clipboard(data.text)
            except Exception:
                event.app.output.bell()
        buffer.exit_selection()
    else:
        event.app.exit(exception=KeyboardInterrupt, style="class:aborting")


@bindings.add("c-v", eager=True)
def paste_clipboard(event: Any) -> None:
    text = read_clipboard_text()
    if not text:
        event.app.output.bell()
        return

    event.app.current_buffer.insert_text(
        text.replace("\r\n", "\n").replace("\r", "\n")
    )


@bindings.add("delete")
def delete_or_clear_selection(event: Any) -> None:
    buffer = event.app.current_buffer
    if buffer.selection_state is not None:
        buffer.cut_selection()
    else:
        buffer.delete(count=1)


def _delete_word_left(buffer: Any) -> None:
    position = buffer.document.find_start_of_previous_word()
    count = (
        len(buffer.document.text_before_cursor)
        if position is None
        else -position
    )
    if count > 0:
        buffer.delete_before_cursor(count=count)


@bindings.add("c-h")
def backspace_or_clear_selection(event: Any) -> None:
    buffer = event.app.current_buffer
    if buffer.selection_state is not None:
        buffer.cut_selection()
    elif _windows_ctrl_is_pressed():
        _delete_word_left(buffer)
    else:
        buffer.delete_before_cursor(count=1)


@bindings.add("c-w")
def delete_word_left(event: Any) -> None:
    buffer = event.app.current_buffer
    if buffer.selection_state is not None:
        buffer.cut_selection()
        return
    _delete_word_left(buffer)


class SlashCommandCompleter(Completer):
    def get_completions(
        self, document: Any, complete_event: Any
    ) -> Iterable[Completion]:
        typed = document.text_before_cursor
        if not typed.startswith("/") or any(char.isspace() for char in typed):
            return

        normalized = typed.casefold()
        for command, description in COMMAND_HINTS.items():
            if command.casefold().startswith(normalized):
                yield Completion(
                    command,
                    start_position=-len(typed),
                    display=command,
                    display_meta=description,
                )


class SlashCommandAutoSuggest(AutoSuggest):
    def get_suggestion(self, buffer: Any, document: Any) -> Suggestion | None:
        typed = document.text_before_cursor
        if not typed.startswith("/") or any(char.isspace() for char in typed):
            return None

        normalized = typed.casefold()
        if normalized in {command.casefold() for command in COMMAND_HINTS}:
            return None

        matches = [
            command
            for command in COMMAND_HINTS
            if command.casefold().startswith(normalized)
            and len(command) > len(typed)
        ]
        if not matches:
            return None

        command = matches[0]
        return Suggestion(command[len(typed):])


def _create_prompt_session(*, with_repl_bindings: bool) -> PromptSession[str] | None:
    try:
        if not sys.stdin or not sys.stdin.isatty():
            return None
    except (io.UnsupportedOperation, OSError, ValueError):
        return None
    kwargs: dict[str, Any] = {
        "key_bindings": bindings,
        "history": InMemoryHistory(),
        "completer": SlashCommandCompleter(),
        "complete_while_typing": True,
        "auto_suggest": SlashCommandAutoSuggest(),
    } if with_repl_bindings else {"history": None}
    try:
        return PromptSession(**kwargs)
    except (io.UnsupportedOperation, OSError, ValueError):
        return None
    except Exception as exc:
        if type(exc).__name__ != "NoConsoleScreenBufferError":
            raise
        return None


def get_session() -> PromptSession[str] | None:
    """Lazily initialize PromptSession, guarding non-interactive pipes."""
    if _PROMPT_STATE.session is None:
        _PROMPT_STATE.session = _create_prompt_session(with_repl_bindings=True)
    return _PROMPT_STATE.session


def get_secondary_session() -> PromptSession[str] | None:
    """Isolated PromptSession for menus/confirmations without chat bindings."""
    if _PROMPT_STATE.secondary_session is None:
        _PROMPT_STATE.secondary_session = _create_prompt_session(with_repl_bindings=False)
    return _PROMPT_STATE.secondary_session


def _format_prompt_for_input(prompt_arg: Any) -> str:
    if not prompt_arg:
        return ""
    try:
        return to_plain_text(prompt_arg)
    except Exception:
        return str(prompt_arg)


class _SessionProxy:
    def __init__(self, factory: Callable[[], PromptSession[str] | None]) -> None:
        self._factory = factory

    def __getattr__(self, name: str) -> Any:
        s = self._factory()
        if s is None:
            raise RuntimeError("PromptSession недоступен в этом окружении.")
        return getattr(s, name)

    def prompt(self, *args: Any, **kwargs: Any) -> str:
        s = self._factory()
        if s is not None:
            try:
                return s.prompt(*args, **kwargs)
            except (io.UnsupportedOperation, ValueError, OSError):
                pass
            except Exception as exc:
                if type(exc).__name__ != "NoConsoleScreenBufferError":
                    raise
        prompt_text = _format_prompt_for_input(args[0]) if args else ""
        return input(prompt_text)


session = _SessionProxy(get_session)
secondary_session = _SessionProxy(get_secondary_session)


def read_input() -> str:
    return session.prompt(
        HTML("<b><ansigreen>Ты › </ansigreen></b>"),
        multiline=True,
        prompt_continuation=lambda width, line_number, wrap_count: HTML("<ansibrightblack>... │ </ansibrightblack>"),
    )

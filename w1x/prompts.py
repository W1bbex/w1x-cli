"""Управление prompt_toolkit-сессиями, горячими клавишами, подсказками и вводом пользователя."""
import io
import os
import sys
import time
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

from .clipboard import copy_to_clipboard, read_clipboard_text
from .config import ACTIVE_SESSION_DATA, COMMAND_HINTS
from .types import ChatMessage

_undo_persist_callback: Callable[[str, list[ChatMessage]], Any] | None = None


def set_undo_persist_callback(
    callback: Callable[[str, list[ChatMessage]], Any] | None,
) -> None:
    """Зарегистрировать функцию сохранения чата для горячей клавиши Ctrl+S."""
    global _undo_persist_callback
    _undo_persist_callback = callback


ANSI_SEQUENCES["\x1b[13;2u"] = Keys.ControlJ
ANSI_SEQUENCES["\x1b[13;5u"] = Keys.ControlJ
ANSI_SEQUENCES["\x1b[27;2;13~"] = Keys.ControlJ
ANSI_SEQUENCES["\x1b[27;5;13~"] = Keys.ControlJ
ANSI_SEQUENCES["\x1b[3;5~"] = Keys.ControlDelete

if os.name == "nt":
    try:
        import prompt_toolkit.input.win32 as win32_input

        win32_mod: Any = win32_input
        ConsoleInputReader = win32_mod.ConsoleInputReader
        _original_event_to_key_presses = ConsoleInputReader._event_to_key_presses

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
            return cast(list[KeyPress], _original_event_to_key_presses(self, event))

        cast(Any, ConsoleInputReader)._event_to_key_presses = (
            _event_to_key_presses_with_ctrl_backspace
        )
    except Exception:
        pass


def _windows_shift_is_pressed() -> bool:
    """Проверить зажатие Shift напрямую через Win32 API."""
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
    """Проверить Ctrl напрямую через Win32 API."""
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
_last_paste_burst_time = 0.0


def _is_multiline_paste_event(event: Any) -> bool:
    global _last_paste_burst_time
    now = time.monotonic()

    key_processor = getattr(event.app, "key_processor", None)
    if key_processor and getattr(key_processor, "input_queue", None):
        if any(
            (isinstance(k.key, str) and ("\n" in k.key or "\r" in k.key))
            or k.key in {Keys.ControlM, Keys.ControlJ, Keys.BracketedPaste}
            for k in key_processor.input_queue
        ):
            _last_paste_burst_time = now
            return True

    if (now - _last_paste_burst_time) < 0.08:
        return True

    if os.name == "nt":
        try:
            input_obj = getattr(event.app, "input", None)
            reader = getattr(input_obj, "console_input_reader", None)
            handle = getattr(reader, "handle", None)
            if handle:
                import ctypes
                from ctypes import wintypes

                class _KEY_EVENT_RECORD(ctypes.Structure):
                    class _UCHAR(ctypes.Union):
                        _fields_ = [
                            ("UnicodeChar", wintypes.WCHAR),
                            ("AsciiChar", ctypes.c_char),
                        ]

                    _fields_ = [
                        ("bKeyDown", wintypes.BOOL),
                        ("wRepeatCount", wintypes.WORD),
                        ("wVirtualKeyCode", wintypes.WORD),
                        ("wVirtualScanCode", wintypes.WORD),
                        ("uChar", _UCHAR),
                        ("dwControlKeyState", wintypes.DWORD),
                    ]

                class _INPUT_RECORD(ctypes.Structure):
                    class _EVENT(ctypes.Union):
                        _fields_ = [
                            ("KeyEvent", _KEY_EVENT_RECORD),
                            ("_pad", wintypes.DWORD * 4),
                        ]

                    _fields_ = [
                        ("EventType", wintypes.WORD),
                        ("Event", _EVENT),
                    ]

                ctypes_mod: Any = ctypes
                peek_console = ctypes_mod.windll.kernel32.PeekConsoleInputW
                peek_console.argtypes = [
                    wintypes.HANDLE,
                    ctypes.c_void_p,
                    wintypes.DWORD,
                    ctypes.POINTER(wintypes.DWORD),
                ]
                peek_console.restype = wintypes.BOOL
                buffer_size = 16
                records = (_INPUT_RECORD * buffer_size)()
                read_count = wintypes.DWORD(0)
                if peek_console(
                    handle, records, buffer_size, ctypes.byref(read_count)
                ):
                    printable_keydowns = 0
                    for idx in range(read_count.value):
                        rec = records[idx]
                        if rec.EventType == 1 and rec.Event.KeyEvent.bKeyDown:
                            ch = rec.Event.KeyEvent.uChar.UnicodeChar
                            if ch in ("\r", "\n"):
                                _last_paste_burst_time = now
                                return True
                            if ch and ch != "\x00":
                                printable_keydowns += 1
                    if printable_keydowns >= 2:
                        _last_paste_burst_time = now
                        return True
        except Exception:
            pass

    return False


@bindings.add("enter")
def submit_message(event: Any) -> None:
    """Enter выбирает подсказку, переносит строку при Shift/вставке либо отправляет."""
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
    session_state = ACTIVE_SESSION_DATA.get("session_state")
    if session_state is not None and hasattr(session_state, "pop_cancelled_prompt"):
        cancelled_prompt = session_state.pop_cancelled_prompt()
    else:
        cancelled_prompt = str(ACTIVE_SESSION_DATA.pop("cancelled_prompt", "") or "")
    if cancelled_prompt:
        buffer = event.app.current_buffer
        buffer.text = cancelled_prompt
        buffer.cursor_position = len(buffer.text)
        return

    if session_state is not None and hasattr(session_state, "undo_turn"):
        state_messages: list[ChatMessage] = session_state.messages
        last_user_prompt = ""
        if state_messages and state_messages[-1].get("role") == "user":
            last_user_prompt = state_messages[-1].get("content", "")
        elif (
            len(state_messages) >= 2
            and state_messages[-1].get("role") == "assistant"
            and state_messages[-2].get("role") == "user"
        ):
            last_user_prompt = state_messages[-2].get("content", "")
        if session_state.undo_turn():
            if callable(_undo_persist_callback) and getattr(
                session_state, "chat_loaded_ok", True
            ):
                saved = _undo_persist_callback(session_state.system_prompt, session_state.messages)
                if saved is False:
                    ACTIVE_SESSION_DATA["last_persist_error"] = True
            if last_user_prompt:
                buffer = event.app.current_buffer
                buffer.text = last_user_prompt
                buffer.cursor_position = len(buffer.text)
        return

    messages: list[ChatMessage] = ACTIVE_SESSION_DATA.get("messages", [])
    system_prompt = str(ACTIVE_SESSION_DATA.get("system_prompt", "") or "")
    last_user_prompt = ""
    removed = False

    if messages and messages[-1].get("role") == "user":
        last_user_prompt = messages.pop().get("content", "")
        removed = True
    elif (
        len(messages) >= 2
        and messages[-1].get("role") == "assistant"
        and messages[-2].get("role") == "user"
    ):
        messages.pop()
        last_user_prompt = messages.pop().get("content", "")
        removed = True

    if removed:
        if callable(_undo_persist_callback) and ACTIVE_SESSION_DATA.get(
            "chat_loaded_ok", True
        ):
            saved = _undo_persist_callback(system_prompt, messages)
            if saved is False:
                ACTIVE_SESSION_DATA["last_persist_error"] = True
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
    """Ctrl+X вырезает выделенный текст (или весь ввод) и копирует в буфер обмена."""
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
    """Ctrl+C при наличии выделения копирует текст в буфер, иначе прерывает."""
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


_session: PromptSession[str] | None = None
_secondary_session: PromptSession[str] | None = None


def _create_prompt_session(*, with_repl_bindings: bool) -> PromptSession[str] | None:
    try:
        if not sys.stdin or not sys.stdin.isatty():
            return None
    except Exception:
        return None
    kwargs: dict[str, Any] = (
        {
            "key_bindings": bindings,
            "history": InMemoryHistory(),
            "completer": SlashCommandCompleter(),
            "complete_while_typing": True,
            "auto_suggest": SlashCommandAutoSuggest(),
        }
        if with_repl_bindings
        else {"history": None}
    )
    try:
        return PromptSession(**kwargs)
    except Exception:
        return None


def get_session() -> PromptSession[str] | None:
    """Ленивая инициализация PromptSession с защитой от запуска в неинтерактивных пайпах."""
    global _session
    if _session is None:
        _session = _create_prompt_session(with_repl_bindings=True)
    return _session


def get_secondary_session() -> PromptSession[str] | None:
    """Изолированный PromptSession для меню/подтверждений без Ctrl+S/Ctrl+Q и автодополнения чата."""
    global _secondary_session
    if _secondary_session is None:
        _secondary_session = _create_prompt_session(with_repl_bindings=False)
    return _secondary_session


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
                return cast(str, s.prompt(*args, **kwargs))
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
        prompt_continuation=lambda width, line_number, wrap_count: HTML(
            "<ansibrightblack>... │ </ansibrightblack>"
        ),
    )

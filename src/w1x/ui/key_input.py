"""Cross-platform non-blocking key polling and terminal mode control."""
from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from typing import Any


class _UnixTerminalState:
    """Tracks re-entrant Unix raw terminal depth and saved termios attributes."""

    def __init__(self) -> None:
        self.raw_depth = 0
        self.saved_attrs: Any = None

    def reset(self) -> None:
        self.raw_depth = 0
        self.saved_attrs = None


_UNIX_STATE = _UnixTerminalState()


def reset_terminal_state() -> None:
    """Reset tracked Unix terminal mode state."""
    _UNIX_STATE.reset()


def _stdin_is_tty() -> bool:
    try:
        return bool(sys.stdin and sys.stdin.isatty())
    except (ValueError, OSError):
        return False


_WIN_EXT_KEY_MAP: dict[bytes, str] = {
    b"H": "UP",
    b"P": "DOWN",
    b"I": "PGUP",
    b"Q": "PGDN",
    b"G": "HOME",
    b"O": "END",
}
_CSI_KEY_MAP: dict[str, str] = {
    "A": "UP",
    "B": "DOWN",
    "H": "HOME",
    "F": "END",
    "5~": "PGUP",
    "6~": "PGDN",
    "1~": "HOME",
    "7~": "HOME",
    "4~": "END",
    "8~": "END",
}
_SS3_KEY_MAP: dict[str, str] = {"A": "UP", "B": "DOWN", "H": "HOME", "F": "END"}


def _poll_key_windows() -> str | None:
    import msvcrt

    msvcrt_mod: Any = msvcrt
    if not msvcrt_mod.kbhit():
        return None
    key = msvcrt_mod.getch()
    if key in (b"\x00", b"\xe0"):
        return _WIN_EXT_KEY_MAP.get(msvcrt_mod.getch())
    if key in (b"\r", b"\n"):
        return "ENTER"
    if key in (b"q", b"Q", b"\x1b", b"\x03", b"\x11"):
        return "EXIT"
    if key.isdigit():
        return str(key.decode("ascii", errors="ignore"))
    return None


def _read_unix_byte(fd: int, select_mod: Any, timeout: float = 0.02) -> bytes:
    rlist, _, _ = select_mod.select([fd], [], [], timeout)
    if not rlist:
        return b""
    return os.read(fd, 1)


def _termios_error_types(termios_mod: Any) -> tuple[type[BaseException], ...]:
    err = getattr(termios_mod, "error", None)
    if isinstance(err, type) and issubclass(err, BaseException):
        return (OSError, ValueError, err)
    return (OSError, ValueError)


def _enter_cbreak_without_flow_control(fd: int, termios_mod: Any, tty_mod: Any) -> None:
    (getattr(tty_mod, "setcbreak", None) or tty_mod.setraw)(fd)
    ixon = getattr(termios_mod, "IXON", 0)
    if ixon:
        try:
            attrs = termios_mod.tcgetattr(fd)
            if isinstance(attrs, list) and len(attrs) > 0 and isinstance(attrs[0], int):
                attrs[0] &= ~ixon
                termios_mod.tcsetattr(fd, termios_mod.TCSADRAIN, attrs)
        except _termios_error_types(termios_mod):
            pass


@contextmanager
def raw_terminal_mode() -> Any:
    """Context manager keeping Unix terminal in raw mode across polling ticks."""
    if os.name == "nt" or not _stdin_is_tty():
        yield
        return

    import termios
    import tty

    termios_mod: Any = termios
    tty_mod: Any = tty
    try:
        fd = sys.stdin.fileno()
    except (OSError, ValueError, AttributeError):
        yield
        return

    should_restore = False
    try:
        if _UNIX_STATE.raw_depth == 0:
            saved_attrs = termios_mod.tcgetattr(fd)
            _UNIX_STATE.saved_attrs = saved_attrs
            should_restore = True
            _enter_cbreak_without_flow_control(fd, termios_mod, tty_mod)
        _UNIX_STATE.raw_depth += 1
        yield
    finally:
        _UNIX_STATE.raw_depth = max(0, _UNIX_STATE.raw_depth - 1)
        if _UNIX_STATE.raw_depth == 0 and should_restore and _UNIX_STATE.saved_attrs is not None:
            try:
                termios_mod.tcsetattr(fd, termios_mod.TCSADRAIN, _UNIX_STATE.saved_attrs)
            except _termios_error_types(termios_mod):
                pass
            _UNIX_STATE.saved_attrs = None


@contextmanager
def cooked_terminal_mode() -> Any:
    """Temporarily restore canonical mode for prompts inside raw loops."""
    if (
        os.name == "nt"
        or not _stdin_is_tty()
        or _UNIX_STATE.raw_depth == 0
        or _UNIX_STATE.saved_attrs is None
    ):
        yield
        return

    import termios
    import tty

    termios_mod: Any = termios
    tty_mod: Any = tty
    termios_errors = _termios_error_types(termios_mod)
    setup_errors: tuple[type[BaseException], ...] = (*termios_errors, AttributeError)
    try:
        fd = sys.stdin.fileno()
        current_raw_attrs = termios_mod.tcgetattr(fd)
        termios_mod.tcsetattr(fd, termios_mod.TCSADRAIN, _UNIX_STATE.saved_attrs)
    except setup_errors:
        yield
        return

    try:
        yield
    finally:
        try:
            termios_mod.tcsetattr(fd, termios_mod.TCSADRAIN, current_raw_attrs)
        except termios_errors:
            try:
                _enter_cbreak_without_flow_control(fd, termios_mod, tty_mod)
            except termios_errors:
                pass


def _read_csi_sequence(fd: int, select_mod: Any, first_char: str) -> str:
    """Read a CSI escape sequence up to final byte 0x40-0x7E."""
    seq = [first_char]
    if 0x40 <= ord(first_char) <= 0x7E:
        return first_char
    for _ in range(16):
        nxt = _read_unix_byte(fd, select_mod, 0.10)
        if not nxt:
            break
        ch = nxt.decode("latin1")
        seq.append(ch)
        if 0x40 <= ord(ch) <= 0x7E:
            break
    return "".join(seq)


def _decode_unix_escape(fd: int, select_mod: Any) -> str | None:
    b2 = _read_unix_byte(fd, select_mod, 0.10)
    if not b2:
        return "EXIT"
    ch2 = b2.decode("latin1")
    if ch2 == "[":
        b3 = _read_unix_byte(fd, select_mod, 0.10)
        return _CSI_KEY_MAP.get(_read_csi_sequence(fd, select_mod, b3.decode("latin1"))) if b3 else None
    if ch2 == "O":
        b3 = _read_unix_byte(fd, select_mod, 0.10)
        return _SS3_KEY_MAP.get(b3.decode("latin1")) if b3 else None
    return None


def _decode_unix_key(fd: int, select_mod: Any, ch: str) -> str | None:
    if ch == "\x1b":
        return _decode_unix_escape(fd, select_mod)
    if ch in ("\r", "\n"):
        return "ENTER"
    if ch in ("q", "Q", "\x03", "\x11"):
        return "EXIT"
    return ch if (ch.isascii() and ch.isdigit()) else None


def _poll_key_unix() -> str | None:
    import select
    import termios
    import tty

    termios_mod: Any = termios
    tty_mod: Any = tty
    if not _stdin_is_tty():
        return None
    try:
        fd = sys.stdin.fileno()
    except (OSError, ValueError, AttributeError):
        return None

    in_managed_raw = _UNIX_STATE.raw_depth > 0
    old_settings = None
    termios_errors = _termios_error_types(termios_mod)
    if not in_managed_raw:
        try:
            old_settings = termios_mod.tcgetattr(fd)
            _enter_cbreak_without_flow_control(fd, termios_mod, tty_mod)
        except termios_errors:
            return None

    try:
        raw = _read_unix_byte(fd, select, 0.02)
        return _decode_unix_key(fd, select, raw.decode("latin1")) if raw else None
    except KeyboardInterrupt:
        return "EXIT"
    finally:
        if not in_managed_raw and old_settings is not None:
            try:
                termios_mod.tcsetattr(fd, termios_mod.TCSADRAIN, old_settings)
            except termios_errors:
                pass


def poll_key_crossplatform() -> str | None:
    """Non-blocking navigation key reader for Windows and Unix terminals."""
    if not _stdin_is_tty():
        return "EXIT"
    try:
        if os.name == "nt":
            return _poll_key_windows()
        return _poll_key_unix()
    except KeyboardInterrupt:
        return "EXIT"

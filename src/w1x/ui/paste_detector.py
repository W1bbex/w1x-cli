"""Multiline paste-burst detection helpers for prompt_toolkit input events."""
from __future__ import annotations

import os
import time
from collections.abc import Iterable
from typing import Any

from prompt_toolkit.keys import Keys


def queue_contains_multiline_paste(event: Any) -> bool:
    """Return True if prompt_toolkit's input queue holds newline or paste tokens."""
    key_processor = getattr(event.app, "key_processor", None)
    input_queue = getattr(key_processor, "input_queue", None) if key_processor else None
    if not input_queue:
        return False
    return any(
        (isinstance(k.key, str) and ("\n" in k.key or "\r" in k.key))
        or k.key in {Keys.ControlM, Keys.ControlJ, Keys.BracketedPaste}
        for k in input_queue
    )


def has_paste_burst_key_events(events: Iterable[tuple[int, bool, str]]) -> bool:
    """Return True if Win32 console (event_type, key_down, char) events indicate a paste burst."""
    printable_keydowns = 0
    for event_type, key_down, ch in events:
        if event_type == 1 and key_down:
            if ch in ("\r", "\n"):
                return True
            if ch and ch != "\x00":
                printable_keydowns += 1
    return printable_keydowns >= 2


def _win32_console_has_paste_burst(event: Any) -> bool:
    if os.name != "nt":
        return False
    input_obj = getattr(event.app, "input", None)
    reader = getattr(input_obj, "console_input_reader", None)
    handle = getattr(reader, "handle", None)
    if not handle:
        return False
    try:
        import ctypes
        from ctypes import wintypes

        class _KeyEventRecord(ctypes.Structure):
            class _UChar(ctypes.Union):
                _fields_ = [("UnicodeChar", wintypes.WCHAR), ("AsciiChar", ctypes.c_char)]

            _fields_ = [
                ("bKeyDown", wintypes.BOOL),
                ("wRepeatCount", wintypes.WORD),
                ("wVirtualKeyCode", wintypes.WORD),
                ("wVirtualScanCode", wintypes.WORD),
                ("uChar", _UChar),
                ("dwControlKeyState", wintypes.DWORD),
            ]

        class _InputRecord(ctypes.Structure):
            class _Event(ctypes.Union):
                _fields_ = [("KeyEvent", _KeyEventRecord), ("_pad", wintypes.DWORD * 4)]

            _fields_ = [("EventType", wintypes.WORD), ("Event", _Event)]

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
        records = (_InputRecord * buffer_size)()
        read_count = wintypes.DWORD(0)
        if not peek_console(handle, records, buffer_size, ctypes.byref(read_count)):
            return False
        key_events = (
            (
                records[idx].EventType,
                bool(records[idx].Event.KeyEvent.bKeyDown),
                records[idx].Event.KeyEvent.uChar.UnicodeChar,
            )
            for idx in range(read_count.value)
        )
        return has_paste_burst_key_events(key_events)
    except Exception:
        return False


class PasteBurstDetector:
    """Tracks recent paste-burst timestamps across Enter events."""

    def __init__(self) -> None:
        self.last_burst_time = 0.0

    def reset(self) -> None:
        self.last_burst_time = 0.0

    def is_multiline_paste(self, event: Any) -> bool:
        now = time.monotonic()
        if queue_contains_multiline_paste(event):
            self.last_burst_time = now
            return True
        if (now - self.last_burst_time) < 0.08:
            return True
        if _win32_console_has_paste_burst(event):
            self.last_burst_time = now
            return True
        return False

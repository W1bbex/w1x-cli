"""Unit tests for multiline paste-burst detection."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from prompt_toolkit.keys import Keys

from w1x.ui import paste_detector


def _make_event(keys: list[object]) -> SimpleNamespace:
    queue = [SimpleNamespace(key=k) for k in keys]
    return SimpleNamespace(app=SimpleNamespace(key_processor=SimpleNamespace(input_queue=queue), input=None))


def test_queue_contains_multiline_paste_variants() -> None:
    assert paste_detector.queue_contains_multiline_paste(_make_event([])) is False
    assert paste_detector.queue_contains_multiline_paste(_make_event(["a", "b"])) is False
    assert paste_detector.queue_contains_multiline_paste(_make_event(["a\nb"])) is True
    assert paste_detector.queue_contains_multiline_paste(_make_event(["a\rb"])) is True
    assert paste_detector.queue_contains_multiline_paste(_make_event([Keys.ControlM])) is True
    assert paste_detector.queue_contains_multiline_paste(_make_event([Keys.ControlJ])) is True
    assert paste_detector.queue_contains_multiline_paste(_make_event([Keys.BracketedPaste])) is True


def test_paste_burst_detector_cooldown_and_reset(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = {"now": 10.0}
    monkeypatch.setattr(paste_detector.time, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(paste_detector, "_win32_console_has_paste_burst", lambda _ev: False)

    detector = paste_detector.PasteBurstDetector()
    assert detector.is_multiline_paste(_make_event(["a"])) is False

    # Queue newline triggers paste and starts cooldown window
    assert detector.is_multiline_paste(_make_event(["a\nb"])) is True
    clock["now"] = 10.04
    assert detector.is_multiline_paste(_make_event(["x"])) is True

    # After cooldown expires, single char is not treated as paste
    clock["now"] = 10.20
    assert detector.is_multiline_paste(_make_event(["x"])) is False

    # Win32 burst signal also triggers paste and reset clears cooldown
    monkeypatch.setattr(paste_detector, "_win32_console_has_paste_burst", lambda _ev: True)
    assert detector.is_multiline_paste(_make_event(["x"])) is True
    monkeypatch.setattr(paste_detector, "_win32_console_has_paste_burst", lambda _ev: False)
    detector.reset()
    assert detector.is_multiline_paste(_make_event(["x"])) is False


def test_has_paste_burst_key_events_variants() -> None:
    assert paste_detector.has_paste_burst_key_events([]) is False
    assert paste_detector.has_paste_burst_key_events([(1, True, "a")]) is False
    assert paste_detector.has_paste_burst_key_events([(1, False, "a"), (1, False, "b")]) is False
    assert paste_detector.has_paste_burst_key_events([(2, True, "a"), (2, True, "b")]) is False
    assert paste_detector.has_paste_burst_key_events([(1, True, "\x00"), (1, True, "a")]) is False
    assert paste_detector.has_paste_burst_key_events([(1, True, "a"), (1, True, "b")]) is True
    assert paste_detector.has_paste_burst_key_events([(1, True, "\r")]) is True
    assert paste_detector.has_paste_burst_key_events([(1, True, "\n")]) is True


def test_win32_console_probe_guards_without_handle_or_nt(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(paste_detector.os, "name", "posix")
    assert paste_detector._win32_console_has_paste_burst(_make_event([])) is False

    monkeypatch.setattr(paste_detector.os, "name", "nt")
    assert paste_detector._win32_console_has_paste_burst(_make_event([])) is False

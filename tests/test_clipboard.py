"""Тесты кроссплатформенного модуля буфера обмена (включая ветку macOS pbpaste/pbcopy)."""
import builtins
import subprocess
import sys
from types import SimpleNamespace

import pytest

from w1x import clipboard


def test_macos_read_clipboard_uses_pbpaste(monkeypatch):
    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return SimpleNamespace(stdout="hello from macos")

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(subprocess, "run", fake_run)

    assert clipboard.read_clipboard_text() == "hello from macos"
    assert calls == [["pbpaste"]]


def test_macos_read_clipboard_falls_back_when_pbpaste_fails(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_a, **_kw: (_ for _ in ()).throw(FileNotFoundError("pbpaste missing")),
    )
    monkeypatch.setitem(sys.modules, "tkinter", None)

    assert clipboard._read_clipboard_text() == ""


def test_macos_copy_to_clipboard_uses_pbcopy(monkeypatch):
    calls: list[tuple[list[str], str]] = []

    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs.get("input", "")))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(subprocess, "run", fake_run)

    clipboard.copy_to_clipboard("copied text")
    assert calls == [(["pbcopy"], "copied text")]


def test_macos_copy_to_clipboard_raises_when_pbcopy_and_tkinter_fail(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_a, **_kw: (_ for _ in ()).throw(OSError("pbcopy failed")),
    )
    monkeypatch.setitem(sys.modules, "tkinter", None)

    with pytest.raises(RuntimeError, match="Буфер обмена недоступен"):
        clipboard.copy_to_clipboard("data")



def test_copy_to_clipboard_raises_when_all_backends_fail(monkeypatch):
    monkeypatch.setattr(
        clipboard.subprocess,
        "run",
        lambda *a, **k: (_ for _ in ()).throw(OSError("no clipboard cmd")),
    )
    monkeypatch.setattr(clipboard, "_win32_copy_to_clipboard", lambda _: False)
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "tkinter":
            raise ImportError("no display")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(RuntimeError):
        clipboard.copy_to_clipboard("hello")


@pytest.mark.skipif(sys.platform != "win32", reason="Win32 clipboard roundtrip requires Windows")
def test_win32_copy_to_clipboard_unicode_and_emojis():
    import ctypes
    from ctypes import wintypes

    ctypes_mod = ctypes
    user32 = ctypes_mod.windll.user32
    user32.IsClipboardFormatAvailable.argtypes = [wintypes.UINT]
    user32.IsClipboardFormatAvailable.restype = wintypes.BOOL
    user32.CountClipboardFormats.argtypes = []
    user32.CountClipboardFormats.restype = ctypes.c_int
    user32.OpenClipboard.argtypes = [wintypes.HWND]
    user32.OpenClipboard.restype = wintypes.BOOL
    user32.EmptyClipboard.argtypes = []
    user32.EmptyClipboard.restype = wintypes.BOOL
    user32.CloseClipboard.argtypes = []
    user32.CloseClipboard.restype = wintypes.BOOL

    had_text = bool(user32.IsClipboardFormatAvailable(13))
    total_formats = int(user32.CountClipboardFormats())
    if total_formats > (1 if had_text else 0):
        pytest.skip("Skipped live clipboard roundtrip to avoid overwriting non-text host clipboard data")

    old_clip = clipboard.read_clipboard_text() if had_text else None
    test_string = "Привет мир! 🚀 W1x CLI UTF-8: 100 - 20% = 80."
    try:
        clipboard.copy_to_clipboard(test_string)
        read_back = clipboard.read_clipboard_text()
        assert read_back == test_string
    finally:
        if old_clip is not None:
            clipboard.copy_to_clipboard(old_clip)
        elif user32.OpenClipboard(None):
            try:
                user32.EmptyClipboard()
            finally:
                user32.CloseClipboard()


def test_win32_copy_to_clipboard_does_not_empty_clipboard_on_encode_error(monkeypatch):
    import ctypes

    empty_calls: list[bool] = []

    class FakeFn:
        argtypes = None
        restype = None

        def __init__(self, ret=1, on_call=None):
            self._ret = ret
            self._on_call = on_call

        def __call__(self, *args):
            if self._on_call:
                self._on_call()
            return self._ret

    fake_user32 = SimpleNamespace(
        OpenClipboard=FakeFn(1),
        EmptyClipboard=FakeFn(1, lambda: empty_calls.append(True)),
        SetClipboardData=FakeFn(1),
        CloseClipboard=FakeFn(1),
    )
    fake_kernel32 = SimpleNamespace(
        GlobalAlloc=FakeFn(1),
        GlobalLock=FakeFn(1),
        GlobalUnlock=FakeFn(1),
        GlobalFree=FakeFn(1),
    )
    fake_windll = SimpleNamespace(user32=fake_user32, kernel32=fake_kernel32)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "windll", fake_windll, raising=False)

    assert clipboard._win32_copy_to_clipboard("lone surrogate \ud800") is False
    assert empty_calls == []


def test_posix_clipboard_passes_utf8_encoding(monkeypatch):
    seen_kwargs: list[dict] = []

    def fake_run(cmd, **kwargs):
        seen_kwargs.append(kwargs)
        return SimpleNamespace(stdout="Привет")

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(subprocess, "run", fake_run)
    assert clipboard.read_clipboard_text() == "Привет"
    assert seen_kwargs and seen_kwargs[0].get("encoding") == "utf-8"

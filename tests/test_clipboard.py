"""Тесты кроссплатформенного модуля буфера обмена (включая ветку macOS pbpaste/pbcopy)."""
import builtins
import subprocess
import sys
from types import SimpleNamespace

import pytest

from w1x.ui import clipboard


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


@pytest.mark.skipif(sys.platform != "win32", reason="Win32 UTF-16LE wchar_t roundtrip requires Windows")
def test_win32_copy_to_clipboard_unicode_and_emojis(monkeypatch):
    import ctypes

    allocs: dict[int, ctypes.Array[ctypes.c_char]] = {}
    state: dict[str, int | None] = {"next_handle": 100, "clipboard_handle": None}

    class FakeFn:
        argtypes = None
        restype = None

        def __init__(self, impl):
            self._impl = impl

        def __call__(self, *args):
            return self._impl(*args)

    def global_alloc(_flags, size):
        handle_id = int(state["next_handle"] or 100)
        state["next_handle"] = handle_id + 1
        allocs[handle_id] = ctypes.create_string_buffer(size)
        return handle_id

    def global_lock(handle_id):
        buf = allocs.get(handle_id)
        return ctypes.addressof(buf) if buf is not None else 0

    def global_free(handle_id):
        allocs.pop(handle_id, None)
        return 0

    def empty_clipboard():
        state["clipboard_handle"] = None
        return 1

    def set_clipboard_data(fmt, handle_id):
        if fmt != 13:
            return 0
        state["clipboard_handle"] = handle_id
        return handle_id

    fake_user32 = SimpleNamespace(
        IsClipboardFormatAvailable=FakeFn(lambda fmt: int(fmt == 13 and state["clipboard_handle"] is not None)),
        OpenClipboard=FakeFn(lambda _hwnd: 1),
        EmptyClipboard=FakeFn(empty_clipboard),
        SetClipboardData=FakeFn(set_clipboard_data),
        GetClipboardData=FakeFn(lambda fmt: state["clipboard_handle"] if fmt == 13 else 0),
        CloseClipboard=FakeFn(lambda: 1),
    )
    fake_kernel32 = SimpleNamespace(
        GlobalAlloc=FakeFn(global_alloc),
        GlobalLock=FakeFn(global_lock),
        GlobalUnlock=FakeFn(lambda _h: 1),
        GlobalFree=FakeFn(global_free),
    )
    fake_windll = SimpleNamespace(user32=fake_user32, kernel32=fake_kernel32)
    monkeypatch.setattr(ctypes, "windll", fake_windll, raising=False)

    test_string = "Привет мир! 🚀 W1x CLI UTF-8: 100 - 20% = 80."
    clipboard.copy_to_clipboard(test_string)
    assert clipboard.read_clipboard_text() == test_string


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

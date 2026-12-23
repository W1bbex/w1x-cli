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


@pytest.mark.windows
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
        GlobalSize=FakeFn(lambda handle_id: len(allocs[handle_id]) if handle_id in allocs else 0),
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


def test_linux_clipboard_read_and_copy_fallback_chains(monkeypatch, caplog):
    import logging

    read_calls: list[list[str]] = []

    def fake_read(cmd, **_kwargs):
        read_calls.append(cmd)
        if cmd[0] == "wl-paste":
            raise FileNotFoundError("no wl-paste")
        return SimpleNamespace(stdout="from xclip")

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(subprocess, "run", fake_read)
    assert clipboard.read_clipboard_text() == "from xclip"
    assert [c[0] for c in read_calls] == ["wl-paste", "xclip"]

    copy_calls: list[list[str]] = []

    def fake_copy(cmd, **_kwargs):
        copy_calls.append(cmd)
        if cmd[0] in {"wl-copy", "xclip"}:
            raise FileNotFoundError(f"no {cmd[0]}")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", fake_copy)
    with caplog.at_level(logging.DEBUG, logger="w1x"):
        clipboard.copy_to_clipboard("hello linux")
    assert [c[0] for c in copy_calls] == ["wl-copy", "xclip", "xsel"]
    assert any("wl-copy" in rec.message for rec in caplog.records)
    assert any("xclip" in rec.message for rec in caplog.records)


def test_clipboard_tkinter_read_and_copy_fallback(monkeypatch):
    events: list[str] = []

    class FakeTk:
        def withdraw(self):
            events.append("withdraw")

        def update(self):
            events.append("update")

        def clipboard_get(self):
            return "from tkinter"

        def clipboard_clear(self):
            events.append("clear")

        def clipboard_append(self, text):
            events.append(f"append:{text}")

        def destroy(self):
            events.append("destroy")

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_a, **_kw: (_ for _ in ()).throw(FileNotFoundError("missing")),
    )
    monkeypatch.setitem(sys.modules, "tkinter", SimpleNamespace(Tk=FakeTk))

    assert clipboard.read_clipboard_text() == "from tkinter"
    clipboard.copy_to_clipboard("tk copy")
    assert "append:tk copy" in events
    assert events.count("destroy") == 2


def test_win32_powershell_fallback_logs_failure_and_open_retries(monkeypatch, caplog):
    import logging

    sleeps: list[float] = []
    monkeypatch.setattr(clipboard.time, "sleep", sleeps.append)
    attempts = {"n": 0}

    def fake_open(_hwnd):
        attempts["n"] += 1
        return 0

    assert clipboard._open_clipboard_with_retry(SimpleNamespace(OpenClipboard=fake_open), retries=3) is False
    assert attempts["n"] == 3
    assert len(sleeps) == 2

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(clipboard, "_win32_copy_to_clipboard", lambda _t: False)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_a, **_kw: (_ for _ in ()).throw(OSError("ps missing")),
    )
    monkeypatch.setitem(sys.modules, "tkinter", None)

    with caplog.at_level(logging.DEBUG, logger="w1x"):
        with pytest.raises(RuntimeError):
            clipboard.copy_to_clipboard("x")
    assert any("PowerShell clipboard write fallback failed" in rec.message for rec in caplog.records)


def test_win32_read_clipboard_edge_guards(monkeypatch):
    import ctypes

    class FakeFn:
        argtypes = None
        restype = None

        def __init__(self, impl):
            self._impl = impl

        def __call__(self, *args):
            return self._impl(*args)

    def make_windll(fmt_ok=1, open_ok=1, handle=1, lock_ptr=0):
        user32 = SimpleNamespace(
            IsClipboardFormatAvailable=FakeFn(lambda _f: fmt_ok),
            OpenClipboard=FakeFn(lambda _h: open_ok),
            GetClipboardData=FakeFn(lambda _f: handle),
            CloseClipboard=FakeFn(lambda: 1),
        )
        kernel32 = SimpleNamespace(
            GlobalLock=FakeFn(lambda _h: lock_ptr),
            GlobalSize=FakeFn(lambda _h: 0),
            GlobalUnlock=FakeFn(lambda _h: 1),
        )
        return SimpleNamespace(user32=user32, kernel32=kernel32)

    monkeypatch.setattr(ctypes, "windll", make_windll(fmt_ok=0), raising=False)
    assert clipboard._read_clipboard_win32() == ""
    monkeypatch.setattr(ctypes, "windll", make_windll(open_ok=0), raising=False)
    assert clipboard._read_clipboard_win32() == ""
    monkeypatch.setattr(ctypes, "windll", make_windll(handle=0), raising=False)
    assert clipboard._read_clipboard_win32() == ""
    monkeypatch.setattr(ctypes, "windll", make_windll(lock_ptr=0), raising=False)
    assert clipboard._read_clipboard_win32() == ""
    monkeypatch.setattr(ctypes, "windll", object(), raising=False)
    assert clipboard._read_clipboard_win32() is None

    unterminated = ctypes.create_string_buffer("ABCDE".encode("utf-16-le"), 10)
    unterm_user32 = SimpleNamespace(
        IsClipboardFormatAvailable=FakeFn(lambda _f: 1),
        OpenClipboard=FakeFn(lambda _h: 1),
        GetClipboardData=FakeFn(lambda _f: 42),
        CloseClipboard=FakeFn(lambda: 1),
    )
    unterm_kernel32 = SimpleNamespace(
        GlobalLock=FakeFn(lambda _h: ctypes.addressof(unterminated)),
        GlobalSize=FakeFn(lambda _h: 6),
        GlobalUnlock=FakeFn(lambda _h: 1),
    )
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(user32=unterm_user32, kernel32=unterm_kernel32), raising=False)
    assert clipboard._read_clipboard_win32() == "ABC"

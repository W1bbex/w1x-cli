"""Тесты кроссплатформенного модуля буфера обмена (включая ветку macOS pbpaste/pbcopy)."""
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

    assert clipboard._read_clipboard_text() == "hello from macos"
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

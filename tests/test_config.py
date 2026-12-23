"""Focused unit tests for config helpers, locks, env readers, and tool edge paths."""
from __future__ import annotations

import json
import subprocess

import pytest

from w1x import config
from w1x.tools import python_runner, registry, search


def test_config_numeric_guards_and_env_helpers(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_file = tmp_path / "config.json"
    monkeypatch.setattr(config, "CONFIG_FILE_PATH", cfg_file)

    # Boolean / invalid keep_alive_minutes and context_tokens fall back safely
    cfg_file.write_text(json.dumps({"keep_alive_minutes": True, "context_tokens": True}), encoding="utf-8")
    assert config.get_keep_alive() == "30m"
    assert config.get_context_tokens() == 8192

    cfg_file.write_text(json.dumps({"keep_alive_minutes": "bad", "context_tokens": "bad"}), encoding="utf-8")
    assert config.get_keep_alive() == "30m"
    assert config.get_context_tokens() == 8192

    cfg_file.write_text(json.dumps({"keep_alive_minutes": 0, "context_tokens": 100}), encoding="utf-8")
    assert config.get_keep_alive() == "0"
    assert config.get_context_tokens() == 512

    # Non-object JSON reports failure
    cfg_file.write_text("[1, 2, 3]", encoding="utf-8")
    loaded, ok = config.load_user_config_with_status()
    assert ok is False
    assert loaded["context_tokens"] == 8192

    # ensure_data_dirs tolerates OSError cleanly
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "CHAT_DIR", tmp_path / "data" / "chats")
    orig_mkdir = config.Path.mkdir

    def fail_data_mkdir(self, *args, **kwargs):
        if self in {tmp_path / "data", tmp_path / "data" / "chats"}:
            raise OSError("permission denied")
        return orig_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(config.Path, "mkdir", fail_data_mkdir)
    config.ensure_data_dirs()
    assert not config.CHAT_DIR.exists()

    # env helpers
    monkeypatch.setenv("W1X_DEBUG", "1")
    monkeypatch.setenv("WT_SESSION", "abc")
    monkeypatch.setenv("TZ", " UTC ")
    monkeypatch.setenv("SECRET_TOKEN", "hidden")
    assert config.is_debug_env_enabled() is True
    assert config.supports_ansi_from_env() is True
    assert config.get_configured_timezone() == "UTC"
    sanitized = config.build_sanitized_subprocess_env({"TZ"})
    assert sanitized == {"TZ": " UTC "}


def test_config_update_and_file_lock_error_paths(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_file = tmp_path / "config.json"
    monkeypatch.setattr(config, "CONFIG_FILE_PATH", cfg_file)

    # file_lock(None) is a safe no-op
    with config.file_lock(None):
        pass

    # acquire_with_deadline raises TimeoutError once deadline passes
    def always_busy() -> None:
        raise OSError("locked")

    with pytest.raises(TimeoutError):
        config.acquire_with_deadline(always_busy, tmp_path / "x.lock", 0.0)

    # update_user_config returns False when file_lock raises TimeoutError
    def failing_acquire(_fn, _path, _timeout) -> None:
        raise TimeoutError("busy")

    assert (
        config.update_user_config(
            {"stats_enabled": True},
            load_fn=lambda: (dict(config.DEFAULT_CONFIG), True),  # type: ignore[return-value]
            save_fn=lambda _cfg: True,
        )
        is True
    )
    monkeypatch.setattr(config, "acquire_with_deadline", failing_acquire)
    assert config.update_user_config({"stats_enabled": False}) is False


def test_acquire_with_deadline_fails_fast_on_non_contention_oserror(tmp_path) -> None:
    import errno
    import time

    attempts = 0

    def bad_fd() -> None:
        nonlocal attempts
        attempts += 1
        raise OSError(errno.EBADF, "bad file descriptor")

    started = time.monotonic()
    with pytest.raises(OSError) as exc_info:
        config.acquire_with_deadline(bad_fd, tmp_path / "x.lock", 5.0)
    assert exc_info.value.errno == errno.EBADF
    assert attempts == 1
    assert (time.monotonic() - started) < 1.0


def test_quarantine_corrupted_file_preserves_suffix_and_avoids_collision(tmp_path) -> None:
    f1 = tmp_path / "notes.txt"
    f1.write_text("bad1", encoding="utf-8")
    assert config.quarantine_corrupted_file(f1) is True

    f1.write_text("bad2", encoding="utf-8")
    assert config.quarantine_corrupted_file(f1) is True

    quarantined = list(tmp_path.glob("notes.corrupted.*.txt"))
    assert len(quarantined) == 2
    assert quarantined[0] != quarantined[1]


def test_python_runner_timeout_and_oserror_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    class TimeoutProc:
        pid = None
        returncode = None

        def poll(self):
            return None

        def kill(self):
            self.returncode = -9

        def communicate(self, input=None, timeout=None):
            if self.returncode is None:
                raise subprocess.TimeoutExpired(cmd="python", timeout=10, output=b"out", stderr=b"err")
            return b"", b""

    monkeypatch.setattr(python_runner.subprocess, "Popen", lambda *_a, **_kw: TimeoutProc())
    res_timeout = python_runner.execute_python_code(
        "while True: pass", "loop test", confirm_fn=lambda *_: True
    )
    assert "остановлено через 10 секунд" in res_timeout
    assert "stdout:\nout" in res_timeout
    assert "stderr:\nerr" in res_timeout

    def raise_oserror(*_a, **_kw):
        raise OSError("cannot exec")

    monkeypatch.setattr(python_runner.subprocess, "Popen", raise_oserror)
    res_err = python_runner.execute_python_code(
        "print(1)", "oserror test", confirm_fn=lambda *_: True
    )
    assert "Ошибка запуска: OSError" in res_err

    # Empty stdout/stderr with non-zero exit code
    class FakeProc:
        returncode = 2

        def communicate(self, input=None, timeout=None):
            return b"", b""

    monkeypatch.setattr(python_runner.subprocess, "Popen", lambda *_a, **_kw: FakeProc())
    res_empty = python_runner.execute_python_code(
        "pass", "empty err", confirm_fn=lambda *_: True
    )
    assert "код != 0" in res_empty


def test_registry_argument_and_error_branches() -> None:
    from types import SimpleNamespace

    bad_json = SimpleNamespace(function=SimpleNamespace(name="calculate_expression", arguments="{bad"))
    assert "неправильные аргументы" in registry.execute_tool_call(bad_json)

    bad_type = SimpleNamespace(function=SimpleNamespace(name="calculate_expression", arguments=[1, 2]))
    assert "неправильного типа" in registry.execute_tool_call(bad_type)

    unknown = SimpleNamespace(function=SimpleNamespace(name="nonexistent_tool", arguments={}))
    assert "Неизвестный инструмент" in registry.execute_tool_call(unknown)

    # Exception inside tool is surfaced cleanly without swallowing KeyboardInterrupt
    orig = registry.AVAILABLE_TOOLS.get("calculate_expression")
    assert orig is not None
    registry.AVAILABLE_TOOLS["calculate_expression"] = lambda **_kw: (_ for _ in ()).throw(RuntimeError("boom"))
    try:
        call = SimpleNamespace(function=SimpleNamespace(name="calculate_expression", arguments={}))
        assert "Ошибка инструмента calculate_expression: RuntimeError: boom" in registry.execute_tool_call(call)
    finally:
        registry.AVAILABLE_TOOLS["calculate_expression"] = orig


def test_search_handles_ddgs_failure_and_empty_results(monkeypatch: pytest.MonkeyPatch) -> None:
    class FailingDDGS:
        def __init__(self, timeout=12):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def text(self, *args, **kwargs):
            raise RuntimeError("network down")

    monkeypatch.setattr(search, "DDGS", FailingDDGS)
    assert "Ошибка поиска: RuntimeError: network down" in search.perform_web_search("python")

    class EmptyDDGS:
        def __init__(self, timeout=12):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def text(self, *args, **kwargs):
            return []

    monkeypatch.setattr(search, "DDGS", EmptyDDGS)
    assert search.perform_web_search("nothing") == "Поиск не вернул результатов."

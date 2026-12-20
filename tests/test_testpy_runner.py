"""In-process behavioral tests for the standalone /testpy runner."""
from __future__ import annotations

import ast
import builtins
import io
import os
import sys

import pytest

from w1x.ui import _testpy_runner as runner


def test_has_explicit_top_call_direct_indirect_and_none() -> None:
    assert runner.has_explicit_top_call(None, "main") is False
    tree = ast.parse("def a():\n    b()\ndef b():\n    main()\na()\n")
    assert runner.has_explicit_top_call(tree, "main") is True
    assert runner.has_explicit_top_call(tree, "missing") is False
    cycle_tree = ast.parse("def a():\n    b()\ndef b():\n    a()\na()\n")
    assert runner.has_explicit_top_call(cycle_tree, "target") is False


def test_tee_stream_mirrors_writes_and_handles_broken_stream() -> None:
    sink = io.StringIO()
    log: list[str] = []
    tee = runner.TeeStream(sink, log)
    assert tee.write("hello") == 5
    tee.flush()
    assert sink.getvalue() == "hello"
    assert log == ["hello"]
    assert tee.isatty() is False
    assert tee.getvalue() == "hello"

    class BrokenStream:
        def write(self, _data: str) -> int:
            raise OSError("pipe closed")

        def flush(self) -> None:
            raise OSError("pipe closed")

    broken_log: list[str] = []
    broken_tee = runner.TeeStream(BrokenStream(), broken_log)
    assert broken_tee.write("abc") == 3
    broken_tee.flush()
    assert broken_log == ["abc"]
    assert runner.TeeStream(None, []).isatty() is False


def test_normalize_system_exit_codes(capsys: pytest.CaptureFixture[str]) -> None:
    assert runner.normalize_system_exit(SystemExit(None)) == 0
    assert runner.normalize_system_exit(SystemExit(False)) == 0
    assert runner.normalize_system_exit(SystemExit(True)) == 1
    assert runner.normalize_system_exit(SystemExit(7)) == 7
    assert runner.normalize_system_exit(SystemExit("boom")) == 1
    assert "boom" in capsys.readouterr().err


def test_invoke_default_entrypoint_respects_signature_and_existing_call() -> None:
    called: list[str] = []
    tree_called = ast.parse("def main(): pass\nmain()\n")
    runner.invoke_default_entrypoint(tree_called, {"main": lambda: called.append("main")})
    assert called == []

    tree_with_arg = ast.parse("def main(x): pass\n")
    runner.invoke_default_entrypoint(tree_with_arg, {"main": lambda x: called.append(x)})
    assert called == []

    tree_ok = ast.parse("def run(): pass\n")
    runner.invoke_default_entrypoint(tree_ok, {"run": lambda: called.append("run")})
    assert called == ["run"]

    async def coro() -> None:
        called.append("coro")

    runner.invoke_default_entrypoint(ast.parse("async def main(): pass\n"), {"main": coro})
    assert called == ["run"]


def test_persist_and_pending_artifacts_roundtrip(tmp_path) -> None:
    log_path = tmp_path / "session_log.txt"
    code_path = tmp_path / "exit_code.txt"
    code_path.write_text("0", encoding="utf-8")

    runner._write_pending_artifacts(str(log_path), str(code_path), ["run 1"], 2)
    assert not code_path.exists()
    assert "Запуск #2" in log_path.read_text(encoding="utf-8")

    runner.persist_run_artifacts(str(log_path), str(code_path), ["run 1", "run 2"], 3)
    assert log_path.read_text(encoding="utf-8") == "run 1\n\nrun 2"
    assert code_path.read_text(encoding="utf-8") == "3"

    # Non-existent parent directory is tolerated cleanly
    missing_dir = tmp_path / "does-not-exist"
    runner.persist_run_artifacts(str(missing_dir / "l.txt"), str(missing_dir / "c.txt"), ["x"], 0)
    runner._write_pending_artifacts(str(missing_dir / "l.txt"), str(missing_dir / "c.txt"), ["x"], 1)


def test_execute_script_once_success_input_masking_and_errors(tmp_path) -> None:
    script = tmp_path / "user.py"
    out = io.StringIO()
    err = io.StringIO()
    answers = iter(["secret-value"])

    code, log, inputs_called = runner.execute_script_once(
        "name = input('Name: ')\nprint('hi')\n",
        str(script),
        lambda _p="": next(answers),
        out,
        err,
    )
    assert code == 0
    assert inputs_called == 1
    assert "secret-value" not in log
    assert "<ввод пользователя>" in log
    assert "Name: " in log
    assert "hi" in out.getvalue()

    # Empty input prompt path
    out2 = io.StringIO()
    code2, log2, calls2 = runner.execute_script_once("x = input()\n", str(script), lambda: "pw", out2, io.StringIO())
    assert (code2, calls2) == (0, 1)
    assert "pw" not in log2

    # Default entrypoint invoked when no input() called
    out3 = io.StringIO()
    code3, log3, calls3 = runner.execute_script_once(
        "def main():\n    print('from-main')\n",
        str(script),
        lambda _p="": "",
        out3,
        io.StringIO(),
    )
    assert (code3, calls3) == (0, 0)
    assert "from-main" in log3

    # SystemExit
    code4, _, _ = runner.execute_script_once("raise SystemExit(5)\n", str(script), lambda _p="": "", io.StringIO(), io.StringIO())
    assert code4 == 5

    # KeyboardInterrupt
    out5 = io.StringIO()
    code5, log5, _ = runner.execute_script_once("raise KeyboardInterrupt\n", str(script), lambda _p="": "", out5, io.StringIO())
    assert code5 == 130
    assert "Ctrl+C" in log5

    # Runtime exception
    err6 = io.StringIO()
    code6, log6, _ = runner.execute_script_once("1 / 0\n", str(script), lambda _p="": "", io.StringIO(), err6)
    assert code6 == 1
    assert "ZeroDivisionError" in log6

    # SyntaxError falls back cleanly to exit code 1
    err7 = io.StringIO()
    code7, log7, _ = runner.execute_script_once("def broken(:\n", str(script), lambda _p="": "", io.StringIO(), err7)
    assert code7 == 1
    assert "SyntaxError" in log7


def test_prompt_next_action_branches(capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner, "clear_input_buffer", lambda: None)

    inputs = iter(["bogus", "r"])
    assert runner.prompt_next_action(1, 0, 0, lambda _p: next(inputs)) is True
    out = capsys.readouterr().out
    assert "нет функции input()" in out
    assert "Неизвестная команда" in out

    assert runner.prompt_next_action(2, 1, 1, lambda _p: "q") is False
    assert "ошибкой (код 1)" in capsys.readouterr().out

    def raise_eof(_p: str) -> str:
        raise EOFError

    assert runner.prompt_next_action(3, 0, 1, raise_eof) is False

    def raise_kb(_p: str) -> str:
        raise KeyboardInterrupt

    assert runner.prompt_next_action(4, 0, 1, raise_kb) is False


def test_main_runs_script_and_persists_artifacts(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    script = tmp_path / "user_script.py"
    script.write_text("print('runner-ok')\n", encoding="utf-8")
    fake_runner_file = tmp_path / "_testpy_runner.py"
    monkeypatch.setattr(runner, "__file__", str(fake_runner_file))
    monkeypatch.setattr(runner, "configure_windows_console", lambda: None)
    monkeypatch.setattr(runner, "clear_input_buffer", lambda: None)
    monkeypatch.setattr(os, "system", lambda _cmd: 0)
    monkeypatch.setattr(sys, "__stdout__", io.StringIO())
    monkeypatch.setattr(sys, "__stderr__", io.StringIO())
    choices = iter(["r", "q"])
    monkeypatch.setattr(builtins, "input", lambda _prompt="": next(choices))

    runner.main()

    log_text = (tmp_path / "session_log.txt").read_text(encoding="utf-8")
    assert "Запуск #1" in log_text
    assert "Запуск #2" in log_text
    assert "runner-ok" in log_text
    assert (tmp_path / "exit_code.txt").read_text(encoding="utf-8") == "0"

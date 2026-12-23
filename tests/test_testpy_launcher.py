"""Регрессионные тесты терминального ввода, UI-меню, раннера testpy и целостности памяти."""

import ast
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from w1x.tools import python_runner
from w1x.ui import presenter, session_views, testpy
from w1x.ui.testpy import has_explicit_top_call, is_valid_python


def _popen_via_run(run_fn):
    real_popen = subprocess.Popen

    class _FakePopen:
        def __init__(self, arguments, **kwargs):
            cur = subprocess.Popen
            subprocess.Popen = real_popen
            try:
                completed = run_fn(arguments, **kwargs)
            finally:
                subprocess.Popen = cur
            self.returncode = completed.returncode

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            return self.returncode

    return _FakePopen


def test_testpy_extracts_try_except():
    unfenced = (
        "Вот код:\n"
        "try:\n"
        "    x = int('5')\n"
        "except ValueError:\n"
        "    x = 0\n"
        "else:\n"
        "    print(x)\n"
    )
    extracted, _err = testpy.inspect_latest_python_code([{"role": "assistant", "content": unfenced}])
    assert "except ValueError:" in extracted
    assert "else:" in extracted


def test_python_runner_handles_trailing_newline_in_inputs(monkeypatch):
    import io

    captured_inputs: list[bytes] = []

    class RecordingStdin(io.BytesIO):
        def close(self) -> None:
            captured_inputs.append(self.getvalue())
            super().close()

    class FakeProc:
        def __init__(self, *_args, **_kwargs):
            self.returncode = 0
            self.stdin = RecordingStdin()
            self.stdout = io.BytesIO(b"ok")
            self.stderr = io.BytesIO(b"")

        def wait(self, timeout=None):
            return 0

        def poll(self):
            return 0

    monkeypatch.setattr(presenter.secondary_session, "prompt", lambda *a, **kw: "y")
    monkeypatch.setattr(python_runner.subprocess, "Popen", FakeProc)
    python_runner.execute_python_code(
        "print(input())",
        "test",
        inputs="1\n2\n",
        confirm_fn=presenter.confirm_python_execution,
    )
    assert captured_inputs == [b"1\n2\n"]


@pytest.mark.parametrize("exit_value, expected_code", [(None, 0), (7, 7), ("failure", 1)])
def test_python_runner_forwards_stream_attributes_and_exit_codes(tmp_path, monkeypatch, exit_value, expected_code):
    """Execute the generated runner through pipes, without opening a terminal window."""
    session_dir = tmp_path / "session"
    session_dir.mkdir()
    monkeypatch.setattr(testpy.tempfile, "mkdtemp", lambda **_: str(session_dir))
    run = subprocess.run
    child_results = []

    def run_without_window(arguments, **_):
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        result = run(arguments, input="q\n", capture_output=True, text=True,
                     encoding="utf-8", env=env, timeout=10)
        child_results.append(result)
        return result

    monkeypatch.setattr(testpy.subprocess, "Popen", _popen_via_run(run_without_window))
    code = (
        "import sys\n"
        "print('stream-encoding=' + sys.stdout.encoding)\n"
        "print('stream-fd=' + str(sys.stdout.fileno()))\n"
        f"raise SystemExit({exit_value!r})\n"
    )
    exit_code, log = testpy.run_interactive_python_test(code, spawn_new_console=False)

    assert len(child_results) == 1
    assert child_results[0].returncode == 0
    assert exit_code == expected_code
    assert "stream-encoding=utf-8" in log
    assert "stream-fd=" in log
    assert "Traceback" not in log
    assert not session_dir.exists()


def test_testpy_null_byte_safety():
    assert is_valid_python("print('hello')\x00extra") is False


def test_terminal_runner_captures_subprocess_crash_returncode(tmp_path, monkeypatch):
    session_dir = tmp_path / "crash_session"
    session_dir.mkdir()
    monkeypatch.setattr(testpy.tempfile, "mkdtemp", lambda **_: str(session_dir))
    (session_dir / "exit_code.txt").write_text("0", encoding="utf-8")

    fake_proc = subprocess.CompletedProcess(args=["python", "runner.py"], returncode=42)
    monkeypatch.setattr(testpy.subprocess, "Popen", _popen_via_run(lambda *args, **kwargs: fake_proc))

    exit_code, log = testpy.run_interactive_python_test("print('crash')", spawn_new_console=False)
    assert exit_code == 42


def test_testpy_extract_skips_non_python_blocks():
    messages = [
        {
            "role": "assistant",
            "content": (
                "```python\nprint('ok')\n```\n"
                "```json\n{\"key\": 1}\n```\n"
                "```bash\necho=1\n```"
            ),
        }
    ]
    assert testpy.inspect_latest_python_code(messages)[0] == "print('ok')"


def test_run_python_code_uses_devnull_when_no_inputs(monkeypatch):
    monkeypatch.setattr(presenter.secondary_session, "prompt", lambda *a, **kw: "y")

    stdin_modes = []
    real_popen = subprocess.Popen

    def spying_popen(*args, **kwargs):
        stdin_modes.append(kwargs.get("stdin"))
        return real_popen(*args, **kwargs)

    monkeypatch.setattr(python_runner.subprocess, "Popen", spying_popen)

    eof_result = python_runner.execute_python_code(
        "input('name: ')",
        purpose="verify immediate EOFError without blocking",
        inputs="",
        confirm_fn=presenter.confirm_python_execution,
    )
    assert stdin_modes[0] == subprocess.DEVNULL
    assert "EOFError" in eof_result

    ok_result = python_runner.execute_python_code(
        "print(input())",
        purpose="verify provided stdin delivery",
        inputs="42",
        confirm_fn=presenter.confirm_python_execution,
    )
    assert stdin_modes[1] == subprocess.PIPE
    assert "42" in ok_result


def test_testpy_avoids_duplicate_main_call(tmp_path, monkeypatch):
    count_file = tmp_path / "call_count.txt"
    code = f"""
called = 0
def main():
    with open(r"{count_file}", "a") as f:
        f.write("call\\n")

if __name__ == "__main__":
    main()
"""
    real_run = subprocess.run

    def run_without_window(arguments, **kwargs):
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        return real_run(
            arguments,
            input="q\n",
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=env,
            timeout=10,
        )

    monkeypatch.setattr(testpy.subprocess, "Popen", _popen_via_run(run_without_window))
    exit_code, log = testpy.run_interactive_python_test(code, spawn_new_console=False)
    assert count_file.exists()
    assert count_file.read_text(encoding="utf-8").strip().splitlines() == ["call"]


def test_python_runner_preview_handles_zero_input(monkeypatch):
    rendered = []
    monkeypatch.setattr(presenter, "render_message", lambda msg, role=None: rendered.append(msg))
    monkeypatch.setattr(presenter.secondary_session, "prompt", lambda *args, **kwargs: "n")

    python_runner.execute_python_code(
        "print('ok')",
        "проверка",
        inputs=0,  # type: ignore[arg-type]
        confirm_fn=presenter.confirm_python_execution,
    )
    preview = [m for m in rendered if "Входные данные для input()" in m]
    assert len(preview) == 1
    assert "'0'" in preview[0]


def test_has_explicit_top_call_detects_assignment_and_try():
    tree1 = ast.parse("rc = main()")
    assert has_explicit_top_call(tree1, "main") is True

    tree2 = ast.parse("try:\n    main()\nexcept Exception:\n    pass")
    assert has_explicit_top_call(tree2, "main") is True

    tree3 = ast.parse("if True:\n    pass\nelse:\n    main()")
    assert has_explicit_top_call(tree3, "main") is True

    tree4 = ast.parse("def helper():\n    main()\nx = 1")
    assert has_explicit_top_call(tree4, "main") is False


def test_testpy_runner_handles_utf8_symbols_and_records_input_prompts(tmp_path, monkeypatch):
    session_dir = tmp_path / "session_utf8"
    session_dir.mkdir()
    monkeypatch.setattr(testpy.tempfile, "mkdtemp", lambda **_: str(session_dir))
    run = subprocess.run

    def run_cp866(arguments, **_):
        env = os.environ.copy()
        env.pop("PYTHONIOENCODING", None)
        env.pop("PYTHONUTF8", None)
        return run(arguments, input="Alice\nq\n", capture_output=True, text=True,
                   encoding="utf-8", errors="replace", env=env, timeout=10)

    monkeypatch.setattr(testpy.subprocess, "Popen", _popen_via_run(run_cp866))
    exit_code, log = testpy.run_interactive_python_test("name = input('Введите имя: ')\nprint('Привет', name)", spawn_new_console=False)
    assert exit_code == 0
    assert "Введите имя: " in log
    assert "Привет Alice" in log


def test_testpy_uses_exit_code_file_on_windows_ctrl_close(tmp_path, monkeypatch):
    session_dir = tmp_path / "ctrl_close_session"
    session_dir.mkdir()
    monkeypatch.setattr(testpy.tempfile, "mkdtemp", lambda **_: str(session_dir))
    (session_dir / "exit_code.txt").write_text("0", encoding="utf-8")
    monkeypatch.setattr(testpy.sys, "platform", "win32")
    class _FakeCtrlCloseProc:
        def __init__(self, *_a, **_kw):
            self.returncode = 3221225786

        def wait(self, timeout=None):
            return self.returncode

        def poll(self):
            return self.returncode

    monkeypatch.setattr(testpy.subprocess, "Popen", _FakeCtrlCloseProc)

    exit_code, _ = testpy.run_interactive_python_test("print('ok')", spawn_new_console=False)
    assert exit_code == 0


def test_extract_latest_python_code_ignores_bash_fenced_block():
    content = "Пример команды:\n```bash\n# comment\nx = 1\n```\nВот так."
    assert testpy.inspect_latest_python_code([{"role": "assistant", "content": content}])[0] == ""


def test_testpy_runner_does_not_reinvoke_run_after_main_or_indirect_call(tmp_path, monkeypatch):
    real_run = subprocess.run

    def run_without_window(arguments, **kwargs):
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        return real_run(
            arguments,
            input="q\n",
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=env,
            timeout=10,
        )

    monkeypatch.setattr(testpy.subprocess, "Popen", _popen_via_run(run_without_window))

    count_file_1 = tmp_path / "run_calls.txt"
    code_with_run_helper = f"""
def run():
    with open(r"{count_file_1}", "a") as f:
        f.write("run\\n")

def main():
    run()

main()
"""
    testpy.run_interactive_python_test(code_with_run_helper, spawn_new_console=False)
    assert count_file_1.read_text(encoding="utf-8").strip().splitlines() == ["run"]

    count_file_2 = tmp_path / "indirect_main.txt"
    code_indirect = f"""
def main():
    with open(r"{count_file_2}", "a") as f:
        f.write("main\\n")

def boot():
    main()

boot()
"""
    testpy.run_interactive_python_test(code_indirect, spawn_new_console=False)
    assert count_file_2.read_text(encoding="utf-8").strip().splitlines() == ["main"]


def test_testpy_keeps_latest_run_in_snippet_and_updates_log_on_restart(tmp_path, monkeypatch):
    from w1x.ui import commands

    long_old_run = "--- Запуск #1 (код 1) ---\n" + ("старая ошибка\n" * 600)
    latest_run = "--- Запуск #2 (код 0) ---\nИТОГ_ВТОРОГО_ЗАПУСКА"
    full_log = f"{long_old_run}\n\n{latest_run}"

    monkeypatch.setattr(commands, "run_interactive_python_test", lambda _code: (0, full_log))
    msgs = [{"role": "assistant", "content": "```python\nprint(1)\n```"}]
    commands.handle_testpy_cmd("", msgs, "sys", "", can_persist=False)
    report_content = msgs[-2]["content"]
    assert "ИТОГ_ВТОРОГО_ЗАПУСКА" in report_content

    # Subprocess check: restarting Run #2 records Run #2 marker in session_log.txt immediately
    session_dir = tmp_path / "restart_session"
    session_dir.mkdir()
    runner_file = session_dir / "_runner.py"
    runner_file.write_text(
        testpy.Path(testpy.__file__).with_name("testpy_runner.py").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (session_dir / "user_script.py").write_text(
        "print('hello')\n", encoding="utf-8"
    )
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    # Enter triggers Run #2, then Ctrl+C/EOF triggers exit on Run #2 prompt or during run
    subprocess.run(
        [sys.executable, str(runner_file)],
        input="\nq\n",
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        timeout=10,
        check=False,
    )
    final_log = (session_dir / "session_log.txt").read_text(encoding="utf-8")
    assert "Запуск #1" in final_log and "Запуск #2" in final_log
    assert (session_dir / "exit_code.txt").read_text(encoding="utf-8").strip() == "0"


def test_extract_latest_python_code_stops_on_broken_latest_block(monkeypatch):
    from w1x.ui import commands

    messages = [
        {"role": "assistant", "content": "Старый код:\n```python\nprint('old working code')\n```"},
        {"role": "assistant", "content": "Сломанный блок:\n```python\ndef broken(:\n    pass\n```"},
    ]

    code, syntax_err = testpy.inspect_latest_python_code(messages)
    assert code == ""
    assert syntax_err is not None
    assert testpy.inspect_latest_python_code(messages)[0] == ""

    called = False
    monkeypatch.setattr(
        "w1x.ui.commands.run_interactive_python_test",
        lambda _c: (_ for _ in ()).throw(AssertionError("Must not execute stale code")),
    )
    res = commands.handle_testpy_cmd("", list(messages), "sys", "prev", can_persist=False)
    assert res == "prev"
    assert called is False


def test_testpy_prefers_python_fence_supports_unfenced_assign_and_masks_input(tmp_path, monkeypatch):
    msg_multi_fences = [
        {
            "role": "assistant",
            "content": "Код:\n```python\nprint(42)\n```\nОжидаемый вывод:\n```\n42\n```",
        }
    ]
    assert testpy.inspect_latest_python_code(msg_multi_fences)[0] == "print(42)"

    unfenced_assign = [{"role": "assistant", "content": "x = 2\nprint(x)"}]
    assert testpy.inspect_latest_python_code(unfenced_assign)[0] == "x = 2\nprint(x)"

    session_dir = tmp_path / "secret_input_session"
    session_dir.mkdir()
    monkeypatch.setattr(testpy.tempfile, "mkdtemp", lambda **_: str(session_dir))
    real_run = subprocess.run

    def run_secret(arguments, **_):
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        return real_run(
            arguments,
            input="SUPER_SECRET_INPUT_123\nq\n",
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=env,
            timeout=10,
        )

    monkeypatch.setattr(testpy.subprocess, "Popen", _popen_via_run(run_secret))
    rc, log = testpy.run_interactive_python_test("val = input('Token: ')\nprint('Done')", spawn_new_console=False)
    assert rc == 0
    assert "SUPER_SECRET_INPUT_123" not in log
    assert "<ввод пользователя>" in log


def test_testpy_and_help_state_unsandboxed_local_execution(tmp_path, monkeypatch):
    import io

    from rich.console import Console

    buf = io.StringIO()
    test_console = Console(file=buf, force_terminal=False, no_color=True)
    monkeypatch.setattr(testpy, "console", test_console)
    monkeypatch.setattr(testpy, "render_message", lambda *_a, **_kw: None)

    session_dir = tmp_path / "warn_session"
    session_dir.mkdir()
    monkeypatch.setattr(testpy.tempfile, "mkdtemp", lambda **_: str(session_dir))
    monkeypatch.setattr(
        testpy.subprocess,
        "Popen",
        _popen_via_run(lambda *_a, **_kw: SimpleNamespace(returncode=0)),
    )

    testpy.run_interactive_python_test("print(1)", spawn_new_console=False)
    assert "без песочницы" in buf.getvalue()

    help_buf = io.StringIO()
    session_views.print_help(console=Console(file=help_buf, force_terminal=False, no_color=True))
    assert "без песочницы" in help_buf.getvalue()


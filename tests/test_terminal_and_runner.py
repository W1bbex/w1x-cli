"""Регрессионные тесты терминального ввода, UI-меню, раннера testpy и целостности памяти."""
import ast
import os
import subprocess
import sys
import threading
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from prompt_toolkit.auto_suggest import Suggestion
from prompt_toolkit.document import Document
from prompt_toolkit.formatted_text import HTML

from w1x import (
    catalog_ui,
    config,
    hardware,
    key_input,
    memory,
    models_ui,
    prompts,
    session,
    terminal,
    testpy,
)
from w1x.prompts import SlashCommandAutoSuggest, _format_prompt_for_input, submit_message
from w1x.testpy import has_explicit_top_call, is_valid_python
from w1x.tools import python_runner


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


def test_ctrl_s_uses_session_state_undo_and_updates_last_response(monkeypatch):
    state = session.SessionState(
        model="demo",
        system_prompt="sys",
        messages=[
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "вопрос 1"},
            {"role": "assistant", "content": "ответ 1"},
        ],
        last_response="ответ 1",
    )
    persisted = []
    prompts.bind_session_state(state, persist_fn=lambda sp, msgs: persisted.append((sp, list(msgs))))
    buf = SimpleNamespace(text="", cursor_position=0)
    event = SimpleNamespace(app=SimpleNamespace(current_buffer=buf))

    prompts.undo_and_restore_prompt(event)
    assert buf.text == "вопрос 1"
    assert state.last_response == ""
    assert len(state.messages) == 1
    assert len(persisted) == 1


def test_prompt_session_proxy_falls_back_to_input_when_non_tty_or_no_console(monkeypatch):
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    assert prompts._create_prompt_session(with_repl_bindings=True) is None

    class NoConsoleScreenBufferError(Exception):
        pass

    class FakeSession:
        def prompt(self, *args, **kwargs):
            raise NoConsoleScreenBufferError("no console")

    proxy = prompts._SessionProxy(lambda: FakeSession())  # type: ignore[arg-type, return-value]
    monkeypatch.setattr("builtins.input", lambda prompt_text="": f"read:{prompt_text}")
    out = proxy.prompt("Ты > ")
    assert out == "read:Ты > "


def test_unix_csi_parser_consumes_full_f5_and_ctrl_arrow_sequences(monkeypatch):
    seq = iter([b"\x1b", b"[", b"1", b"5", b"~", b"2"])
    monkeypatch.setattr(os, "name", "posix")
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdin, "fileno", lambda: 0)
    monkeypatch.setattr(key_input, "_UNIX_RAW_DEPTH", 1)
    monkeypatch.setattr(key_input, "_read_unix_byte", lambda fd, sel, timeout=0.02: next(seq, b""))
    monkeypatch.setitem(sys.modules, "select", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "termios", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "tty", SimpleNamespace())

    first = key_input.poll_key_crossplatform()
    second = key_input.poll_key_crossplatform()
    assert first is None
    assert second == "2"


def test_models_ui_handles_unicode_digits_pgdn_and_non_interactive_empty(monkeypatch):
    panel = models_ui.render_models_panel([], 0, set(), interactive=False)
    assert panel.subtitle is None
    assert "Нет установленных моделей" in str(panel.renderable)

    prompts_iter = iter(["2", "²", "0"])
    monkeypatch.setattr(models_ui.secondary_session, "prompt", lambda *a, **kw: next(prompts_iter))
    monkeypatch.setattr(models_ui, "load_user_config_with_status", lambda: ({"keep_alive_minutes": True, "context_tokens": 8192}, True))
    printed = []
    monkeypatch.setattr(models_ui.console, "print", lambda *a, **kw: printed.append(" ".join(str(x) for x in a)))

    changed = models_ui.interactive_config_menu()
    assert changed is False
    assert any("целое неотрицательное" in p for p in printed)

    many = [f"m{i}:4b" for i in range(15)]
    monkeypatch.setattr(models_ui.models_mod, "get_installed_models_with_status", lambda **_kw: (many, None))
    monkeypatch.setattr(models_ui, "vram_models", lambda: set())
    monkeypatch.setattr(models_ui, "save_last_model", lambda _: True)
    nav = iter(["END", "UP", "ENTER"])
    monkeypatch.setattr(models_ui, "poll_key_crossplatform", lambda: next(nav, "EXIT"))
    chosen = models_ui.choose_model(current="m0:4b")
    assert chosen == "m14:4b"


def test_first_time_setup_wizard_recovers_other_downloaded_model(monkeypatch):
    monkeypatch.setattr(catalog_ui, "interactive_model_catalog", lambda: "bad:model")
    monkeypatch.setattr(
        catalog_ui.GLOBAL_PULL_MANAGER,
        "get_task_snapshot",
        lambda name: {"status": "error", "error_msg": "404", "percentage": 0.0, "speed": "", "status_msg": "", "completed_bytes": 0, "total_bytes": 0},
    )
    monkeypatch.setattr(catalog_ui, "wait_for_download_queue", lambda: None)
    monkeypatch.setattr(catalog_ui.GLOBAL_PULL_MANAGER, "get_installed", lambda: {"good:4b"})
    monkeypatch.setattr(catalog_ui, "load_user_config_with_status", lambda: ({}, True))
    saved = []
    monkeypatch.setattr(catalog_ui, "save_user_config", lambda cfg: saved.append(dict(cfg)) or True)

    selected = catalog_ui.first_time_setup_wizard()
    assert selected == "good:4b"
    assert saved and saved[-1]["default_model"] == "good:4b"


def test_hardware_x86_macos_does_not_treat_cpu_brand_as_gpu(monkeypatch):
    monkeypatch.setattr(hardware.sys, "platform", "darwin")
    monkeypatch.setattr(hardware.platform, "machine", lambda: "x86_64")

    def fake_check_output(cmd, **kwargs):
        if cmd[0] == "sysctl" and cmd[-1] == "hw.memsize":
            return str(16 * 1024**3)
        if cmd[0] == "sysctl" and cmd[-1] == "machdep.cpu.brand_string":
            return "Intel(R) Core(TM) i9-9980HK"
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(hardware.subprocess, "check_output", fake_check_output)
    hw = hardware.detect_hardware()
    assert hw["gpu_name"] == "Не определена"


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
    extracted = testpy.extract_latest_python_code([{"role": "assistant", "content": unfenced}])
    assert "except ValueError:" in extracted
    assert "else:" in extracted


def test_python_runner_handles_trailing_newline_in_inputs(monkeypatch):
    captured_inputs = []

    def fake_sub_run(*args, **kwargs):
        captured_inputs.append(kwargs.get("input"))
        return SimpleNamespace(returncode=0, stdout=b"ok", stderr=b"")

    monkeypatch.setattr(python_runner.secondary_session, "prompt", lambda *a, **kw: "y")
    monkeypatch.setattr(python_runner.subprocess, "run", fake_sub_run)
    python_runner.run_python_code("print(input())", "test", inputs="1\n2\n")
    assert captured_inputs == [b"1\n2\n"]


def test_set_memory_migrated_skips_save_when_config_unreadable(tmp_path, monkeypatch):
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text("{broken json", encoding="utf-8")
    monkeypatch.setattr(config, "CONFIG_FILE_PATH", cfg_file)
    memory.set_memory_migrated()
    assert cfg_file.read_text(encoding="utf-8") == "{broken json"


def test_is_multiline_paste_event_ignores_empty_queue(monkeypatch):
    monkeypatch.setattr(prompts, "_last_paste_burst_time", 0.0)
    event = SimpleNamespace(app=SimpleNamespace(key_processor=SimpleNamespace(input_queue=[]), input=None))
    assert prompts._is_multiline_paste_event(event) is False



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
    exit_code, log = testpy.run_interactive_python_test(code)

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

    exit_code, log = testpy.run_interactive_python_test("print('crash')")
    assert exit_code == 42


def test_run_with_spinner_joins_thread_and_calls_on_interrupt(monkeypatch):
    release_worker = threading.Event()
    interrupted = threading.Event()
    worker_finished = threading.Event()

    def slow_work():
        release_worker.wait(timeout=2.0)
        worker_finished.set()
        return "done"

    def on_interrupt():
        interrupted.set()
        release_worker.set()

    monkeypatch.setattr(terminal.time, "sleep", MagicMock(side_effect=KeyboardInterrupt))

    with pytest.raises(KeyboardInterrupt):
        terminal.run_with_spinner("Working...", slow_work, on_interrupt=on_interrupt)

    assert interrupted.is_set()
    assert worker_finished.is_set()


def test_poll_key_unix_handles_partial_escape_and_ctrl_keys(monkeypatch):
    def run_sequence(byte_chunks):
        queue = list(byte_chunks)

        fake_select = types.SimpleNamespace(
            select=lambda r, w, x, timeout=0: ([r[0]] if queue and queue[0] is not None else [], [], [])
        )
        fake_termios = types.SimpleNamespace(
            TCSADRAIN=0,
            tcgetattr=lambda fd: [0],
            tcsetattr=lambda fd, when, attrs: None,
        )
        fake_tty = types.SimpleNamespace(setraw=lambda fd: None)

        def fake_read(fd, n):
            item = queue.pop(0)
            if item is None:
                return b""
            return item

        monkeypatch.setitem(sys.modules, "select", fake_select)
        monkeypatch.setitem(sys.modules, "termios", fake_termios)
        monkeypatch.setitem(sys.modules, "tty", fake_tty)
        monkeypatch.setattr(key_input.os, "read", fake_read)
        fake_stdin = types.SimpleNamespace(isatty=lambda: True, fileno=lambda: 0)
        monkeypatch.setattr(key_input.sys, "stdin", fake_stdin)
        return key_input._poll_key_unix()

    assert run_sequence([b"\x1b", b"[", None]) is None
    assert run_sequence([b"\x1b", b"[", b"A"]) == "UP"
    assert run_sequence([b"\x03"]) == "EXIT"
    assert run_sequence([b"\x11"]) == "EXIT"
    assert run_sequence([b"\xb2"]) is None


def test_secondary_session_isolated_from_repl_bindings(monkeypatch):
    from prompt_toolkit.application.current import create_app_session
    from prompt_toolkit.input.defaults import DummyInput
    from prompt_toolkit.output.defaults import DummyOutput

    monkeypatch.setattr(prompts.sys, "stdin", SimpleNamespace(isatty=lambda: True))
    with create_app_session(input=DummyInput(), output=DummyOutput()):
        sec = prompts._create_prompt_session(with_repl_bindings=False)
    assert sec is not None
    assert sec.completer is None
    assert sec.auto_suggest is None
    sec_keys = {tuple(b.keys) for b in sec.key_bindings.bindings} if sec.key_bindings else set()
    assert ("c-s",) not in sec_keys
    assert ("c-q",) not in sec_keys


def test_ctrl_s_keeps_lone_assistant_message(monkeypatch):
    messages = [{"role": "assistant", "content": "only assistant"}]
    state = session.SessionState(model="demo", system_prompt="sys", messages=messages)
    prompts.bind_session_state(state)
    event = types.SimpleNamespace(
        app=types.SimpleNamespace(
            current_buffer=types.SimpleNamespace(text="", cursor_position=0)
        )
    )
    prompts.undo_and_restore_prompt(event)
    assert len(messages) == 1
    assert messages[0]["role"] == "assistant"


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
    assert testpy.extract_latest_python_code(messages) == "print('ok')"


def test_run_python_code_uses_devnull_when_no_inputs(monkeypatch):
    monkeypatch.setattr(python_runner.secondary_session, "prompt", lambda *a, **kw: "y")

    calls = []
    real_run = subprocess.run

    def spying_run(*args, **kwargs):
        calls.append({"input": kwargs.get("input"), "stdin": kwargs.get("stdin")})
        return real_run(*args, **kwargs)

    monkeypatch.setattr(python_runner.subprocess, "run", spying_run)

    eof_result = python_runner.run_python_code(
        "input('name: ')",
        purpose="verify immediate EOFError without blocking",
        inputs="",
    )
    assert calls[0] == {"input": None, "stdin": subprocess.DEVNULL}
    assert "EOFError" in eof_result

    ok_result = python_runner.run_python_code(
        "print(input())",
        purpose="verify provided stdin delivery",
        inputs="42",
    )
    assert calls[1] == {"input": b"42\n", "stdin": None}
    assert "42" in ok_result


def test_terminal_undo_uses_injected_callback(monkeypatch):
    saved = []

    def fake_save(system_prompt, messages):
        saved.append((system_prompt, list(messages)))

    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
    ]
    state = session.SessionState(model="demo", system_prompt="sys", messages=messages)
    prompts.bind_session_state(state, persist_fn=fake_save)
    buf = types.SimpleNamespace(text="", cursor_position=0)
    event = types.SimpleNamespace(app=types.SimpleNamespace(current_buffer=buf))

    try:
        prompts.undo_and_restore_prompt(event)
    finally:
        prompts.bind_session_state(None)

    assert buf.text == "hello"
    assert len(messages) == 1
    assert saved == [("sys", [{"role": "system", "content": "sys"}])]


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
            input="q\\n",
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=env,
            timeout=10,
        )

    monkeypatch.setattr(testpy.subprocess, "Popen", _popen_via_run(run_without_window))
    exit_code, log = testpy.run_interactive_python_test(code)
    assert count_file.exists()
    assert count_file.read_text(encoding="utf-8").strip().splitlines() == ["call"]


def test_terminal_raw_and_cooked_modes(monkeypatch):
    calls = []
    fake_termios = MagicMock()
    fake_tty = MagicMock()
    fake_termios.tcgetattr.return_value = ["dummy_attrs"]
    fake_termios.TCSADRAIN = 1

    def fake_setraw(fd):
        calls.append(("setraw", fd))

    def fake_tcsetattr(fd, when, attrs):
        calls.append(("tcsetattr", fd, attrs))

    fake_tty.setraw = fake_setraw
    fake_termios.tcsetattr = fake_tcsetattr

    monkeypatch.setattr(os, "name", "posix")
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdin, "fileno", lambda: 0)
    monkeypatch.setitem(sys.modules, "termios", fake_termios)
    monkeypatch.setitem(sys.modules, "tty", fake_tty)

    with key_input.raw_terminal_mode():
        assert key_input._UNIX_RAW_DEPTH == 1
        with key_input.cooked_terminal_mode():
            assert ("tcsetattr", 0, ["dummy_attrs"]) in calls
    assert key_input._UNIX_RAW_DEPTH == 0
    assert calls[-1] == ("tcsetattr", 0, ["dummy_attrs"])


def test_slash_command_autosuggest_and_submit_exact_command():
    suggest = SlashCommandAutoSuggest()
    doc_prefix = Document("/mode", 5)
    s_prefix = suggest.get_suggestion(None, doc_prefix)
    assert s_prefix is not None
    assert s_prefix.text in {"l", "ls"}

    doc_exact = Document("/model", 6)
    assert suggest.get_suggestion(None, doc_exact) is None

    class FakeBuffer:
        def __init__(self, text: str, suggestion_text: str | None = None):
            self.text = text
            self.document = Document(text, len(text))
            self.complete_state = None
            self.suggestion = Suggestion(suggestion_text) if suggestion_text else None
            self.inserted: list[str] = []
            self.handled = False

        def insert_text(self, t: str) -> None:
            self.inserted.append(t)

        def validate_and_handle(self) -> None:
            self.handled = True

    buf_exact = FakeBuffer("/model", "s")
    event = types.SimpleNamespace(
        current_buffer=buf_exact,
        app=types.SimpleNamespace(key_processor=None, input=None),
    )
    submit_message(event)
    assert buf_exact.handled is True
    assert buf_exact.inserted == []

    buf_partial = FakeBuffer("/mode", "l")
    event.current_buffer = buf_partial
    submit_message(event)
    assert buf_partial.handled is False
    assert buf_partial.inserted == ["l"]


def test_poll_key_crossplatform_non_tty_returns_exit(monkeypatch):
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    assert key_input.poll_key_crossplatform() == "EXIT"


def test_run_interactive_python_test_handles_signals_and_errors(monkeypatch):
    def fake_interrupt(*args, **kwargs):
        raise KeyboardInterrupt()

    monkeypatch.setattr(testpy.subprocess, "Popen", fake_interrupt)
    code, log = testpy.run_interactive_python_test("print('hello')")
    assert code == 130
    assert "прервано пользователем" in log

    def fake_oserror(*args, **kwargs):
        raise OSError("Permission denied")

    monkeypatch.setattr(testpy.subprocess, "Popen", fake_oserror)
    code_err, log_err = testpy.run_interactive_python_test("print('hello')")
    assert code_err == 1
    assert "Не удалось запустить процесс" in log_err


def test_python_runner_preview_handles_zero_input(monkeypatch):
    rendered = []
    monkeypatch.setattr(python_runner, "render_message", lambda msg, role=None: rendered.append(msg))
    monkeypatch.setattr(python_runner.secondary_session, "prompt", lambda *args, **kwargs: "n")

    python_runner.run_python_code("print('ok')", "проверка", inputs=0)  # type: ignore[arg-type]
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


def test_prompts_session_proxy_plain_text_fallback():
    plain = _format_prompt_for_input(HTML("<b><ansigreen>Ты › </ansigreen></b>"))
    assert "Ты ›" in plain
    assert "<b>" not in plain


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
    exit_code, log = testpy.run_interactive_python_test("name = input('Введите имя: ')\nprint('Привет', name)")
    assert exit_code == 0
    assert "Введите имя: " in log
    assert "Привет Alice" in log


def test_testpy_uses_exit_code_file_on_windows_ctrl_close(tmp_path, monkeypatch):
    session_dir = tmp_path / "ctrl_close_session"
    session_dir.mkdir()
    monkeypatch.setattr(testpy.tempfile, "mkdtemp", lambda **_: str(session_dir))
    (session_dir / "exit_code.txt").write_text("0", encoding="utf-8")
    monkeypatch.setattr(testpy.sys, "platform", "win32")
    fake_proc = subprocess.CompletedProcess(args=["python", "runner.py"], returncode=3221225786)
    monkeypatch.setattr(testpy.subprocess, "run", lambda *args, **kwargs: fake_proc)

    exit_code, _ = testpy.run_interactive_python_test("print('ok')")
    assert exit_code == 0


def test_extract_latest_python_code_ignores_bash_fenced_block():
    content = "Пример команды:\n```bash\n# comment\nx = 1\n```\nВот так."
    assert testpy.extract_latest_python_code([{"role": "assistant", "content": content}]) == ""


def test_key_input_handles_none_stdin(monkeypatch):
    monkeypatch.setattr(key_input.sys, "stdin", None)
    assert key_input.poll_key_crossplatform() == "EXIT"
    with key_input.raw_terminal_mode():
        pass
    with key_input.cooked_terminal_mode():
        pass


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
    testpy.run_interactive_python_test(code_with_run_helper)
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
    testpy.run_interactive_python_test(code_indirect)
    assert count_file_2.read_text(encoding="utf-8").strip().splitlines() == ["main"]


def test_testpy_keeps_latest_run_in_snippet_and_updates_log_on_restart(tmp_path, monkeypatch):
    from w1x import commands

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
        testpy.Path(testpy.__file__).with_name("_testpy_runner.py").read_text(encoding="utf-8"),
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
    from w1x import commands

    messages = [
        {"role": "assistant", "content": "Старый код:\n```python\nprint('old working code')\n```"},
        {"role": "assistant", "content": "Сломанный блок:\n```python\ndef broken(:\n    pass\n```"},
    ]

    code, syntax_err = testpy.inspect_latest_python_code(messages)
    assert code == ""
    assert syntax_err is not None
    assert testpy.extract_latest_python_code(messages) == ""

    called = False
    monkeypatch.setattr(
        "w1x.app.run_interactive_python_test",
        lambda _c: (_ for _ in ()).throw(AssertionError("Must not execute stale code")),
    )
    res = commands.handle_testpy_cmd("", list(messages), "sys", "prev", can_persist=False)
    assert res == "prev"
    assert called is False


def test_ctrl_x_cuts_real_prompt_toolkit_selection_and_preserves_on_error(monkeypatch):
    from prompt_toolkit.buffer import Buffer
    from prompt_toolkit.selection import SelectionType

    buf = Buffer(document=Document("ABCDEF", cursor_position=1))
    buf.start_selection(SelectionType.CHARACTERS)
    buf.cursor_position = 4  # selects "BCD"

    bells: list[bool] = []
    copied: list[str] = []
    event = SimpleNamespace(
        app=SimpleNamespace(
            current_buffer=buf,
            output=SimpleNamespace(bell=lambda: bells.append(True)),
        )
    )

    # 1. Clipboard failure must preserve both text and selection
    monkeypatch.setattr(
        prompts,
        "copy_to_clipboard",
        lambda _text: (_ for _ in ()).throw(RuntimeError("clipboard unavailable")),
    )
    prompts.cut_selection_to_clipboard(event)
    assert buf.text == "ABCDEF"
    assert buf.selection_state is not None
    assert bells == [True]

    # 2. Clipboard success must actually cut "BCD" leaving "AEF"
    monkeypatch.setattr(prompts, "copy_to_clipboard", lambda text: copied.append(text))
    prompts.cut_selection_to_clipboard(event)
    assert copied == ["BCD"]
    assert buf.text == "AEF"
    assert buf.selection_state is None


def test_testpy_prefers_python_fence_supports_unfenced_assign_and_masks_input(tmp_path, monkeypatch):
    msg_multi_fences = [
        {
            "role": "assistant",
            "content": "Код:\n```python\nprint(42)\n```\nОжидаемый вывод:\n```\n42\n```",
        }
    ]
    assert testpy.extract_latest_python_code(msg_multi_fences) == "print(42)"

    unfenced_assign = [{"role": "assistant", "content": "x = 2\nprint(x)"}]
    assert testpy.extract_latest_python_code(unfenced_assign) == "x = 2\nprint(x)"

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
    rc, log = testpy.run_interactive_python_test("val = input('Token: ')\nprint('Done')")
    assert rc == 0
    assert "SUPER_SECRET_INPUT_123" not in log
    assert "<ввод пользователя>" in log


def test_enter_cbreak_clears_ixon_flow_control():
    from w1x import key_input

    class _FakeTty:
        def __init__(self) -> None:
            self.cbreak_fds: list[int] = []

        def setcbreak(self, fd: int) -> None:
            self.cbreak_fds.append(fd)

    class _FakeTermios:
        IXON = 0x0400
        TCSADRAIN = 1

        def __init__(self) -> None:
            self.attrs = [self.IXON | 0x0001, 0]
            self.set_calls: list[tuple[int, int, list[int]]] = []

        def tcgetattr(self, _fd: int) -> list[int]:
            return list(self.attrs)

        def tcsetattr(self, fd: int, when: int, attrs: list[int]) -> None:
            self.set_calls.append((fd, when, list(attrs)))

    tty_mod = _FakeTty()
    termios_mod = _FakeTermios()
    key_input._enter_cbreak_without_flow_control(0, termios_mod, tty_mod)
    assert tty_mod.cbreak_fds == [0]
    assert termios_mod.set_calls
    assert (termios_mod.set_calls[0][2][0] & _FakeTermios.IXON) == 0


def test_poll_key_unix_handles_slow_arrow_escape_sequence(monkeypatch):
    import sys
    from types import SimpleNamespace

    from w1x import key_input

    seen_timeouts: list[float] = []
    chunks = iter([b"\x1b", b"[", b"B"])

    def fake_select(rlist, _w, _e, timeout=None):
        seen_timeouts.append(float(timeout or 0.0))
        return (rlist, [], [])

    monkeypatch.setattr(key_input, "_stdin_is_tty", lambda: True)
    monkeypatch.setattr(key_input, "_UNIX_RAW_DEPTH", 1)
    monkeypatch.setitem(sys.modules, "select", SimpleNamespace(select=fake_select))
    monkeypatch.setitem(
        sys.modules,
        "termios",
        SimpleNamespace(tcgetattr=lambda _fd: [0], tcsetattr=lambda *_a: None, TCSADRAIN=1, IXON=0x0400),
    )
    monkeypatch.setitem(sys.modules, "tty", SimpleNamespace(setcbreak=lambda _fd: None))
    monkeypatch.setattr(sys.stdin, "fileno", lambda: 0)
    monkeypatch.setattr(key_input.os, "read", lambda _fd, _n: next(chunks))

    assert key_input._poll_key_unix() == "DOWN"
    assert len(seen_timeouts) >= 2
    assert all(t >= 0.09 for t in seen_timeouts[1:])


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
        "run",
        lambda *_a, **_kw: SimpleNamespace(returncode=0),
    )

    testpy.run_interactive_python_test("print(1)")
    assert "без песочницы" in buf.getvalue()

    help_buf = io.StringIO()
    session.print_help(console=Console(file=help_buf, force_terminal=False, no_color=True))
    assert "без песочницы" in help_buf.getvalue()

"""Регрессионные тесты терминального ввода, UI-меню, раннера testpy и целостности памяти."""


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

from w1x import config
from w1x.core import hardware, session
from w1x.storage import memory
from w1x.ui import catalog_ui, key_input, models_ui, prompts, terminal, testpy
from w1x.ui.prompts import SlashCommandAutoSuggest, submit_message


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
    monkeypatch.setattr(key_input._UNIX_STATE, "raw_depth", 1)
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


def test_set_memory_migrated_skips_save_when_config_unreadable(tmp_path, monkeypatch):
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text("{broken json", encoding="utf-8")
    monkeypatch.setattr(config, "CONFIG_FILE_PATH", cfg_file)
    memory.set_memory_migrated()
    assert cfg_file.read_text(encoding="utf-8") == "{broken json"


def test_is_multiline_paste_event_ignores_empty_queue(monkeypatch):
    prompts.reset_paste_burst_state()
    event = SimpleNamespace(app=SimpleNamespace(key_processor=SimpleNamespace(input_queue=[]), input=None))
    assert prompts._is_multiline_paste_event(event) is False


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
        assert key_input._UNIX_STATE.raw_depth == 1
        with key_input.cooked_terminal_mode():
            assert ("tcsetattr", 0, ["dummy_attrs"]) in calls
    assert key_input._UNIX_STATE.raw_depth == 0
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
    code, log = testpy.run_interactive_python_test("print('hello')", spawn_new_console=False)
    assert code == 130
    assert "прервано пользователем" in log

    def fake_oserror(*args, **kwargs):
        raise OSError("Permission denied")

    monkeypatch.setattr(testpy.subprocess, "Popen", fake_oserror)
    code_err, log_err = testpy.run_interactive_python_test("print('hello')", spawn_new_console=False)
    assert code_err == 1
    assert "Не удалось запустить процесс" in log_err


def test_prompts_session_proxy_plain_text_fallback(monkeypatch):
    captured: list[str] = []
    monkeypatch.setattr(prompts, "get_session", lambda: None)
    monkeypatch.setattr("builtins.input", lambda text="": captured.append(text) or "ok")
    assert prompts.session.prompt(HTML("<b><ansigreen>Ты › </ansigreen></b>")) == "ok"
    assert captured and "Ты ›" in captured[0]
    assert "<b>" not in captured[0]


def test_key_input_handles_none_stdin(monkeypatch):
    monkeypatch.setattr(key_input.sys, "stdin", None)
    assert key_input.poll_key_crossplatform() == "EXIT"
    with key_input.raw_terminal_mode():
        pass
    with key_input.cooked_terminal_mode():
        pass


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


def test_enter_cbreak_clears_ixon_flow_control():
    from w1x.ui import key_input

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

    from w1x.ui import key_input

    seen_timeouts: list[float] = []
    chunks = iter([b"\x1b", b"[", b"B"])

    def fake_select(rlist, _w, _e, timeout=None):
        seen_timeouts.append(float(timeout or 0.0))
        return (rlist, [], [])

    monkeypatch.setattr(key_input, "_stdin_is_tty", lambda: True)
    monkeypatch.setattr(key_input._UNIX_STATE, "raw_depth", 1)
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


def test_render_message_all_roles_and_streaming(monkeypatch):
    import io

    from rich.console import Console

    buf = io.StringIO()
    monkeypatch.setattr(terminal, "console", Console(file=buf, force_terminal=False, color_system=None, width=100))

    terminal.render_message("ответ", role="assistant")
    terminal.render_message("мысль", role="thinking")
    terminal.render_message("поиск", role="tool")
    terminal.render_message("ИИ ›", role="assistant_label")
    terminal.render_message("внимание", role="notice")
    terminal.render_message("обычный", role="unknown")
    terminal.render_message(None, role="unknown")
    terminal.render_message("превью", role="thinking", streaming=True, live=None)

    live_updates: list[tuple[object, bool]] = []
    fake_live = SimpleNamespace(update=lambda r, refresh=False: live_updates.append((r, refresh)))
    terminal.render_message("поток", role="assistant", streaming=True, live=fake_live)

    out = buf.getvalue()
    assert "ответ" in out
    assert "мысль" in out
    assert "Инструмент › поиск" in out
    assert "ИИ ›" in out
    assert "внимание" in out
    assert "обычный" in out
    assert "Размышляет › превью" in out
    assert len(live_updates) == 1
    assert live_updates[0][1] is True


def test_build_live_renderable_and_stream_rollback(monkeypatch):
    import io

    from rich.console import Console, Group
    from rich.panel import Panel

    assert terminal.build_live_renderable("", "") is None
    assert isinstance(terminal.build_live_renderable("думаю", ""), Panel)
    assert terminal.build_live_renderable("", "текст") is not None
    assert isinstance(terminal.build_live_renderable("думаю", "текст"), Group)

    buf = io.StringIO()
    fake_console = Console(file=buf, force_terminal=True, color_system=None, width=100)
    monkeypatch.setattr(terminal, "console", fake_console)

    live_updates: list[tuple[object, bool]] = []

    class FakeLive:
        def __init__(self, **_kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def update(self, renderable, refresh=False):
            live_updates.append((renderable, refresh))

    monkeypatch.setattr(terminal, "Live", FakeLive)
    clock = iter([100.0, 100.02, 100.20, 100.30])
    monkeypatch.setattr(terminal.time, "monotonic", lambda: next(clock))

    with terminal.live_response_stream() as update:
        update("", "")
        update("шаг", "")
        update("шаг", "мало")
        update("шаг", "готово")
    assert len(live_updates) == 2
    assert "готово" in buf.getvalue()

    live_updates.clear()
    with pytest.raises(RuntimeError, match="stream crash"):
        with terminal.live_response_stream() as update:
            update("", "частичный")
            raise RuntimeError("stream crash")
    assert live_updates[-1][1] is True
    assert str(live_updates[-1][0]) == ""


def test_render_shortcut_passthrough_and_print_stats(monkeypatch):
    import io

    from rich.console import Console

    buf = io.StringIO()
    monkeypatch.setattr(terminal, "console", Console(file=buf, force_terminal=False, color_system=None, width=100))

    terminal.render_shortcut_reply("42")
    terminal.render_shortcut_reply("12:00", tool_label="Вычисляю время")
    terminal.render_passthrough_reply("прямой ответ", label="Калькулятор ›")
    terminal.print_stats(None)
    terminal.print_stats({"source": "direct_tool", "tool_name": "calc [ok]", "total_duration": 250_000_000})
    terminal.print_stats(
        {
            "prompt_tokens": 100,
            "output_tokens": 25,
            "speed": 50.5,
            "total_duration": 2_000_000_000,
            "eval_duration": 500_000_000,
        }
    )

    out = buf.getvalue()
    assert "42" in out
    assert "Вычисляю время" in out
    assert "Калькулятор ›" in out
    assert "прямой ответ" in out
    assert "calc [ok]" in out
    assert "100 ввод + 25 ответ" in out
    assert "50.5 т/с" in out


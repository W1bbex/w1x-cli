"""Регрессионные тесты терминального ввода, UI-меню, раннера testpy и целостности памяти."""
import os
import sys
from types import SimpleNamespace

from w1x import catalog_ui, config, hardware, key_input, memory, models_ui, prompts, session, testpy
from w1x.tools import python_runner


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
    prompts.set_undo_persist_callback(lambda sp, msgs: persisted.append((sp, list(msgs))))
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
    monkeypatch.setattr(models_ui, "load_user_config", lambda: {"keep_alive_minutes": True, "context_tokens": 8192})
    printed = []
    monkeypatch.setattr(models_ui.console, "print", lambda *a, **kw: printed.append(" ".join(str(x) for x in a)))

    changed = models_ui.interactive_config_menu()
    assert changed is False
    assert any("целое неотрицательное" in p for p in printed)

    many = [f"m{i}:4b" for i in range(15)]
    monkeypatch.setattr(models_ui, "installed_models", lambda: many)
    monkeypatch.setattr(models_ui, "running_models", lambda: [])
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
    monkeypatch.setattr(catalog_ui, "load_user_config", lambda: {})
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


def test_testpy_extracts_try_except_and_runner_handles_trailing_newline(monkeypatch):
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


def test_is_multiline_paste_event_ignores_empty_queue():
    prompts._last_paste_burst_time = 0.0
    event = SimpleNamespace(app=SimpleNamespace(key_processor=SimpleNamespace(input_queue=[]), input=None))
    assert prompts._is_multiline_paste_event(event) is False

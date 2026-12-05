"""Тесты конфигурации, slash-команд, SessionState, мастера первого запуска и CLI-режима."""
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import w1x.app as w1x_app
import w1x.config as w1x_config
import w1x.models as w1x_models
import w1x.models_ui as w1x_models_ui
from w1x import config
from w1x.config import save_user_config


def test_config_save_replaces_complete_temporary_file(tmp_path, monkeypatch):
    cfg_file = tmp_path / "config.json"
    monkeypatch.setattr(w1x_config, "CONFIG_FILE_PATH", cfg_file)
    cfg_file.write_text('{"old": true}', encoding="utf-8")
    replace = Path.replace
    replacements = []

    def observe_replace(source, destination):
        assert source.parent == cfg_file.parent
        assert source != cfg_file
        assert source.name.endswith(".tmp")
        assert destination == cfg_file
        assert json.loads(cfg_file.read_text(encoding="utf-8")) == {"old": True}
        assert json.loads(source.read_text(encoding="utf-8")) == {"test_key": "test_val"}
        replacements.append(source)
        return replace(source, destination)

    monkeypatch.setattr(Path, "replace", observe_replace)

    save_user_config({"test_key": "test_val"})
    assert cfg_file.exists()
    saved = json.loads(cfg_file.read_text(encoding="utf-8"))
    assert saved.get("test_key") == "test_val"
    assert len(replacements) == 1
    assert not replacements[0].exists()


def test_config_save_preserves_previous_file_when_replacement_fails(tmp_path, monkeypatch):
    cfg_file = tmp_path / "config.json"
    original = '{"old": true}\n'
    cfg_file.write_text(original, encoding="utf-8")
    monkeypatch.setattr(w1x_config, "CONFIG_FILE_PATH", cfg_file)
    replace = MagicMock(side_effect=OSError("replacement denied"))
    monkeypatch.setattr(Path, "replace", replace)

    save_user_config({"new": True})

    replace.assert_called_once_with(cfg_file)
    assert cfg_file.read_text(encoding="utf-8") == original


def test_save_user_config_returns_boolean_and_handles_error(tmp_path, monkeypatch):
    cfg_file = tmp_path / "config.json"
    monkeypatch.setattr(w1x_config, "CONFIG_FILE_PATH", cfg_file)

    # Success case returns True
    assert w1x_config.save_user_config({"test_status": "ok"}) is True
    assert cfg_file.exists()

    # Failure case returns False honestly
    monkeypatch.setattr(Path, "replace", MagicMock(side_effect=OSError("write denied")))
    assert w1x_config.save_user_config({"test_status": "fail"}) is False


def test_interactive_config_menu_handles_ctrl_c_in_subprompts(monkeypatch):
    prompts = iter(["2", KeyboardInterrupt(), "3", EOFError(), "0"])

    def fake_prompt(*args, **kwargs):
        nxt = next(prompts)
        if isinstance(nxt, BaseException):
            raise nxt
        return nxt

    monkeypatch.setattr(w1x_models_ui, "load_user_config", lambda: {"default_model": "m", "keep_alive_minutes": 30, "context_tokens": 8192, "stats_enabled": False})
    monkeypatch.setattr(w1x_models_ui.secondary_session, "prompt", fake_prompt)

    w1x_models_ui.interactive_config_menu()
    with pytest.raises(StopIteration):
        next(prompts)


def test_run_cli_oneshot_flags_and_exit_codes(monkeypatch):
    printed = []
    monkeypatch.setattr(w1x_app.console, "print", lambda *args, **kwargs: printed.append(" ".join(str(a) for a in args)))
    monkeypatch.setattr(w1x_app, "installed_models", lambda: ["qwen3.5:4b"])

    assert w1x_app._run_cli_oneshot(["--help"]) == 0
    assert w1x_app._run_cli_oneshot(["--version"]) == 0
    assert w1x_app._run_cli_oneshot(["--unknown-flag"]) == 2
    assert w1x_app._run_cli_oneshot(["-m", "missing:tag", "привет"]) == 1


def test_first_run_wizard_skipped_on_ollama_offline(monkeypatch):
    wizard_called = False

    def fake_wizard():
        nonlocal wizard_called
        wizard_called = True
        return "qwen3.5:4b"

    monkeypatch.setattr(w1x_models_ui, "first_time_setup_wizard", fake_wizard)
    monkeypatch.setattr(w1x_app, "first_time_setup_wizard", fake_wizard)
    monkeypatch.setattr(w1x_models, "LAST_LIST_ERROR", ConnectionRefusedError("Offline"))
    monkeypatch.setattr(w1x_models, "installed_models", lambda: [])

    assert w1x_models_ui.choose_model() is None
    assert wizard_called is False

    code = w1x_app._run_cli_oneshot(["Привет"])
    assert code == 1
    assert wizard_called is False


def test_first_run_simulator_integration_with_dynamic_model_resolution(monkeypatch):
    fake_list = ["custom-model:8b"]
    monkeypatch.setattr(w1x_models, "installed_models", lambda: fake_list)

    assert w1x_app.installed_models() == fake_list
    assert w1x_models_ui.installed_models() == fake_list


def test_run_cli_oneshot_pull_exit_code_on_failure(monkeypatch):
    monkeypatch.setattr(w1x_app.GLOBAL_PULL_MANAGER, "run_cli_pull", lambda _: False)
    code = w1x_app._run_cli_oneshot(["pull", "nonexistent-model"])
    assert code == 1


def test_run_cli_oneshot_returns_130_when_generation_interrupted(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "FACTS_PATH", tmp_path / "facts.json")
    monkeypatch.setattr(config, "CHAT_DIR", tmp_path / "chats")
    monkeypatch.setattr(w1x_app, "installed_models", lambda: ["test-model:latest"])
    monkeypatch.setattr(w1x_app, "wait_for_model_ready", lambda _: None)
    monkeypatch.setattr(
        w1x_app,
        "generate_answer",
        lambda *args, **kwargs: ("Partial answer", None, True),
    )

    code = w1x_app._run_cli_oneshot(["Скажи что-нибудь"])
    assert code == 130


def test_interactive_config_menu_handles_malformed_types(monkeypatch):
    malformed_cfg = {
        "default_model": "test-m",
        "keep_alive_minutes": None,
        "context_tokens": "not-a-number",
        "stats_enabled": "maybe",
    }
    monkeypatch.setattr(w1x_models_ui, "load_user_config", lambda: malformed_cfg)
    printed = []
    monkeypatch.setattr(w1x_models_ui.console, "print", lambda *args, **kwargs: printed.extend(args))
    monkeypatch.setattr(w1x_models_ui.secondary_session, "prompt", lambda *args, **kwargs: "0")

    w1x_models_ui.interactive_config_menu()
    assert len(printed) > 0
    full_text = " ".join(str(getattr(p, "renderable", p)) for p in printed)
    assert "8192 токенов" in full_text
    assert "30 мин" in full_text
    assert "Выключена" in full_text


def test_dispatch_slash_command_syncs_session_state_after_config(monkeypatch):
    state = w1x_app._SessionState(
        model="old-model",
        system_prompt="sys",
        messages=[],
        think_mode=False,
        stats_enabled=False,
    )

    new_cfg = {
        "default_model": "new-configured-model",
        "stats_enabled": True,
    }

    monkeypatch.setattr(w1x_app, "interactive_config_menu", lambda: None)
    monkeypatch.setattr(w1x_app, "load_user_config", lambda: new_cfg)
    monkeypatch.setattr(w1x_app, "reset_all_models", lambda: None)
    monkeypatch.setattr(w1x_app, "start_background_preload", lambda _: None)
    monkeypatch.setattr(w1x_app, "print_header", lambda _: None)

    handled = w1x_app._dispatch_slash_command("/config", "", state)
    assert handled is True
    assert state.model == "new-configured-model"
    assert state.stats_enabled is True


def test_execute_chat_turn_handles_keyboard_interrupt(monkeypatch):
    state = w1x_app._SessionState(
        model="test-model",
        system_prompt="sys",
        messages=[{"role": "system", "content": "sys"}],
        think_mode=False,
        stats_enabled=False,
        last_response="",
    )

    def fake_wait(model):
        raise KeyboardInterrupt()

    monkeypatch.setattr(w1x_app, "wait_for_model_ready", fake_wait)

    # Should catch KeyboardInterrupt, mark interrupted, pop user message, and set cancelled_prompt
    w1x_app._execute_chat_turn("cancelled prompt text", retrying=False, state=state)

    assert len(state.messages) == 1
    assert state.messages[0]["role"] == "system"
    assert config.ACTIVE_SESSION_DATA.get("cancelled_prompt") == "cancelled prompt text"


def test_copy_command_syncs_with_messages_after_undo(monkeypatch):
    copied = []
    monkeypatch.setattr(w1x_app, "copy_to_clipboard", lambda text: copied.append(text))

    state = w1x_app._SessionState(
        model="test",
        system_prompt="sys",
        messages=[
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "q2"},
            {"role": "assistant", "content": "a2"},
        ],
        think_mode=False,
        stats_enabled=False,
        last_response="a2",
    )

    # Initial copy should copy a2
    w1x_app._dispatch_slash_command("/copy", "", state)
    assert copied[-1] == "a2"

    # Simulate undo removing q2 and a2
    state.messages.pop()
    state.messages.pop()

    # Now copy should dynamically copy remaining assistant message a1
    w1x_app._dispatch_slash_command("/copy", "", state)
    assert copied[-1] == "a1"


def test_run_cli_oneshot_model_flag_combinations(monkeypatch):
    printed = []
    monkeypatch.setattr(w1x_app.console, "print", lambda *args, **kwargs: printed.append(" ".join(str(a) for a in args)))
    monkeypatch.setattr(w1x_app, "installed_models", lambda **kwargs: ["qwen3.5:4b"])

    # w1x -m <model> --help should show help (exit 0)
    assert w1x_app._run_cli_oneshot(["-m", "qwen3.5:4b", "--help"]) == 0

    # w1x --model=qwen3.5:4b without question should delegate to interactive chat
    launched_model = []
    monkeypatch.setattr(w1x_app, "_run_interactive_chat", lambda m: launched_model.append(m) or 0)
    res = w1x_app._run_cli_oneshot(["--model=qwen3.5:4b"])
    assert res == 0
    assert launched_model == ["qwen3.5:4b"]


def test_get_context_tokens_validates_bool_and_lower_bound(monkeypatch):
    # Boolean value in config should fallback to 8192
    monkeypatch.setattr(config, "load_user_config", lambda: {"context_tokens": True})
    assert config.get_context_tokens() == 8192

    # Lower bound < 512 should be clamped to 512
    monkeypatch.setattr(config, "load_user_config", lambda: {"context_tokens": 128})
    assert config.get_context_tokens() == 512


def test_session_state_encapsulation_and_active_data_sync():
    state = w1x_app._SessionState(
        model="demo-model",
        system_prompt="system instruction",
        messages=[{"role": "system", "content": "system instruction"}],
    )

    # Verify auto-sync on init
    assert config.ACTIVE_SESSION_DATA["messages"] == state.messages
    assert config.ACTIVE_SESSION_DATA["system_prompt"] == "system instruction"

    # User turn and cancelled prompt handling
    state.set_cancelled_prompt("draft query")
    assert config.ACTIVE_SESSION_DATA.get("cancelled_prompt") == "draft query"
    assert state.pop_cancelled_prompt() == "draft query"
    assert config.ACTIVE_SESSION_DATA.get("cancelled_prompt") is None

    # Adding messages through state methods
    state.append_user_message("Test user question")
    assert len(state.messages) == 2
    assert config.ACTIVE_SESSION_DATA["messages"][-1]["content"] == "Test user question"

    state.append_assistant_reply("Assistant answer", None)
    assert len(state.messages) == 3
    assert state.last_response == "Assistant answer"
    assert config.ACTIVE_SESSION_DATA["messages"][-1]["content"] == "Assistant answer"

    # Undo turn
    assert state.undo_turn() is True
    assert len(state.messages) == 1
    assert state.last_response == ""
    assert config.ACTIVE_SESSION_DATA["messages"] == state.messages

    # Reset context
    state.append_user_message("Another turn")
    state.reset_context()
    assert len(state.messages) == 1
    assert state.messages[0]["content"] == "system instruction"


def test_execute_chat_turn_retry_interrupt_resilience(monkeypatch):
    state = w1x_app._SessionState(
        model="demo",
        system_prompt="sys",
        messages=[
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "первый вопрос"},
            {"role": "assistant", "content": "первый ответ"},
        ],
        last_response="первый ответ",
    )
    monkeypatch.setattr(w1x_app, "wait_for_model_ready", lambda _: None)
    monkeypatch.setattr(
        w1x_app,
        "generate_answer",
        lambda *a, **kw: ("", None, True),
    )

    w1x_app._execute_chat_turn("", retrying=True, state=state)
    assert state.pop_cancelled_prompt() == "первый вопрос"
    assert [m["role"] for m in state.messages] == ["system"]
    assert state.last_response == ""

    monkeypatch.setattr(
        w1x_app,
        "generate_answer",
        lambda *a, **kw: ("новый ответ", None, False),
    )
    w1x_app._execute_chat_turn("новый вопрос", retrying=False, state=state)
    assert [m["role"] for m in state.messages] == ["system", "user", "assistant"]
    assert state.messages[1]["content"] == "новый вопрос"
    assert state.messages[2]["content"] == "новый ответ"


def test_session_state_pop_cancelled_prompt_syncs():
    state = w1x_app._SessionState(model="demo", system_prompt="sys", messages=[])
    state.set_cancelled_prompt("prompt to restore")
    assert config.ACTIVE_SESSION_DATA["cancelled_prompt"] == "prompt to restore"

    popped = state.pop_cancelled_prompt()
    assert popped == "prompt to restore"
    assert "cancelled_prompt" not in config.ACTIVE_SESSION_DATA

    state.sync_active_data()
    assert "cancelled_prompt" not in config.ACTIVE_SESSION_DATA


def test_looks_like_launch_command_allows_code_questions():
    assert w1x_app.looks_like_launch_command("python main.py") is True
    assert w1x_app.looks_like_launch_command("Python script test.py fails with error, why?") is False
    assert w1x_app.looks_like_launch_command("Как запустить py script.py?") is False

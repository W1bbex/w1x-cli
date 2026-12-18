"""Тесты конфигурации, slash-команд, SessionState, мастера первого запуска и CLI-режима."""
import io
import json
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from rich.console import Console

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

    monkeypatch.setattr(w1x_models_ui, "load_user_config_with_status", lambda: ({"default_model": "m", "keep_alive_minutes": 30, "context_tokens": 8192, "stats_enabled": False}, True))
    monkeypatch.setattr(w1x_models_ui.secondary_session, "prompt", fake_prompt)

    w1x_models_ui.interactive_config_menu()
    with pytest.raises(StopIteration):
        next(prompts)


def test_run_cli_oneshot_flags_and_exit_codes(monkeypatch):
    from w1x import cli

    printed = []
    monkeypatch.setattr(cli.console, "print", lambda *args, **kwargs: printed.append(" ".join(str(a) for a in args)))
    monkeypatch.setattr(cli.models_mod, "get_installed_models_with_status", lambda **_kw: (["qwen3.5:4b"], None))

    assert cli.run_cli_oneshot(["--help"]) == 0
    assert cli.run_cli_oneshot(["--version"]) == 0
    assert cli.run_cli_oneshot(["--unknown-flag"]) == 2
    assert cli.run_cli_oneshot(["-m", "missing:tag", "привет"]) == 1


def test_first_run_wizard_skipped_on_ollama_offline(monkeypatch):
    from w1x import cli

    wizard_called = False

    def fake_wizard():
        nonlocal wizard_called
        wizard_called = True
        return "qwen3.5:4b"

    monkeypatch.setattr(w1x_models_ui, "first_time_setup_wizard", fake_wizard)
    monkeypatch.setattr(cli, "first_time_setup_wizard", fake_wizard)
    monkeypatch.setattr(
        w1x_models,
        "get_installed_models_with_status",
        lambda **_kw: ([], ConnectionRefusedError("Offline")),
    )

    assert w1x_models_ui.choose_model() is None
    assert wizard_called is False

    code = cli.run_cli_oneshot(["Привет"])
    assert code == 1
    assert wizard_called is False


def test_first_run_simulator_integration_with_dynamic_model_resolution(monkeypatch):
    fake_list = ["custom-model:8b"]
    monkeypatch.setattr(w1x_models, "installed_models", lambda: fake_list)

    assert w1x_app.installed_models() == fake_list
    assert w1x_models_ui.installed_models() == fake_list


def test_run_cli_oneshot_pull_exit_code_on_failure(monkeypatch):
    from w1x import cli

    monkeypatch.setattr(cli.GLOBAL_PULL_MANAGER, "run_cli_pull", lambda _: False)
    code = cli.run_cli_oneshot(["pull", "nonexistent-model"])
    assert code == 1


def test_run_cli_oneshot_returns_130_when_generation_interrupted(monkeypatch, tmp_path):
    from w1x import cli

    monkeypatch.setattr(config, "FACTS_PATH", tmp_path / "facts.json")
    monkeypatch.setattr(config, "CHAT_DIR", tmp_path / "chats")
    code = cli.run_cli_oneshot(
        ["Скажи что-нибудь"],
        installed_models_fn=lambda: ["test-model:latest"],
        wait_for_model_ready_fn=lambda _: None,
        generate_answer_fn=lambda *args, **kwargs: ("Partial answer", None, True),
    )
    assert code == 130


def test_interactive_config_menu_handles_malformed_types(monkeypatch):
    malformed_cfg = {
        "default_model": "test-m",
        "keep_alive_minutes": None,
        "context_tokens": "not-a-number",
        "stats_enabled": "maybe",
    }
    monkeypatch.setattr(w1x_models_ui, "load_user_config_with_status", lambda: (malformed_cfg, True))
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
    from w1x import commands

    state = w1x_app.SessionState(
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

    deps = commands.CommandDeps(
        interactive_config_menu_fn=lambda: None,
        load_user_config_fn=lambda: new_cfg,
        reset_all_models_fn=lambda **_kw: None,
        start_background_preload_fn=lambda _: None,
        print_header_fn=lambda _: None,
    )

    handled = commands.dispatch_slash_command("/config", "", state, deps=deps)
    assert handled is True
    assert state.model == "new-configured-model"
    assert state.stats_enabled is True


def test_execute_chat_turn_handles_keyboard_interrupt(monkeypatch):
    state = w1x_app.SessionState(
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
    assert state.cancelled_prompt == "cancelled prompt text"


def test_copy_command_syncs_with_messages_after_undo(monkeypatch):
    from w1x import commands

    copied = []
    deps = commands.CommandDeps(copy_to_clipboard_fn=lambda text: copied.append(text))

    state = w1x_app.SessionState(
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
    commands.dispatch_slash_command("/copy", "", state, deps=deps)
    assert copied[-1] == "a2"

    # Simulate undo removing q2 and a2
    state.messages.pop()
    state.messages.pop()

    # Now copy should dynamically copy remaining assistant message a1
    commands.dispatch_slash_command("/copy", "", state, deps=deps)
    assert copied[-1] == "a1"


def test_run_cli_oneshot_model_flag_combinations(monkeypatch):
    from w1x import cli

    printed = []
    monkeypatch.setattr(cli.console, "print", lambda *args, **kwargs: printed.append(" ".join(str(a) for a in args)))

    # w1x -m <model> --help should show help (exit 0)
    assert cli.run_cli_oneshot(["-m", "qwen3.5:4b", "--help"]) == 0

    # w1x --model=qwen3.5:4b without question should delegate to interactive chat
    launched_model = []
    res = cli.run_cli_oneshot(
        ["--model=qwen3.5:4b"],
        installed_models_fn=lambda: ["qwen3.5:4b"],
        run_interactive_fn=lambda m: launched_model.append(m) or 0,
    )
    assert res == 0
    assert launched_model == ["qwen3.5:4b"]


def test_get_context_tokens_validates_bool_and_lower_bound(monkeypatch):
    # Boolean value in config should fallback to 8192
    monkeypatch.setattr(config, "load_user_config", lambda: {"context_tokens": True})
    assert config.get_context_tokens() == 8192

    # Lower bound < 512 should be clamped to 512
    monkeypatch.setattr(config, "load_user_config", lambda: {"context_tokens": 128})
    assert config.get_context_tokens() == 512


def test_session_state_encapsulation():
    state = w1x_app.SessionState(
        model="demo-model",
        system_prompt="system instruction",
        messages=[{"role": "system", "content": "system instruction"}],
    )

    assert state.system_prompt == "system instruction"

    # User turn and cancelled prompt handling
    state.set_cancelled_prompt("draft query")
    assert state.cancelled_prompt == "draft query"
    assert state.pop_cancelled_prompt() == "draft query"
    assert state.cancelled_prompt == ""

    # Adding messages through state methods
    state.append_user_message("Test user question")
    assert len(state.messages) == 2
    assert state.messages[-1]["content"] == "Test user question"

    state.append_assistant_reply("Assistant answer", None)
    assert len(state.messages) == 3
    assert state.last_response == "Assistant answer"
    assert state.messages[-1]["content"] == "Assistant answer"

    # Undo turn
    assert state.undo_turn() is True
    assert len(state.messages) == 1
    assert state.last_response == ""

    # Reset context
    state.append_user_message("Another turn")
    state.reset_context()
    assert len(state.messages) == 1
    assert state.messages[0]["content"] == "system instruction"


def test_execute_chat_turn_retry_interrupt_resilience(monkeypatch):
    state = w1x_app.SessionState(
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
    assert [m["role"] for m in state.messages] == ["system", "user", "assistant"]
    assert state.messages[1]["content"] == "первый вопрос"
    assert state.messages[2]["content"] == "первый ответ"
    assert state.last_response == "первый ответ"

    state_unanswered = w1x_app.SessionState(
        model="demo",
        system_prompt="sys",
        messages=[
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "отменённый вопрос"},
        ],
    )
    w1x_app._execute_chat_turn("", retrying=True, state=state_unanswered)
    assert not state_unanswered.pop_cancelled_prompt()
    assert [m["role"] for m in state_unanswered.messages] == ["system", "user"]

    monkeypatch.setattr(
        w1x_app,
        "generate_answer",
        lambda *a, **kw: ("новый ответ", None, False),
    )
    w1x_app._execute_chat_turn("новый вопрос", retrying=False, state=state_unanswered)
    assert [m["role"] for m in state_unanswered.messages] == ["system", "user", "assistant"]
    assert state_unanswered.messages[1]["content"] == "новый вопрос"
    assert state_unanswered.messages[2]["content"] == "новый ответ"


def test_session_state_pop_cancelled_prompt():
    state = w1x_app.SessionState(model="demo", system_prompt="sys", messages=[])
    state.set_cancelled_prompt("prompt to restore")
    assert state.cancelled_prompt == "prompt to restore"

    popped = state.pop_cancelled_prompt()
    assert popped == "prompt to restore"
    assert state.cancelled_prompt == ""
    assert state.pop_cancelled_prompt() == ""


def test_looks_like_launch_command_allows_code_questions():
    assert w1x_app.looks_like_launch_command("python main.py") is True
    assert w1x_app.looks_like_launch_command("Python script test.py fails with error, why?") is False
    assert w1x_app.looks_like_launch_command("Как запустить py script.py?") is False


def test_run_cli_oneshot_download_alias_and_model_tags_with_substrings(monkeypatch):
    from w1x import cli

    pulled: list[list[str]] = []
    monkeypatch.setattr(w1x_app.GLOBAL_PULL_MANAGER, "run_cli_pull", lambda m: pulled.append(m) or True)

    assert cli.run_cli_oneshot(["download", "qwen3.5:4b"]) == 0
    assert cli.run_cli_oneshot(["pull", "markdown:latest"]) == 0
    assert cli.run_cli_oneshot(["pull", "show-model:7b"]) == 0
    assert pulled == [["qwen3.5:4b"], ["markdown:latest"], ["show-model:7b"]]

    asked: list[str] = []
    rc = cli.run_cli_oneshot(
        ["pull", "как", "скачать", "модель"],
        installed_models_fn=lambda: ["qwen3.5:4b"],
        wait_for_model_ready_fn=lambda _: None,
        generate_answer_fn=lambda _m, msgs, **_kw: (asked.append(msgs[-1]["content"]) or "ok", None, False),
    )
    assert rc == 0
    assert asked == ["pull как скачать модель"]


def test_run_cli_oneshot_escapes_markup_in_errors_and_handles_quoted_negative(monkeypatch):
    from w1x import cli

    buf = io.StringIO()
    monkeypatch.setattr(cli, "console", Console(file=buf, force_terminal=False, color_system=None))

    rc = cli.run_cli_oneshot(
        ["hello"],
        installed_models_fn=lambda: ["qwen3.5:4b"],
        wait_for_model_ready_fn=lambda _: None,
        generate_answer_fn=lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("bad [unclosed markup")),
    )
    assert rc == 1
    assert "bad [unclosed markup" in buf.getvalue()

    assert cli.run_cli_oneshot(["-m", "   ", "hi"]) == 2

    prompts: list[str] = []
    rc_math = cli.run_cli_oneshot(
        ["-5 + 10"],
        installed_models_fn=lambda: ["qwen3.5:4b"],
        wait_for_model_ready_fn=lambda _: None,
        generate_answer_fn=lambda _m, msgs, **_kw: (prompts.append(msgs[-1]["content"]) or "5", None, False),
    )
    assert rc_math == 0
    assert prompts == ["-5 + 10"]


def test_atomic_write_text_cleans_tmp_on_unicode_encode_error(tmp_path):
    target = tmp_path / "bad.txt"
    with pytest.raises(UnicodeEncodeError):
        config.atomic_write_text(target, "unpaired surrogate \ud800")
    assert list(tmp_path.glob("*.tmp")) == []


def test_config_ignores_null_overrides_and_bool_keep_alive(tmp_path, monkeypatch):
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(
        json.dumps({"default_model": None, "keep_alive_minutes": True, "stats_enabled": "false"}),
        encoding="utf-8",
    )
    monkeypatch.setattr(config, "CONFIG_FILE_PATH", cfg_file)
    loaded, ok = config.load_user_config_with_status()
    assert ok is True
    assert loaded["default_model"] == config.DEFAULT_CONFIG["default_model"]
    assert config.get_keep_alive() == "30m"


def test_system_command_on_empty_messages_and_agy_without_callback(monkeypatch):
    from w1x import commands, session

    state = session.SessionState(model="m", system_prompt="old", messages=[])
    assert commands.dispatch_slash_command("/system", "new sys", state) is True
    assert state.messages == [{"role": "system", "content": "new sys"}]

    state2 = session.SessionState(model="m", system_prompt="old", messages=[{"role": "user", "content": "hi"}])
    assert commands.dispatch_slash_command("/system", "new sys 2", state2) is True
    assert state2.messages[0] == {"role": "system", "content": "new sys 2"}
    assert state2.messages[1] == {"role": "user", "content": "hi"}

    printed: list[str] = []
    monkeypatch.setattr(commands.console, "print", lambda *a, **kw: printed.append(" ".join(str(x) for x in a)))
    assert commands.dispatch_slash_command("/agy", "solve", state) is True
    assert any("недоступна" in line for line in printed)


def test_interactive_chat_runs_shutdown_on_unexpected_exception(monkeypatch):
    shutdown_calls: list[bool] = []
    monkeypatch.setattr(w1x_app, "start_background_preload", lambda _: None)
    monkeypatch.setattr(w1x_app, "load_current_chat_with_status", lambda: ("sys", [{"role": "system", "content": "sys"}], True))
    monkeypatch.setattr(w1x_app, "migrate_explicit_memory", lambda _: 0)
    monkeypatch.setattr(w1x_app, "save_current_chat", lambda *_a, **_kw: True)
    monkeypatch.setattr(w1x_app, "print_header", lambda _: None)
    monkeypatch.setattr(w1x_app, "shutdown", lambda: shutdown_calls.append(True))
    monkeypatch.setattr(w1x_app, "read_input", lambda: "/help")
    monkeypatch.setattr(w1x_app, "dispatch_slash_command", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom")))

    with pytest.raises(RuntimeError, match="boom"):
        w1x_app._run_interactive_chat("qwen3.5:4b")
    assert shutdown_calls == [True]


def test_interactive_config_menu_refuses_overwrite_on_read_failure(tmp_path, monkeypatch):
    cfg_file = tmp_path / "config.json"
    original_payload = {
        "default_model": "keep:7b",
        "keep_alive_minutes": 45,
        "context_tokens": 16384,
        "stats_enabled": True,
    }
    cfg_file.write_text(json.dumps(original_payload), encoding="utf-8")
    monkeypatch.setattr(config, "CONFIG_FILE_PATH", cfg_file)
    monkeypatch.setattr(w1x_models_ui, "load_user_config_with_status", lambda: (dict(config.DEFAULT_CONFIG), False))

    prompts = iter(["4", "0"])
    monkeypatch.setattr(w1x_models_ui.secondary_session, "prompt", lambda *a, **kw: next(prompts))
    printed: list[str] = []
    monkeypatch.setattr(w1x_models_ui.console, "print", lambda *a, **kw: printed.append(" ".join(str(x) for x in a)))

    w1x_models_ui.interactive_config_menu()

    assert json.loads(cfg_file.read_text(encoding="utf-8")) == original_payload
    assert any("не перезаписан" in line for line in printed)


def test_first_time_setup_wizard_refuses_overwrite_on_read_failure(tmp_path, monkeypatch):
    from w1x import catalog_ui

    cfg_file = tmp_path / "config.json"
    original_payload = {
        "default_model": "keep:7b",
        "keep_alive_minutes": 60,
        "context_tokens": 16384,
        "stats_enabled": True,
    }
    cfg_file.write_text(json.dumps(original_payload), encoding="utf-8")
    monkeypatch.setattr(config, "CONFIG_FILE_PATH", cfg_file)
    monkeypatch.setattr(catalog_ui, "interactive_model_catalog", lambda: "new:4b")
    monkeypatch.setattr(catalog_ui, "wait_for_download_queue", lambda: None)
    monkeypatch.setattr(
        catalog_ui.GLOBAL_PULL_MANAGER,
        "get_task_snapshot",
        lambda _name: {"status": "done", "error_msg": "", "percentage": 100.0, "speed": "", "status_msg": "", "completed_bytes": 1, "total_bytes": 1},
    )
    monkeypatch.setattr(catalog_ui, "load_user_config_with_status", lambda: (dict(config.DEFAULT_CONFIG), False))
    printed: list[str] = []
    monkeypatch.setattr(catalog_ui.console, "print", lambda *a, **kw: printed.append(" ".join(str(x) for x in a)))

    selected = catalog_ui.first_time_setup_wizard()

    assert selected == "new:4b"
    assert json.loads(cfg_file.read_text(encoding="utf-8")) == original_payload
    assert any("не удалось сохранить" in line for line in printed)


def test_dispatch_slash_command_config_parses_stats_enabled_strictly(monkeypatch):
    from w1x import commands, session

    state = session.SessionState(model="m", system_prompt="sys", messages=[], stats_enabled=True)
    cfgs = iter(
        [
            {"default_model": "m", "stats_enabled": True},
            {"default_model": "m", "stats_enabled": "false"},
        ]
    )
    deps = commands.CommandDeps(
        interactive_config_menu_fn=lambda: False,
        load_user_config_fn=lambda: next(cfgs),
    )

    assert commands.dispatch_slash_command("/config", "", state, deps=deps) is True
    assert state.stats_enabled is False


def test_run_cli_oneshot_config_and_unload_accept_extra_flags(monkeypatch):
    from w1x import cli

    opened_config: list[bool] = []
    unloaded_calls: list[bool] = []
    deps = cli.CliDeps(interactive_config_menu_fn=lambda: opened_config.append(True) or False)
    monkeypatch.setattr(cli, "unload_all_models_with_status", lambda: (unloaded_calls.append(True) or ["qwen:4b"], None))

    assert cli.run_cli_oneshot(["--config", "--debug"], deps=deps) == 0
    assert cli.run_cli_oneshot(["--debug", "-c"], deps=deps) == 0
    assert cli.run_cli_oneshot(["--unload", "--debug"], deps=deps) == 0
    assert cli.run_cli_oneshot(["--debug", "-q"], deps=deps) == 0
    assert len(opened_config) == 2
    assert len(unloaded_calls) == 2

    assert cli.run_cli_oneshot(["--config", "--unload"]) == 2
    assert cli.run_cli_oneshot(["--config", "hello"]) == 2


def test_execute_chat_turn_retry_preserves_saved_pair_on_exception(tmp_path, monkeypatch):
    from w1x import chat_store

    chat_file = tmp_path / "current-chat.json"
    monkeypatch.setattr(config, "CURRENT_CHAT_PATH", chat_file)
    initial_messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "вопрос 1"},
        {"role": "assistant", "content": "ответ 1"},
    ]
    assert chat_store.save_current_chat("sys", initial_messages) is True
    saved_before = chat_file.read_text(encoding="utf-8")

    state = w1x_app.SessionState(
        model="demo",
        system_prompt="sys",
        messages=list(initial_messages),
        last_response="ответ 1",
    )
    monkeypatch.setattr(w1x_app, "wait_for_model_ready", lambda _: None)
    monkeypatch.setattr(
        w1x_app,
        "generate_answer",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("ollama down")),
    )

    w1x_app._execute_chat_turn("", retrying=True, state=state)

    assert state.messages == initial_messages
    assert state.last_response == "ответ 1"
    assert chat_file.read_text(encoding="utf-8") == saved_before


def test_execute_chat_turn_retry_preserves_saved_pair_on_empty_response(tmp_path, monkeypatch):
    from w1x import chat_store

    chat_file = tmp_path / "current-chat.json"
    monkeypatch.setattr(config, "CURRENT_CHAT_PATH", chat_file)
    initial_messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "вопрос 1"},
        {"role": "assistant", "content": "ответ 1"},
    ]
    assert chat_store.save_current_chat("sys", initial_messages) is True

    state = w1x_app.SessionState(
        model="demo",
        system_prompt="sys",
        messages=list(initial_messages),
        last_response="ответ 1",
    )
    monkeypatch.setattr(w1x_app, "wait_for_model_ready", lambda _: None)
    monkeypatch.setattr(w1x_app, "generate_answer", lambda *_a, **_kw: ("", None, False))

    w1x_app._execute_chat_turn("", retrying=True, state=state)

    assert state.messages == initial_messages
    assert state.last_response == "ответ 1"
    loaded_msgs = json.loads(chat_file.read_text(encoding="utf-8"))["messages"]
    assert loaded_msgs == initial_messages[1:]


def test_execute_chat_turn_retry_replaces_pair_only_after_success(tmp_path, monkeypatch):
    from w1x import chat_store

    chat_file = tmp_path / "current-chat.json"
    monkeypatch.setattr(config, "CURRENT_CHAT_PATH", chat_file)
    initial_messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "вопрос 1"},
        {"role": "assistant", "content": "ответ 1"},
    ]
    assert chat_store.save_current_chat("sys", initial_messages) is True

    state = w1x_app.SessionState(
        model="demo",
        system_prompt="sys",
        messages=list(initial_messages),
        last_response="ответ 1",
    )
    seen_prompt_msgs: list[list[dict]] = []

    def fake_gen(_model, msgs, _think, **_kw):
        seen_prompt_msgs.append([dict(m) for m in msgs])
        return "ответ 2", None, False

    monkeypatch.setattr(w1x_app, "wait_for_model_ready", lambda _: None)
    monkeypatch.setattr(w1x_app, "generate_answer", fake_gen)

    w1x_app._execute_chat_turn("", retrying=True, state=state)

    assert seen_prompt_msgs == [[{"role": "system", "content": "sys"}, {"role": "user", "content": "вопрос 1"}]]
    assert state.messages == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "вопрос 1"},
        {"role": "assistant", "content": "ответ 2"},
    ]
    assert state.last_response == "ответ 2"
    loaded_msgs = json.loads(chat_file.read_text(encoding="utf-8"))["messages"]
    assert loaded_msgs == [
        {"role": "user", "content": "вопрос 1"},
        {"role": "assistant", "content": "ответ 2"},
    ]


def test_main_enables_debug_logging_after_model_flag(monkeypatch):
    import sys

    debug_flags: list[bool] = []
    seen_prompts: list[str] = []
    monkeypatch.setattr(sys, "argv", ["w1x", "-m", "qwen3.5:4b", "--debug", "привет"])
    monkeypatch.setattr(w1x_app, "setup_logging", lambda *, debug=False: debug_flags.append(debug))
    monkeypatch.setattr(w1x_app, "configure_utf8_console", lambda: None)
    monkeypatch.setattr(w1x_app, "register_console_ctrl_handler", lambda: None)
    monkeypatch.setattr(w1x_models, "get_installed_models_with_status", lambda **_kw: (["qwen3.5:4b"], None))
    monkeypatch.setattr(w1x_app, "wait_for_model_ready", lambda _: None)
    monkeypatch.setattr(
        w1x_app,
        "generate_answer",
        lambda _m, msgs, **_kw: (seen_prompts.append(msgs[-1]["content"]) or "ok", None, False),
    )

    orig_run_oneshot = w1x_app.run_cli_oneshot
    monkeypatch.setattr(
        w1x_app,
        "run_cli_oneshot",
        lambda args, **kw: orig_run_oneshot(
            args,
            wait_for_model_ready_fn=w1x_app.wait_for_model_ready,
            generate_answer_fn=w1x_app.generate_answer,
            **kw,
        ),
    )

    w1x_app.main()

    assert debug_flags == [True]
    assert seen_prompts == ["привет"]


def test_run_cli_oneshot_returns_nonzero_on_empty_generation(monkeypatch):
    from w1x import cli

    buf = io.StringIO()
    monkeypatch.setattr(cli, "console", Console(file=buf, force_terminal=False, color_system=None))

    rc = cli.run_cli_oneshot(
        ["привет"],
        installed_models_fn=lambda: ["qwen3.5:4b"],
        wait_for_model_ready_fn=lambda _: None,
        generate_answer_fn=lambda *_a, **_kw: ("", None, False),
    )

    assert rc == 1
    assert "модель не вернула ответ" in buf.getvalue()


def test_retry_prioritizes_cancelled_prompt_over_previous_completed_turn(monkeypatch):
    state = w1x_app.SessionState(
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

    # Interrupt Turn 2: Turn 1 must stay untouched and Turn 2 stays in cancelled_prompt
    monkeypatch.setattr(
        w1x_app,
        "generate_answer",
        lambda *_a, **_kw: ("", None, True),
    )
    w1x_app._execute_chat_turn("второй отменённый вопрос", retrying=False, state=state)
    assert [m["content"] for m in state.messages] == ["sys", "первый вопрос", "первый ответ"]
    assert state.cancelled_prompt == "второй отменённый вопрос"

    # First /retry fails: Turn 1 must remain intact and cancelled prompt must stay queued for retry
    monkeypatch.setattr(
        w1x_app,
        "generate_answer",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("ollama down")),
    )
    w1x_app._execute_chat_turn("", retrying=True, state=state)
    assert [m["content"] for m in state.messages] == ["sys", "первый вопрос", "первый ответ"]
    assert state.cancelled_prompt == "второй отменённый вопрос"

    # Next /retry succeeds and appends Turn 2 after Turn 1 without overwriting Turn 1
    seen_prompts: list[list[dict]] = []

    def fake_gen(_model, msgs, _think, **_kw):
        seen_prompts.append([dict(m) for m in msgs])
        return "второй ответ", None, False

    monkeypatch.setattr(w1x_app, "generate_answer", fake_gen)
    w1x_app._execute_chat_turn("", retrying=True, state=state)

    assert [m["content"] for m in seen_prompts[0]] == [
        "sys",
        "первый вопрос",
        "первый ответ",
        "второй отменённый вопрос",
    ]
    assert [(m["role"], m["content"]) for m in state.messages] == [
        ("system", "sys"),
        ("user", "первый вопрос"),
        ("assistant", "первый ответ"),
        ("user", "второй отменённый вопрос"),
        ("assistant", "второй ответ"),
    ]


def test_retry_preserves_declined_antigravity_after_undo_and_cancelled_turn(monkeypatch):
    state = w1x_app.SessionState(
        model="demo",
        system_prompt="sys",
        messages=[{"role": "system", "content": "sys"}],
    )
    allow_flags: list[bool] = []
    monkeypatch.setattr(w1x_app, "wait_for_model_ready", lambda _: None)

    def fake_gen(_model, _msgs, _think, *, allow_antigravity=True):
        allow_flags.append(allow_antigravity)
        return f"ответ #{len(allow_flags)}", None, False

    monkeypatch.setattr(w1x_app, "generate_answer", fake_gen)

    # Turn 1 declined Antigravity, Turn 2 allowed it, then /undo removes Turn 2
    w1x_app._execute_chat_turn("вопрос 1 без agy", retrying=False, state=state, allow_antigravity=False)
    w1x_app._execute_chat_turn("вопрос 2 с agy", retrying=False, state=state, allow_antigravity=True)
    assert state.undo_turn() is True
    assert state.allow_antigravity_for_last_turn is False

    w1x_app._execute_chat_turn("", retrying=True, state=state)
    assert allow_flags == [False, True, False]

    # Confirmed Turn 1 with allow_antigravity=True must ALSO survive /undo of Turn 2
    state_allowed = w1x_app.SessionState(
        model="demo",
        system_prompt="sys",
        messages=[{"role": "system", "content": "sys"}],
    )
    allow_flags.clear()
    w1x_app._execute_chat_turn("вопрос A с согласием", retrying=False, state=state_allowed, allow_antigravity=True)
    w1x_app._execute_chat_turn("вопрос B без agy", retrying=False, state=state_allowed, allow_antigravity=False)
    assert state_allowed.undo_turn() is True
    assert state_allowed.allow_antigravity_for_last_turn is True
    w1x_app._execute_chat_turn("", retrying=True, state=state_allowed)
    assert allow_flags == [True, False, True]

    # Interrupted declined Turn 3 keeps allow_antigravity=False across /retry
    monkeypatch.setattr(w1x_app, "generate_answer", lambda *_a, **_kw: ("", None, True))
    w1x_app._execute_chat_turn("вопрос 3 отменён", retrying=False, state=state, allow_antigravity=False)
    assert state.allow_antigravity_for_last_turn is False

    retried_flags: list[bool] = []

    def fake_gen_after_cancel(_model, _msgs, _think, *, allow_antigravity=True):
        retried_flags.append(allow_antigravity)
        return "ответ 3", None, False

    monkeypatch.setattr(w1x_app, "generate_answer", fake_gen_after_cancel)
    w1x_app._execute_chat_turn("", retrying=True, state=state)
    assert retried_flags == [False]


def test_handle_memory_cmd_reports_unreadable_file_instead_of_zero_facts(monkeypatch):
    from w1x import commands

    buf = io.StringIO()
    monkeypatch.setattr(commands, "console", Console(file=buf, force_terminal=False, color_system=None))
    monkeypatch.setattr(commands, "load_facts_with_status", lambda: ([], False))

    commands.handle_memory_cmd([], "")
    rendered = buf.getvalue()
    assert "Не удалось прочитать файл постоянной памяти" in rendered


def test_slash_commands_report_save_failure_and_conflict_notice(tmp_path, monkeypatch):
    from w1x import commands, session

    buf = io.StringIO()
    monkeypatch.setattr(commands, "console", Console(file=buf, force_terminal=False, color_system=None))

    fork_file = tmp_path / "chat-session-99.json"
    state = session.SessionState(
        model="demo",
        system_prompt="sys",
        messages=[
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "a"},
        ],
    )

    monkeypatch.setattr(
        commands.chat_store,
        "save_current_chat_with_result",
        lambda *_a, **_kw: commands.chat_store.SaveChatResult(saved=False, active_path=tmp_path / "current-chat.json"),
    )
    commands.dispatch_slash_command("/undo", "", state)
    assert "Не удалось сохранить изменения диалога" in buf.getvalue()

    buf.seek(0)
    buf.truncate(0)
    monkeypatch.setattr(
        commands.chat_store,
        "save_current_chat_with_result",
        lambda *_a, **_kw: commands.chat_store.SaveChatResult(
            saved=True,
            active_path=fork_file,
            conflict_path=fork_file,
        ),
    )
    commands.dispatch_slash_command("/new", "", state)
    assert fork_file.name in buf.getvalue()


def test_update_user_config_preserves_concurrent_multiprocess_updates(tmp_path):
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(
        json.dumps({"stats_enabled": False, "context_tokens": 4096}),
        encoding="utf-8",
    )
    ready1 = tmp_path / "ready1.flag"
    ready2 = tmp_path / "ready2.flag"
    go_flag = tmp_path / "go.flag"
    repo_root = Path(__file__).resolve().parents[1]

    worker_code = (
        "import json, sys, time\n"
        "from pathlib import Path\n"
        "from w1x import config\n"
        "cfg_path, ready_path, go_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])\n"
        "key, val = sys.argv[4], json.loads(sys.argv[5])\n"
        "config.CONFIG_FILE_PATH = cfg_path\n"
        "ready_path.write_text('ready', encoding='utf-8')\n"
        "deadline = time.monotonic() + 10.0\n"
        "while not go_path.exists():\n"
        "    if time.monotonic() > deadline:\n"
        "        raise TimeoutError('Timed out waiting for go flag')\n"
        "    time.sleep(0.01)\n"
        "def slow_load():\n"
        "    loaded, ok = config.load_user_config_with_status()\n"
        "    time.sleep(0.25)\n"
        "    return loaded, ok\n"
        "if not config.update_user_config({key: val}, load_fn=slow_load):\n"
        "    raise RuntimeError(f'update_user_config failed for {key}')\n"
    )

    p1 = subprocess.Popen(
        [sys.executable, "-c", worker_code, str(cfg_file), str(ready1), str(go_flag), "stats_enabled", "true"],
        cwd=str(repo_root),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    p2 = subprocess.Popen(
        [sys.executable, "-c", worker_code, str(cfg_file), str(ready2), str(go_flag), "context_tokens", "16384"],
        cwd=str(repo_root),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 10.0
        while not (ready1.exists() and ready2.exists()):
            assert time.monotonic() < deadline, "Worker processes did not become ready"
            time.sleep(0.02)
        go_flag.write_text("go", encoding="utf-8")
        _out1, err1 = p1.communicate(timeout=15)
        _out2, err2 = p2.communicate(timeout=15)
        assert p1.returncode == 0, f"Worker 1 failed: {err1}"
        assert p2.returncode == 0, f"Worker 2 failed: {err2}"
    finally:
        for proc in (p1, p2):
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)

    final_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
    assert final_cfg["stats_enabled"] is True
    assert final_cfg["context_tokens"] == 16384


def test_retry_on_unanswered_saved_user_message_preserves_question_on_failure(monkeypatch):
    state = w1x_app.SessionState(
        model="demo",
        system_prompt="sys",
        messages=[
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "сохранённый вопрос без ответа"},
        ],
    )
    monkeypatch.setattr(w1x_app, "wait_for_model_ready", lambda _: None)
    monkeypatch.setattr(
        w1x_app,
        "generate_answer",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("network error")),
    )
    w1x_app._execute_chat_turn("", retrying=True, state=state)
    assert [m["content"] for m in state.messages] == ["sys", "сохранённый вопрос без ответа"]

    monkeypatch.setattr(w1x_app, "generate_answer", lambda *_a, **_kw: ("   \n", None, False))
    w1x_app._execute_chat_turn("", retrying=True, state=state)
    assert [m["content"] for m in state.messages] == ["sys", "сохранённый вопрос без ответа"]


def test_app_skips_memory_migration_when_chat_load_fails(monkeypatch):
    migrate_calls: list[list] = []
    monkeypatch.setattr(w1x_app, "start_background_preload", lambda _: None)
    monkeypatch.setattr(
        w1x_app,
        "load_current_chat_with_status",
        lambda: ("sys", [{"role": "system", "content": "sys"}], False),
    )
    monkeypatch.setattr(w1x_app, "migrate_explicit_memory", lambda msgs: migrate_calls.append(msgs) or 0)
    monkeypatch.setattr(w1x_app, "print_header", lambda _: None)
    monkeypatch.setattr(w1x_app, "shutdown", lambda: None)
    monkeypatch.setattr(w1x_app, "read_input", lambda: "/exit")

    assert w1x_app._run_interactive_chat("demo") == 0
    assert migrate_calls == []


def test_dispatch_slash_command_config_preserves_session_stats_if_unchanged(monkeypatch):
    from w1x import commands, session

    state = session.SessionState(model="m", system_prompt="sys", messages=[], stats_enabled=False)
    assert commands.dispatch_slash_command("/stats", "", state) is True
    assert state.stats_enabled is True
    assert state.stats_session_override is True

    deps = commands.CommandDeps(
        interactive_config_menu_fn=lambda: False,
        load_user_config_fn=lambda: {"default_model": "m", "stats_enabled": False},
    )

    assert commands.dispatch_slash_command("/config", "", state, deps=deps) is True
    assert state.stats_enabled is True


def test_interrupted_retry_keeps_saved_unanswered_question(monkeypatch):
    state = w1x_app.SessionState(
        model="demo", system_prompt="sys",
        messages=[{"role": "user", "content": "pending", "allow_antigravity": False}],
    )
    writes = []
    monkeypatch.setattr(w1x_app, "_persist_session_chat", lambda s: writes.append(list(s.messages)))
    monkeypatch.setattr(w1x_app, "wait_for_model_ready", lambda _: None)

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(w1x_app, "generate_answer", interrupt)
    w1x_app._execute_chat_turn("", retrying=True, state=state)
    assert state.messages == [{"role": "user", "content": "pending", "allow_antigravity": False}]
    assert writes == []
    assert not state.cancelled_prompt


def test_retry_then_undo_restores_stats_for_remaining_reply(monkeypatch):
    state = w1x_app.SessionState(model="demo", system_prompt="sys", messages=[])
    prior, original, replacement = ({"output_tokens": n} for n in (1, 2, 3))
    state.append_user_message("first")
    state.append_assistant_reply("A", prior)
    state.append_user_message("second")
    state.append_assistant_reply("B", original)
    monkeypatch.setattr(w1x_app, "_persist_session_chat", lambda s: None)
    monkeypatch.setattr(w1x_app, "wait_for_model_ready", lambda _: None)
    monkeypatch.setattr(w1x_app, "generate_answer", lambda *a, **k: ("B revised", replacement, False))
    w1x_app._execute_chat_turn("", retrying=True, state=state)
    assert state.last_stats == replacement
    assert state.undo_turn()
    assert state.last_response == "A"
    assert state.last_stats == prior


def test_dispatch_slash_command_uses_explicit_save_chat_fn(tmp_path, monkeypatch):
    from w1x import chat_store, commands, session

    buf = io.StringIO()
    test_console = Console(file=buf, force_terminal=False, no_color=True)
    monkeypatch.setattr(commands, "console", test_console)
    monkeypatch.setattr(commands, "run_interactive_python_test", lambda _code: (0, "ok"))
    monkeypatch.setattr(
        w1x_app,
        "save_current_chat",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("w1x.app.save_current_chat should not be called")),
    )

    calls: list[tuple[str, list]] = []
    fork_path = tmp_path / "chat-session-explicit.json"
    outcomes = iter([
        chat_store.SaveChatResult(saved=True, active_path=fork_path, conflict_path=fork_path),
        False,
        chat_store.SaveChatResult(saved=True, active_path=tmp_path / "current-chat.json"),
        False,
    ])

    def explicit_save(sp, msgs):
        calls.append((sp, list(msgs)))
        return next(outcomes)

    state = session.SessionState(
        model="demo",
        system_prompt="sys",
        messages=[
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "a"},
        ],
    )

    assert commands.dispatch_slash_command("/system", "sys2", state, save_chat_fn=explicit_save) is True
    assert fork_path.name in buf.getvalue()

    buf.seek(0)
    buf.truncate(0)
    assert commands.dispatch_slash_command("/undo", "", state, save_chat_fn=explicit_save) is True
    assert "только в памяти сессии" in buf.getvalue()

    assert commands.dispatch_slash_command("/testpy", "print(1)", state, save_chat_fn=explicit_save) is True

    buf.seek(0)
    buf.truncate(0)
    assert commands.dispatch_slash_command("/new", "", state, save_chat_fn=explicit_save) is True
    assert "только в памяти текущей сессии" in buf.getvalue()
    assert len(calls) == 4


@pytest.mark.parametrize("mode", ["new", "retry_cancelled", "retry_replace", "retry_unanswered"])
@pytest.mark.parametrize("outcome", ["success", "interrupt", "error", "empty"])
def test_execute_chat_turn_transition_matrix(monkeypatch, mode, outcome):
    from w1x import session

    persisted_snapshots: list[list[dict]] = []
    monkeypatch.setattr(
        w1x_app,
        "_persist_session_chat",
        lambda st: persisted_snapshots.append([dict(m) for m in st.messages]) or True,
    )
    monkeypatch.setattr(w1x_app, "wait_for_model_ready", lambda _: None)

    prior_stats = {"output_tokens": 11}
    old_stats = {"output_tokens": 22}
    new_stats = {"output_tokens": 33}

    state = session.SessionState(model="demo", system_prompt="sys", messages=[{"role": "system", "content": "sys"}])
    state.append_user_message("base-q", allow_antigravity=True)
    state.append_assistant_reply("base-a", prior_stats)

    retrying = mode != "new"
    prompt = ""
    allow_agy = False
    if mode == "new":
        prompt = "fresh-q"
        allow_agy = True
    elif mode == "retry_cancelled":
        state.set_cancelled_prompt("draft-q", allow_antigravity=False)
    elif mode == "retry_replace":
        state.append_user_message("replace-q", allow_antigravity=False)
        state.append_assistant_reply("old-a", old_stats)
    elif mode == "retry_unanswered":
        state.append_user_message("pending-q", allow_antigravity=True)

    def fake_generate(_model, _msgs, _think, *, allow_antigravity=False):
        if outcome == "interrupt":
            raise KeyboardInterrupt
        if outcome == "error":
            raise RuntimeError("boom")
        if outcome == "empty":
            return "   ", None, False
        return "fresh-a", new_stats, False

    monkeypatch.setattr(w1x_app, "generate_answer", fake_generate)

    w1x_app._execute_chat_turn(prompt, retrying=retrying, state=state, allow_antigravity=allow_agy)

    contents = [(m["role"], m["content"]) for m in state.messages]
    if outcome == "success":
        assert len(persisted_snapshots) == 1
        assert not state.cancelled_prompt
        assert state.last_stats == new_stats
        if mode == "new":
            assert contents[-2:] == [("user", "fresh-q"), ("assistant", "fresh-a")]
            assert state.allow_antigravity_for_last_turn is True
        elif mode == "retry_cancelled":
            assert contents[-2:] == [("user", "draft-q"), ("assistant", "fresh-a")]
            assert state.allow_antigravity_for_last_turn is False
        elif mode == "retry_replace":
            assert contents[-2:] == [("user", "replace-q"), ("assistant", "fresh-a")]
            assert state.allow_antigravity_for_last_turn is False
        elif mode == "retry_unanswered":
            assert contents[-2:] == [("user", "pending-q"), ("assistant", "fresh-a")]
            assert state.allow_antigravity_for_last_turn is True

        assert state.undo_turn() is True
        assert state.last_response == "base-a"
        assert state.last_stats == prior_stats
    else:
        if mode == "new":
            assert len(persisted_snapshots) == 1
            assert contents == [("system", "sys"), ("user", "base-q"), ("assistant", "base-a")]
            assert state.cancelled_prompt == ("fresh-q" if outcome == "interrupt" else "")
            if outcome == "interrupt":
                assert state.allow_antigravity_for_last_turn is True
        elif mode == "retry_cancelled":
            assert persisted_snapshots == []
            assert contents == [("system", "sys"), ("user", "base-q"), ("assistant", "base-a")]
            assert state.cancelled_prompt == "draft-q"
            assert state.allow_antigravity_for_last_turn is False
        elif mode == "retry_replace":
            assert persisted_snapshots == []
            assert contents[-2:] == [("user", "replace-q"), ("assistant", "old-a")]
            assert state.last_stats == old_stats
            assert not state.cancelled_prompt
        elif mode == "retry_unanswered":
            assert persisted_snapshots == []
            assert contents[-1] == ("user", "pending-q")
            assert state.allow_antigravity_for_last_turn is True
            assert not state.cancelled_prompt


def test_confirm_agy_transfer_previews_redacted_text_and_defaults_to_task_only(monkeypatch):
    from w1x import session

    buf = io.StringIO()
    test_console = Console(file=buf, force_terminal=False, no_color=True)
    monkeypatch.setattr(w1x_app, "console", test_console)

    msgs = [
        {"role": "user", "content": "прошлый контекст"},
        {"role": "assistant", "content": "прошлый ответ"},
    ]

    answers = iter(["y", "c", "n"])
    monkeypatch.setattr(w1x_app.secondary_session, "prompt", lambda *_a, **_kw: next(answers))

    assert w1x_app._confirm_agy_transfer("задача api_key=secret_token_98765", msgs) == "task_only"
    preview = buf.getvalue()
    assert "secret_token_98765" not in preview
    assert "[СЕКРЕТ СКРЫТ]" in preview
    assert "прошлый контекст" in preview
    assert "по умолчанию НЕ передаётся" in preview

    assert w1x_app._confirm_agy_transfer("задача", msgs) == "with_context"
    assert w1x_app._confirm_agy_transfer("задача", msgs) == "cancel"

    forwarded: list[bool] = []
    from w1x.tools import antigravity as agy_mod

    monkeypatch.setattr(
        w1x_app,
        "run_agy_for_user",
        lambda _task, _msgs, *, include_context=False: forwarded.append(include_context) or agy_mod.AgyResult(ok=True, text="ok"),
    )
    monkeypatch.setattr(w1x_app, "_persist_session_chat", lambda _st: True)
    monkeypatch.setattr(w1x_app, "print_stats", lambda _st: None)

    state = session.SessionState(model="demo", system_prompt="sys", messages=list(msgs))
    monkeypatch.setattr(w1x_app, "_confirm_agy_transfer", lambda *_a, **_kw: "task_only")
    w1x_app._run_agy_turn("задача", "задача", state)
    monkeypatch.setattr(w1x_app, "_confirm_agy_transfer", lambda *_a, **_kw: "with_context")
    w1x_app._run_agy_turn("задача", "задача", state)
    assert forwarded == [False, True]

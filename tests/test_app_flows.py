"""Unit tests for interactive REPL flows and entry-point coordination in w1x.ui.app."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from w1x import config
from w1x.core.session import SessionState
from w1x.storage import memory
from w1x.ui import app


def _make_state(messages: list[dict[str, str]] | None = None, *, stats_enabled: bool = False) -> SessionState:
    return SessionState(
        model="demo:4b",
        system_prompt="sys",
        messages=list(messages or [{"role": "system", "content": "sys"}]),
        stats_enabled=stats_enabled,
    )


def test_confirm_agy_transfer_decisions(monkeypatch: pytest.MonkeyPatch) -> None:
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "prev question"},
        {"role": "assistant", "content": "prev answer"},
    ]
    monkeypatch.setattr(app.secondary_session, "prompt", lambda *_a, **_kw: "y")
    assert app._confirm_agy_transfer("task", messages) == "task_only"

    monkeypatch.setattr(app.secondary_session, "prompt", lambda *_a, **_kw: "c")
    assert app._confirm_agy_transfer("task", messages) == "with_context"

    monkeypatch.setattr(app.secondary_session, "prompt", lambda *_a, **_kw: "n")
    assert app._confirm_agy_transfer("task", [{"role": "system", "content": "sys"}]) == "cancel"

    monkeypatch.setattr(
        app.secondary_session,
        "prompt",
        lambda *_a, **_kw: (_ for _ in ()).throw(EOFError()),
    )
    assert app._confirm_agy_transfer("task", messages) == "cancel"


def test_run_agy_turn_outcomes(monkeypatch: pytest.MonkeyPatch) -> None:
    state = _make_state()
    monkeypatch.setattr(app, "_confirm_agy_transfer", lambda *_a: "cancel")
    app._run_agy_turn("user", "task", state)
    assert len(state.messages) == 1

    monkeypatch.setattr(app, "_confirm_agy_transfer", lambda *_a: "with_context")
    monkeypatch.setattr(
        app,
        "run_agy_for_user",
        lambda *_a, **_kw: (_ for _ in ()).throw(KeyboardInterrupt()),
    )
    app._run_agy_turn("user", "task", state)
    assert len(state.messages) == 1

    monkeypatch.setattr(app, "run_agy_for_user", lambda *_a, **_kw: SimpleNamespace(ok=False, text=""))
    app._run_agy_turn("user", "task", state, already_confirmed=True)
    assert len(state.messages) == 1

    monkeypatch.setattr(app, "_persist_session_chat", lambda _s: True)
    monkeypatch.setattr(app, "run_agy_for_user", lambda *_a, **_kw: SimpleNamespace(ok=True, text="agy reply"))
    app._run_agy_turn("user", "task", state, already_confirmed=True)
    assert state.messages[-1]["content"] == "agy reply"


def test_memory_shortcut_remember_forget_and_recall(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "FACTS_PATH", tmp_path / "facts.json")
    monkeypatch.setattr(app, "_persist_session_chat", lambda _s: True)
    state = _make_state()

    assert app._try_memory_shortcut("Запомни: люблю рамен", state) is True
    assert "рамен" in state.messages[-1]["content"]
    assert app._try_memory_shortcut("Что ты помнишь обо мне?", state) is True
    assert "рамен" in state.messages[-1]["content"]
    assert app._try_memory_shortcut("Забудь: рамен", state) is True
    assert "Забыл" in state.messages[-1]["content"]
    assert memory.load_facts() == []
    assert app._try_memory_shortcut("Что ты помнишь обо мне?", state) is False


def test_execute_chat_turn_edge_outcomes(monkeypatch: pytest.MonkeyPatch) -> None:
    printed: list[str] = []
    monkeypatch.setattr(app.console, "print", lambda *args, **_kw: printed.append(" ".join(str(a) for a in args)))
    monkeypatch.setattr(app, "_persist_session_chat", lambda _s: True)
    monkeypatch.setattr(app, "wait_for_model_ready", lambda *_a, **_kw: None)

    state = _make_state(stats_enabled=True)
    app._execute_chat_turn("/retry", retrying=True, state=state)
    assert any("Нет вопроса" in line for line in printed)

    monkeypatch.setattr(app, "generate_answer", lambda *_a, **_kw: ("ok", {"failed": True}, False))
    app._execute_chat_turn("hi", retrying=False, state=state)
    assert len(state.messages) == 1
    assert state.last_response == ""

    monkeypatch.setattr(app, "generate_answer", lambda *_a, **_kw: ("   ", None, False))
    app._execute_chat_turn("hi2", retrying=False, state=state)
    assert len(state.messages) == 1
    assert any("не вернула текст" in line for line in printed)

    stats_calls: list[dict] = []
    monkeypatch.setattr(app, "print_stats", stats_calls.append)
    monkeypatch.setattr(
        app,
        "generate_answer",
        lambda *_a, **_kw: ("```python\ndef f(): pass\n```", {"eval_count": 5, "eval_duration": 1000}, False),
    )
    app._execute_chat_turn("write code", retrying=False, state=state)
    assert any("/testpy" in line for line in printed)
    assert len(stats_calls) == 1


def test_handle_repl_prompt_routes(monkeypatch: pytest.MonkeyPatch) -> None:
    state = _make_state()
    assert app._handle_repl_prompt("q", state) is True

    printed: list[str] = []
    monkeypatch.setattr(app.console, "print", lambda *args, **_kw: printed.append(" ".join(str(a) for a in args)))
    assert app._handle_repl_prompt("python main.py", state) is False
    assert any("команда запуска Python" in line for line in printed)

    monkeypatch.setattr(app, "dispatch_slash_command", lambda *_a, **_kw: True)
    assert app._handle_repl_prompt("/help", state) is False

    monkeypatch.setattr(app, "dispatch_slash_command", lambda *_a, **_kw: False)
    monkeypatch.setattr(app, "_try_memory_shortcut", lambda *_a: True)
    assert app._handle_repl_prompt("запомни: x", state) is False

    monkeypatch.setattr(app, "_try_memory_shortcut", lambda *_a: False)
    calls: list[tuple[str, bool]] = []
    monkeypatch.setattr(
        app,
        "_execute_chat_turn",
        lambda p, retrying=False, state=None, allow_antigravity=False: calls.append((p, allow_antigravity)),
    )
    monkeypatch.setattr(app, "is_agy_declined_in_text", lambda _p: True)
    assert app._handle_repl_prompt("без agy реши", state) is False
    assert calls[-1] == ("без agy реши", False)

    monkeypatch.setattr(app, "is_agy_declined_in_text", lambda _p: False)
    monkeypatch.setattr(app, "should_auto_escalate", lambda _p: True)
    monkeypatch.setattr(app, "_confirm_agy_transfer", lambda *_a: "cancel")
    assert app._handle_repl_prompt("сложная задача", state) is False
    assert calls[-1] == ("сложная задача", False)

    agy_calls: list[bool] = []
    monkeypatch.setattr(app, "_confirm_agy_transfer", lambda *_a: "with_context")
    monkeypatch.setattr(
        app,
        "_run_agy_turn",
        lambda *_a, include_context=False, **_kw: agy_calls.append(include_context),
    )
    assert app._handle_repl_prompt("сложная задача 2", state) is False
    assert agy_calls == [True]


def test_run_interactive_chat_and_shutdown(monkeypatch: pytest.MonkeyPatch) -> None:
    printed: list[str] = []
    monkeypatch.setattr(app.console, "print", lambda *args, **_kw: printed.append(" ".join(str(a) for a in args)))
    monkeypatch.setattr(app, "start_background_preload", lambda _m: None)
    monkeypatch.setattr(
        app,
        "load_current_chat_with_status",
        lambda: ("sys", [{"role": "system", "content": "sys"}, {"role": "user", "content": "u"}], True),
    )
    monkeypatch.setattr(app, "migrate_explicit_memory", lambda _m: 2)
    monkeypatch.setattr(app, "print_header", lambda _m: None)
    monkeypatch.setattr(app, "load_user_config", dict)
    monkeypatch.setattr(app, "reset_all_models", lambda **_kw: ["demo:4b"])

    inputs = iter([KeyboardInterrupt(), "", "boom", EOFError()])

    def fake_read() -> str:
        val = next(inputs)
        if isinstance(val, BaseException):
            raise val
        return val

    monkeypatch.setattr(app, "read_input", fake_read)
    monkeypatch.setattr(
        app,
        "_handle_repl_prompt",
        lambda *_a: (_ for _ in ()).throw(KeyboardInterrupt()),
    )
    assert app._run_interactive_chat("demo:4b") == 0
    assert any("Память восстановлена: 1" in line for line in printed)
    assert any("перенесено фактов: 2" in line for line in printed)
    assert any("Модели выгружены" in line for line in printed)

    monkeypatch.setattr(app, "reset_all_models", lambda **_kw: [])
    app.shutdown()
    assert any("Сессия завершена" in line for line in printed)


def test_main_exits_cleanly_or_nonzero_on_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app.config, "ensure_data_dirs", lambda: None)
    monkeypatch.setattr(app, "setup_logging", lambda **_kw: None)
    monkeypatch.setattr(app, "configure_utf8_console", lambda: None)
    monkeypatch.setattr(app, "install_win32_key_bindings", lambda: None)
    monkeypatch.setattr(app, "register_console_ctrl_handler", lambda: None)
    monkeypatch.setattr(app, "show_terminal_emoji_hint", lambda: None)
    monkeypatch.setattr(app, "cancel_own_preload", lambda **_kw: None)

    monkeypatch.setattr(app.sys, "argv", ["w1x", "hello"])
    monkeypatch.setattr(app, "run_cli_oneshot", lambda *_a, **_kw: 2)
    with pytest.raises(SystemExit) as exc:
        app.main()
    assert exc.value.code == 2

    monkeypatch.setattr(app.sys, "argv", ["w1x"])
    monkeypatch.setattr(app, "choose_model", lambda: None)
    monkeypatch.setattr(app.models_mod, "get_last_list_error", lambda: RuntimeError("down"))
    with pytest.raises(SystemExit) as exc2:
        app.main()
    assert exc2.value.code == 1

    monkeypatch.setattr(app.models_mod, "get_last_list_error", lambda: None)
    monkeypatch.setattr(app.GLOBAL_PULL_MANAGER, "has_session_errors", lambda: False)
    app.main()

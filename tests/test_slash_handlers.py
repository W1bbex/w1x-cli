"""Cross-platform unit tests for slash commands, handlers, and presenter helpers."""
from __future__ import annotations

import io
from pathlib import Path

import pytest
from rich.console import Console

from w1x.core.session import SessionState
from w1x.ui import commands, commands_handlers, presenter


def _buffer_console() -> tuple[io.StringIO, Console]:
    buf = io.StringIO()
    return buf, Console(file=buf, force_terminal=False, color_system=None, width=120)


def test_print_tools_panel_and_workspace_cmd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    buf, con = _buffer_console()
    monkeypatch.setattr(commands, "console", con)
    original = commands.get_file_workspace()
    try:
        commands.print_tools_panel()
        assert "search_web" in buf.getvalue()

        commands.handle_workspace_cmd("")
        assert "Текущая папка:" in buf.getvalue()

        commands.handle_workspace_cmd(str(tmp_path))
        assert "только для чтения" in buf.getvalue()
        assert commands.get_file_workspace() == tmp_path.resolve()

        commands.handle_workspace_cmd("off")
        assert "отключён" in buf.getvalue()
        assert commands.get_file_workspace() is None

        commands.handle_workspace_cmd(str(tmp_path / "missing"))
        assert "Не удалось выбрать папку" in buf.getvalue()
    finally:
        if original is None:
            commands.clear_file_workspace()
        else:
            commands.set_file_workspace(str(original))


def test_handle_think_and_memory_and_testpy_cmd(monkeypatch: pytest.MonkeyPatch) -> None:
    buf, con = _buffer_console()
    monkeypatch.setattr(commands, "console", con)

    assert commands.handle_think_cmd("", False) is True
    assert commands.handle_think_cmd("", True) is False
    assert commands.handle_think_cmd("off", True) is False
    assert commands.handle_think_cmd("on", False) is True
    assert commands.handle_think_cmd("low", False) == "low"
    assert commands.handle_think_cmd("medium", False) == "medium"
    assert commands.handle_think_cmd("high", False) == "high"
    assert commands.handle_think_cmd("invalid", "low") == "low"
    assert "Используй: /think off|on|low|medium|high" in buf.getvalue()

    commands.handle_memory_cmd([], "bogus")
    assert "Используй: /memory или /memory all" in buf.getvalue()

    monkeypatch.setattr(commands, "load_facts_with_status", lambda: ([], True))
    commands.handle_memory_cmd([], "")
    assert "Постоянных фактов пока нет." in buf.getvalue()

    prev = commands.handle_testpy_cmd("", [], "sys", "prev")
    assert prev == "prev"
    assert "не найдено исполняемого Python-кода" in buf.getvalue()


def test_commands_handlers_edge_cases(monkeypatch: pytest.MonkeyPatch) -> None:
    user_empty, ack_empty = commands_handlers.format_testpy_report(0, "")
    assert "без вывода в консоль" in user_empty
    assert "код 0" in ack_empty

    user_long, ack_long = commands_handlers.format_testpy_report(1, "x" * 7000)
    assert "ранний лог запусков сокращён" in user_long
    assert "код 1" in ack_long

    buf, con = _buffer_console()
    state = SessionState("m", "sys", [{"role": "system", "content": "sys"}])

    commands_handlers.handle_copy_cmd(state, lambda _t: None, con)
    assert "Ответа для копирования пока нет." in buf.getvalue()

    state.append_assistant_reply("hello", None)

    def fail_copy(_t: str) -> None:
        raise RuntimeError("clipboard busy")

    commands_handlers.handle_copy_cmd(state, fail_copy, con)
    assert "Не удалось скопировать: clipboard busy" in buf.getvalue()

    monkeypatch.setattr(commands_handlers, "save_chat", lambda *_a: (_ for _ in ()).throw(OSError("disk full")))
    commands_handlers.handle_save_cmd("demo", state, con)
    assert "Не удалось сохранить: disk full" in buf.getvalue()

    empty_state = SessionState("m", "sys", [{"role": "system", "content": "sys"}])
    commands_handlers.handle_undo_cmd(empty_state, None, con, lambda *_a, **_kw: None)
    assert "Удалять нечего." in buf.getvalue()

    commands_handlers.handle_agy_cmd("", state, None, con)
    assert "Используй: /agy" in buf.getvalue()
    commands_handlers.handle_agy_cmd("task", state, None, con)
    assert "недоступна" in buf.getvalue()

    switched: list[str] = []
    commands_handlers.handle_model_cmd(
        state,
        choose_model_fn=lambda current: "new-model:4b",
        reset_models_fn=lambda: None,
        preload_fn=lambda _m: None,
        header_fn=lambda _m: None,
        switch_model_fn=lambda _st, model, **_kw: switched.append(model),
    )
    assert switched == ["new-model:4b"]


def test_presenter_model_error_and_reset_outcome(monkeypatch: pytest.MonkeyPatch) -> None:
    buf, con = _buffer_console()
    monkeypatch.setattr(presenter, "console", con)

    presenter.render_model_list_error(ConnectionError("Connection refused"))
    assert "Не удалось подключиться к серверу Ollama." in buf.getvalue()

    presenter.render_model_list_error(RuntimeError("bad [tag]"))
    assert "bad [tag]" in buf.getvalue()

    presenter.render_reset_outcome([], RuntimeError("down"), False)
    assert "Не удалось связаться с Ollama" in buf.getvalue()

    presenter.render_reset_outcome([], None, True)
    assert "Отменяю фоновый прогрев" in buf.getvalue()

    presenter.render_reset_outcome([], None, False)
    assert "Активных моделей в VRAM не найдено." in buf.getvalue()

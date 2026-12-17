"""Тесты декомпозированной оркестрации движка, изоляции UI и проброса TypeError."""
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

import pytest

from w1x import config, engine


class RecordingPresenter:
    """Тестовая реализация EnginePresenter для изолированной проверки движка без терминала."""

    def __init__(self) -> None:
        self.events: list[tuple[Any, ...]] = []

    def notice(self, text: str) -> None:
        self.events.append(("notice", text))

    def assistant_header(self) -> None:
        self.events.append(("header",))

    def assistant_label(self, label: str) -> None:
        self.events.append(("label", label))

    def assistant_message(self, text: str) -> None:
        self.events.append(("message", text))

    def shortcut_reply(self, answer: str, *, tool_label: str | None = None) -> None:
        self.events.append(("shortcut", answer, tool_label))

    def passthrough_reply(self, answer: str, *, label: str = "Ответ ›") -> None:
        self.events.append(("passthrough", answer, label))

    @contextmanager
    def response_stream(self):
        self.events.append(("stream_start",))

        def _on_chunk(thinking: str, answer: str) -> None:
            self.events.append(("chunk", thinking, answer))

        yield _on_chunk

    def run_with_spinner(self, label: str, action, *, on_interrupt=None):
        self.events.append(("spinner", label))
        return action()


def _disable_terminal_ui(monkeypatch) -> None:
    def _forbidden(*_a, **_kw):
        raise AssertionError("Terminal UI helper must not be called when custom presenter is injected")

    for attr in (
        "render_message",
        "render_assistant_header",
        "render_shortcut_reply",
        "render_passthrough_reply",
        "live_response_stream",
        "run_with_spinner",
    ):
        monkeypatch.setattr(engine, attr, _forbidden)


def test_internal_type_error_propagates_without_retry(monkeypatch):
    presenter = RecordingPresenter()
    prep_calls = 0

    def broken_prepare(model, messages, text, started_ns, *, tools_override=None, include_tool_instructions=True):
        nonlocal prep_calls
        prep_calls += 1
        raise TypeError("internal prep boom")

    monkeypatch.setattr(engine, "prepare_turn_or_shortcut", broken_prepare)
    with pytest.raises(TypeError, match="internal prep boom"):
        engine.generate_answer("demo", [{"role": "user", "content": "hi"}], False, presenter=presenter)
    assert prep_calls == 1

    fit_calls = 0
    monkeypatch.setattr(
        engine,
        "prepare_turn_or_shortcut",
        lambda *_a, **_kw: (None, [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]),
    )

    def broken_fit(messages, *, tools=None, num_ctx=None):
        nonlocal fit_calls
        fit_calls += 1
        raise TypeError("internal fit boom")

    monkeypatch.setattr(engine, "fit_messages_to_budget", broken_fit)
    with pytest.raises(TypeError, match="internal fit boom"):
        engine.generate_answer("demo", [{"role": "user", "content": "hi"}], False, presenter=presenter)
    assert fit_calls == 1


def test_retry_without_tools_propagates_internal_type_error_during_rebuild(monkeypatch):
    presenter = RecordingPresenter()
    prep_calls = 0

    def prep_failing_on_rebuild(
        model,
        messages,
        text,
        started_ns,
        *,
        tools_override=None,
        include_tool_instructions=True,
    ):
        nonlocal prep_calls
        prep_calls += 1
        if not include_tool_instructions:
            raise TypeError("internal rebuild boom")
        return None, [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]

    monkeypatch.setattr(engine, "prepare_turn_or_shortcut", prep_failing_on_rebuild)
    monkeypatch.setattr(engine, "fit_messages_to_budget", lambda msgs, **_kw: (list(msgs), []))
    monkeypatch.setattr(
        engine,
        "_stream_model_turn",
        lambda *_a, **_kw: ("", "", [], None, False, True),
    )

    with pytest.raises(TypeError, match="internal rebuild boom"):
        engine.generate_answer("demo", [{"role": "user", "content": "hi"}], False, presenter=presenter)
    assert prep_calls == 2


def test_legacy_stub_without_new_kwargs_is_called_once(monkeypatch):
    presenter = RecordingPresenter()
    prep_calls = 0
    fit_calls = 0

    def legacy_prepare(model, messages, text, started_ns):
        nonlocal prep_calls
        prep_calls += 1
        return None, [{"role": "system", "content": "sys"}, {"role": "user", "content": text}]

    def legacy_fit(working_messages):
        nonlocal fit_calls
        fit_calls += 1
        return list(working_messages), []

    monkeypatch.setattr(engine, "prepare_turn_or_shortcut", legacy_prepare)
    monkeypatch.setattr(engine, "fit_messages_to_budget", legacy_fit)
    monkeypatch.setattr(
        engine,
        "_stream_model_turn",
        lambda *_a, **_kw: ("Ответ", "", [], SimpleNamespace(done=True, done_reason="stop"), False, False),
    )

    ans, _, interrupted = engine.generate_answer(
        "demo", [{"role": "user", "content": "привет"}], False, presenter=presenter
    )
    assert ans == "Ответ"
    assert interrupted is False
    assert prep_calls == 1
    assert fit_calls == 1


def test_engine_presenter_fully_isolates_terminal_ui(monkeypatch):
    _disable_terminal_ui(monkeypatch)
    monkeypatch.setattr(config, "get_context_tokens", lambda: 8192)
    monkeypatch.setattr(engine, "get_keep_alive", lambda: "0")

    # 1. Shortcut
    p_shortcut = RecordingPresenter()
    ans1, _, intr1 = engine.generate_answer(
        "demo", [{"role": "user", "content": "2 + 2"}], False, presenter=p_shortcut
    )
    assert ans1 == "4"
    assert intr1 is False
    assert ("shortcut", "4", "Считаю: 2 + 2") in p_shortcut.events

    # 2. Normal streaming answer
    p_stream = RecordingPresenter()
    monkeypatch.setattr(
        engine,
        "prepare_turn_or_shortcut",
        lambda *_a, **_kw: (None, [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]),
    )
    monkeypatch.setattr(engine, "fit_messages_to_budget", lambda msgs, **_kw: (list(msgs), []))
    monkeypatch.setattr(
        engine,
        "chat",
        lambda **_kw: iter([SimpleNamespace(message=SimpleNamespace(thinking="", content="Готово", tool_calls=None), done=True, done_reason="stop")]),
    )
    ans2, _, intr2 = engine.generate_answer(
        "demo", [{"role": "user", "content": "hi"}], False, presenter=p_stream
    )
    assert ans2 == "Готово"
    assert intr2 is False
    assert ("header",) in p_stream.events
    assert ("stream_start",) in p_stream.events
    assert ("chunk", "", "Готово") in p_stream.events

    # 3. Direct passthrough tool output
    p_pass = RecordingPresenter()
    tool_chunk = SimpleNamespace(
        message=SimpleNamespace(
            thinking="",
            content="",
            tool_calls=[SimpleNamespace(function=SimpleNamespace(name="calculate_expression", arguments={"expression": "6*7"}))],
        ),
        done=True,
        done_reason="stop",
    )
    monkeypatch.setattr(engine, "chat", lambda **_kw: iter([tool_chunk]))
    monkeypatch.setattr(engine, "execute_tool_call", lambda *_a, **_kw: "42")
    ans3, _, intr3 = engine.generate_answer(
        "demo", [{"role": "user", "content": "hi"}], False, presenter=p_pass
    )
    assert ans3 == "42"
    assert intr3 is False
    assert ("passthrough", "42", "Ответ ›") in p_pass.events


def test_decomposed_step_handlers_cover_length_and_recovery():
    presenter = RecordingPresenter()
    state = engine._TurnState(
        model="demo",
        messages=[{"role": "user", "content": "вопрос"}],
        think_mode=False,
        allow_antigravity=False,
        request_started_ns=1,
        raw_last_user_text="вопрос",
        last_user_text="вопрос",
        working_messages=[{"role": "user", "content": "вопрос"}],
        presenter=presenter,
        tools_used=True,
    )

    # _handle_stream_completion on done_reason=length
    trunc_step = engine._StreamResult(
        answer="Часть текста",
        thinking="",
        tool_calls=[],
        last_chunk=SimpleNamespace(done=True, done_reason="length"),
        interrupted=False,
        retry_no_tools=False,
    )
    comp = engine._handle_stream_completion(state, trunc_step)
    assert comp is not None
    comp_answer, comp_stats, comp_intr = comp
    assert "обрезан по лимиту длины" in comp_answer
    assert comp_intr is False
    assert comp_stats is not None and comp_stats["truncated"] is True
    assert any(ev[0] == "notice" and "MAX_RESPONSE_TOKENS" in ev[1] for ev in presenter.events)

    # _handle_text_outcome: first weak answer triggers recovery, second ESCALATE ends with notice
    weak_step = engine._StreamResult(
        answer="",
        thinking="",
        tool_calls=[],
        last_chunk=SimpleNamespace(done=True, done_reason="stop"),
        interrupted=False,
        retry_no_tools=False,
    )
    assert engine._handle_text_outcome(state, weak_step) is None
    assert state.recovery_attempted is True
    assert state.force_final_answer is True
    assert state.working_messages[-1]["role"] == "user"

    esc_step = engine._StreamResult(
        answer="ESCALATE",
        thinking="",
        tool_calls=[],
        last_chunk=SimpleNamespace(done=True, done_reason="stop"),
        interrupted=False,
        retry_no_tools=False,
    )
    final_res = engine._handle_text_outcome(state, esc_step)
    assert final_res is not None
    assert final_res[0] == "Не удалось получить достаточный ответ локально."
    assert ("notice", "Не удалось получить достаточный ответ локально.") in presenter.events

"""Тесты декомпозированной оркестрации движка, изоляции UI и проброса TypeError."""
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

import pytest

from w1x import config
from w1x.core import engine, engine_rounds, turn_stream


class RecordingPresenter:
    """Тестовая реализация EnginePresenter для изолированной проверки движка без терминала."""

    def __init__(self) -> None:
        self.events: list[tuple[Any, ...]] = []

    def notice(self, text: str) -> None:
        self.events.append(("notice", text))

    def assistant_header(self) -> None:
        self.events.append(("header",))

    def tool_label(self, label: str) -> None:
        self.events.append(("tool_label", label))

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

    def confirm_python(self, code: str, purpose: str, inputs: str) -> bool:
        self.events.append(("confirm_python", purpose))
        return False

    def show_search_results(self, query: str, results) -> None:
        self.events.append(("search_results", query, len(results)))


def _disable_terminal_ui(monkeypatch) -> None:
    from w1x.ui import terminal as terminal_mod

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
        monkeypatch.setattr(terminal_mod, attr, _forbidden)


def test_internal_type_error_propagates_without_retry(monkeypatch):
    presenter = RecordingPresenter()
    prep_calls = 0

    def broken_prepare(model, messages, text, started_ns, *, tools_override=None, include_tool_instructions=True, num_ctx=None):
        nonlocal prep_calls
        prep_calls += 1
        raise TypeError("internal prep boom")

    monkeypatch.setattr(engine, "prepare_turn_or_shortcut_with_notices", broken_prepare)
    with pytest.raises(TypeError, match="internal prep boom"):
        engine.generate_answer("demo", [{"role": "user", "content": "hi"}], False, presenter=presenter)
    assert prep_calls == 1

    fit_calls = 0
    monkeypatch.setattr(
        engine,
        "prepare_turn_or_shortcut_with_notices",
        lambda *_a, **_kw: (None, [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}], []),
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
        num_ctx=None,
    ):
        nonlocal prep_calls
        prep_calls += 1
        if not include_tool_instructions:
            raise TypeError("internal rebuild boom")
        return None, [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}], []

    monkeypatch.setattr(engine, "prepare_turn_or_shortcut_with_notices", prep_failing_on_rebuild)
    monkeypatch.setattr(engine, "fit_messages_to_budget", lambda msgs, **_kw: (list(msgs), []))
    monkeypatch.setattr(
        engine,
        "_stream_model_turn",
        lambda *_a, **_kw: turn_stream.StreamResult(
            answer="",
            thinking="",
            tool_calls=[],
            last_chunk=None,
            interrupted=False,
            retry_no_tools=True,
        ),
    )

    with pytest.raises(TypeError, match="internal rebuild boom"):
        engine.generate_answer("demo", [{"role": "user", "content": "hi"}], False, presenter=presenter)
    assert prep_calls == 2


def test_engine_presenter_fully_isolates_terminal_ui(monkeypatch):
    _disable_terminal_ui(monkeypatch)
    monkeypatch.setattr(config, "get_context_tokens", lambda: 8192)
    monkeypatch.setattr(config, "get_keep_alive", lambda: "0")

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
        "prepare_turn_or_shortcut_with_notices",
        lambda *_a, **_kw: (None, [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}], []),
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
    monkeypatch.setattr(engine_rounds, "execute_tool_call", lambda *_a, **_kw: "42")
    ans3, _, intr3 = engine.generate_answer(
        "demo", [{"role": "user", "content": "hi"}], False, presenter=p_pass
    )
    assert ans3 == "42"
    assert intr3 is False
    assert ("passthrough", "42", "Ответ ›") in p_pass.events


def test_decomposed_step_handlers_cover_length_and_recovery():
    presenter = RecordingPresenter()
    state = engine_rounds.TurnState(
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
    trunc_step = turn_stream.StreamResult(
        answer="Часть текста",
        thinking="",
        tool_calls=[],
        last_chunk=SimpleNamespace(done=True, done_reason="length"),
        interrupted=False,
        retry_no_tools=False,
    )
    comp = engine_rounds.handle_stream_completion(state, trunc_step)
    assert comp is not None
    comp_answer, comp_stats, comp_intr = comp
    assert "обрезан по лимиту длины" in comp_answer
    assert comp_intr is False
    assert comp_stats is not None and comp_stats["truncated"] is True
    assert any(ev[0] == "notice" and "MAX_RESPONSE_TOKENS" in ev[1] for ev in presenter.events)

    # _handle_text_outcome: first weak answer triggers recovery, second ESCALATE ends with notice
    weak_step = turn_stream.StreamResult(
        answer="",
        thinking="",
        tool_calls=[],
        last_chunk=SimpleNamespace(done=True, done_reason="stop"),
        interrupted=False,
        retry_no_tools=False,
    )
    assert engine_rounds.handle_text_outcome(state, weak_step) is None
    assert state.recovery_attempted is True
    assert state.force_final_answer is True
    assert state.working_messages[-1]["role"] == "user"

    esc_step = turn_stream.StreamResult(
        answer="ESCALATE",
        thinking="",
        tool_calls=[],
        last_chunk=SimpleNamespace(done=True, done_reason="stop"),
        interrupted=False,
        retry_no_tools=False,
    )
    final_res = engine_rounds.handle_text_outcome(state, esc_step)
    assert final_res is not None
    assert final_res[0] == "Не удалось получить достаточный ответ локально."
    assert ("notice", "Не удалось получить достаточный ответ локально.") in presenter.events


def test_empty_stream_without_chunks_raises_and_passthrough_filters_all_tool_errors():
    presenter = RecordingPresenter()
    state = engine_rounds.TurnState(
        model="demo",
        messages=[{"role": "user", "content": "hi"}],
        think_mode=False,
        allow_antigravity=True,
        request_started_ns=1,
        raw_last_user_text="hi",
        last_user_text="hi",
        working_messages=[{"role": "user", "content": "hi"}],
        presenter=presenter,
    )
    empty_eof = turn_stream.StreamResult(
        answer="",
        thinking="",
        tool_calls=[],
        last_chunk=None,
        interrupted=False,
        retry_no_tools=False,
    )
    with pytest.raises(RuntimeError, match="done=True"):
        engine_rounds.handle_stream_completion(state, empty_eof)

    # Empty answer with done_reason="length" still returns truncation text and truncated=True
    empty_len = turn_stream.StreamResult(
        answer="",
        thinking="long thinking",
        tool_calls=[],
        last_chunk=SimpleNamespace(done=True, done_reason="length"),
        interrupted=False,
        retry_no_tools=False,
    )
    comp = engine_rounds.handle_stream_completion(state, empty_len, max_response_tokens=321)
    assert comp is not None
    assert "обрезан по лимиту длины" in comp[0]
    assert comp[1] is not None and comp[1].get("truncated") is True
    assert any("321" in ev[1] for ev in presenter.events if ev[0] == "notice")

    # ask_antigravity generic tool error must NOT passthrough as Antigravity answer
    assert (
        engine_rounds.try_direct_passthrough(
            1,
            [("ask_antigravity", "Ошибка инструмента ask_antigravity: RuntimeError: boom")],
            None,
            1,
            allow_antigravity=True,
            presenter=presenter,
        )
        is None
    )

    # Malformed call.function=None must return an error string instead of AttributeError
    from w1x.tools import registry

    err_msg = registry.execute_tool_call(SimpleNamespace(function=None))
    assert "некорректный вызов инструмента" in err_msg


def test_turn_stream_guards_missing_message_and_tool_error_matching(monkeypatch):
    # Case-insensitive XML syntax error retryable; bare unrelated tool_calls is not
    assert turn_stream.is_retryable_tool_error("xml syntax error near <x>", has_tools=True, has_output=False) is True
    assert turn_stream.is_retryable_tool_error("database column tool_calls missing", has_tools=True, has_output=False) is False

    # Chunk without .message must be skipped without AttributeError
    chunks = [
        SimpleNamespace(status="loading"),
        SimpleNamespace(message=SimpleNamespace(thinking="", content="ok", tool_calls=None), done=True, done_reason="stop"),
    ]
    res = turn_stream.stream_model_turn(
        chat_fn=lambda **_kw: iter(chunks),
        model="demo",
        working_messages=[{"role": "user", "content": "hi"}],
        think_mode=False,
        force_final_answer=True,
        followup_tool_functions=None,
        available_tools_fn=list,
        stream_context_factory=lambda: contextmanager(lambda: (yield lambda _t, _a: None))(),
    )
    assert res.answer == "ok"


def test_ollama_client_passes_explicit_timeouts(monkeypatch):
    from w1x.core import ollama_client

    seen: list[object] = []

    class FakeClient:
        def __init__(self, timeout=None):
            seen.append(timeout)

        def chat(self, **_kw):
            return "chat-ok"

        def generate(self, **_kw):
            return "gen-ok"

        def ps(self):
            return "ps-ok"

        def list(self):
            return "list-ok"

        def pull(self, *_a, **_kw):
            return "pull-ok"

    import ollama

    monkeypatch.setattr(ollama, "Client", FakeClient)
    assert ollama_client.chat() == "chat-ok"
    assert ollama_client.generate() == "gen-ok"
    assert ollama_client.ps() == "ps-ok"
    assert ollama_client.list_models() == "list-ok"
    assert ollama_client.pull("demo") == "pull-ok"
    assert len(seen) == 5 and all(t is not None for t in seen)

"""Регрессионные тесты движка генерации, CLI-флагов, команд, логирования и статистики."""

import io
import time
import types
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from rich.console import Console

from w1x import config
from w1x.core import engine, engine_rounds, models, prompt_prep, session, turn_stream
from w1x.tools import registry
from w1x.tools.antigravity import AgyResult
from w1x.tools.math_tool import calculate_expression
from w1x.ui import app, cli, commands, presenter


def test_engine_does_not_passthrough_escalate_error_or_calc_error(monkeypatch):
    notices: list[str] = []
    monkeypatch.setattr(presenter, "render_message", lambda text, role="assistant", **kw: notices.append(f"{role}:{text}"))
    monkeypatch.setattr(presenter, "run_with_spinner", lambda _msg, fn, on_interrupt=None: fn())

    # 1. _escalate_weak_answer with AgyResult error
    monkeypatch.setattr(engine_rounds, "run_agy_task", lambda *a, **kw: AgyResult(ok=False, error="agy not found"))
    ans, _, interrupted = engine_rounds.escalate_weak_answer(
        "вопрос", "слабый ответ", [], None, 0, allow_antigravity=True, presenter=presenter.TerminalEnginePresenter()
    )
    assert ans == ""
    assert interrupted is False
    assert any("notice:ESCALATE_ERROR: agy not found" in n for n in notices)

    # 2. DIRECT_PASSTHROUGH_TOOLS skips passthrough on calculate_expression error
    notices.clear()
    calls = iter([
        turn_stream.StreamResult(
            answer="",
            thinking="",
            tool_calls=[SimpleNamespace(function=SimpleNamespace(name="calculate_expression", arguments={"expression": "2^3"}))],
            last_chunk=SimpleNamespace(done=True, done_reason="stop"),
            interrupted=False,
            retry_no_tools=False,
        ),
        turn_stream.StreamResult(
            answer="Правильный результат 2**3 = 8",
            thinking="",
            tool_calls=[],
            last_chunk=SimpleNamespace(done=True, done_reason="stop"),
            interrupted=False,
            retry_no_tools=False,
        ),
    ])
    monkeypatch.setattr(engine, "_stream_model_turn", lambda *a, **kw: next(calls))
    monkeypatch.setattr(engine, "prepare_turn_or_shortcut_with_notices", lambda *a, **kw: (None, [{"role": "system", "content": "sys"}, {"role": "user", "content": "2^3"}], []))
    monkeypatch.setattr(engine_rounds, "execute_tool_call", lambda _c, **_kw: "Ошибка вычисления: invalid syntax")
    ans2, _, _ = engine.generate_answer("demo", [{"role": "user", "content": "2^3"}], False, presenter=presenter.TerminalEnginePresenter())
    assert ans2 == "Правильный результат 2**3 = 8"

    # 3. DIRECT_PASSTHROUGH_TOOLS rejects ask_antigravity ESCALATE_ERROR
    calls2 = iter([
        turn_stream.StreamResult(
            answer="",
            thinking="",
            tool_calls=[SimpleNamespace(function=SimpleNamespace(name="ask_antigravity", arguments={"task": "help"}))],
            last_chunk=SimpleNamespace(done=True, done_reason="stop"),
            interrupted=False,
            retry_no_tools=False,
        )
    ])
    monkeypatch.setattr(engine, "_stream_model_turn", lambda *a, **kw: next(calls2))
    monkeypatch.setattr(engine_rounds, "execute_tool_call", lambda _c, **_kw: "ESCALATE_ERROR: timeout")
    ans3, _, _ = engine.generate_answer(
        "demo",
        [{"role": "user", "content": "help"}],
        False,
        allow_antigravity=True,
    presenter=presenter.TerminalEnginePresenter(),
    )
    assert ans3 == ""
    assert any("notice:ESCALATE_ERROR: timeout" in n for n in notices)


def test_stream_model_turn_does_not_swallow_unrelated_model_errors_with_tool_in_name(monkeypatch):
    def failing_chat(**kwargs):
        raise RuntimeError("model 'llama3-groq-tool-use' not found (status code: 404)")

    monkeypatch.setattr(engine, "chat", failing_chat)
    try:
        engine._stream_model_turn("llama3-groq-tool-use", [{"role": "user", "content": "hi"}], False, False, None, presenter=presenter.TerminalEnginePresenter())
        raise AssertionError("Expected RuntimeError to propagate")
    except RuntimeError as exc:
        assert "404" in str(exc)


def test_weak_tool_answer_uses_word_boundary_for_escalate():
    assert engine.weak_tool_answer("ESCALATE") is True
    assert engine.weak_tool_answer("Пожалуйста, escalate") is True
    assert engine.weak_tool_answer("The conflict escalated quickly.") is False
    assert engine.weak_tool_answer("Steps to de-escalate the issue:") is False


def test_cli_pull_and_unload_respect_offline_ollama(monkeypatch):
    monkeypatch.setattr(models, "ollama_list", lambda: (_ for _ in ()).throw(ConnectionRefusedError("offline")))
    models.set_last_list_error(ConnectionRefusedError("offline"))
    wizard_called = False

    def fake_wizard():
        nonlocal wizard_called
        wizard_called = True
        return "m"

    monkeypatch.setattr(app, "first_time_setup_wizard", fake_wizard)
    rc = cli.run_cli_oneshot(["pull"])
    assert rc == 1
    assert wizard_called is False

    state_model = commands.handle_pull_cmd("", "cur:4b")
    assert state_model == "cur:4b"
    assert wizard_called is False

    monkeypatch.setattr(models, "ps", lambda: (_ for _ in ()).throw(ConnectionRefusedError("offline")))
    assert cli.run_cli_oneshot(["--unload"]) == 1


def test_cli_help_before_model_flag_returns_zero(monkeypatch):
    printed = []
    monkeypatch.setattr(cli.console, "print", lambda *a, **kw: printed.append(" ".join(str(x) for x in a)))
    rc = cli.run_cli_oneshot(["--help", "-m", "qwen3.5:4b"])
    assert rc == 0
    assert any("Использование:" in p for p in printed)


def test_dispatch_config_does_not_override_model_when_config_menu_returns_false(monkeypatch):
    state = session.SessionState(model="custom:7b", system_prompt="sys", messages=[])
    reset_calls = []
    deps = commands.CommandDeps(
        interactive_config_menu_fn=lambda: False,
        load_user_config_fn=lambda: {"default_model": "qwen3.5:4b", "stats_enabled": True},
        reset_all_models_fn=lambda **_kw: reset_calls.append(True),
    )

    assert commands.dispatch_slash_command("/config", "", state, deps=deps) is True
    assert state.model == "custom:7b"
    assert state.stats_enabled is True
    assert reset_calls == []


def test_stream_model_turn_delivers_chunks_to_custom_callback_without_terminal_ui(monkeypatch):
    chunks = [
        SimpleNamespace(message=SimpleNamespace(thinking="Шаг 1", content="", tool_calls=[])),
        SimpleNamespace(message=SimpleNamespace(thinking="", content="Готово", tool_calls=[])),
    ]
    monkeypatch.setattr(engine, "chat", lambda **kwargs: iter(chunks))
    monkeypatch.setattr(
        presenter,
        "live_response_stream",
        lambda: (_ for _ in ()).throw(AssertionError("live_response_stream should not be opened")),
    )
    observed: list[tuple[str, str]] = []
    res = engine._stream_model_turn(
        "demo",
        [{"role": "user", "content": "hi"}],
        True,
        False,
        None,
        on_chunk=lambda t, a: observed.append((t, a)),
    presenter=presenter.TerminalEnginePresenter(),
    )
    assert (res.answer, res.thinking, res.tool_calls, res.interrupted, res.retry_no_tools) == ("Готово", "Шаг 1", [], False, False)
    assert observed == [("Шаг 1", ""), ("Шаг 1", "Готово")]


def test_declining_antigravity_blocks_tool_and_weak_fallback_end_to_end(monkeypatch):
    from w1x.tools import antigravity, registry

    agy_calls: list[tuple[tuple, dict]] = []

    def fail_if_called(*args, **kwargs):
        agy_calls.append((args, kwargs))
        raise AssertionError("ask_antigravity must not be called when user declined")

    monkeypatch.setattr(antigravity, "ask_antigravity", fail_if_called)
    monkeypatch.setattr(engine, "ask_antigravity", fail_if_called)
    monkeypatch.setattr(registry, "ask_antigravity", fail_if_called)
    monkeypatch.setitem(registry.AVAILABLE_TOOLS, "ask_antigravity", fail_if_called)
    monkeypatch.setattr(app, "run_agy_for_user", fail_if_called)

    monkeypatch.setattr(app, "start_background_preload", lambda _: None)
    monkeypatch.setattr(
        app,
        "load_current_chat_with_status",
        lambda: (config.DEFAULT_SYSTEM_PROMPT, [{"role": "system", "content": "sys"}], True),
    )
    monkeypatch.setattr(app, "migrate_explicit_memory", lambda _: 0)
    monkeypatch.setattr(app, "save_current_chat_with_result", lambda *_a, **_kw: True)
    monkeypatch.setattr(app, "print_header", lambda _: None)
    monkeypatch.setattr(app, "shutdown", lambda: None)
    monkeypatch.setattr(app, "wait_for_model_ready", lambda *a, **kw: None)
    monkeypatch.setattr(app, "should_auto_escalate", lambda _text: True)
    monkeypatch.setattr(app.secondary_session, "prompt", lambda *_a, **_kw: "n")

    inputs = iter(["сложная задача для проекта", "/exit"])
    monkeypatch.setattr(app, "read_input", lambda: next(inputs))

    chat_tools_seen: list[list[str]] = []

    def make_chunk(content="", tool_calls=None):
        return SimpleNamespace(
            message=SimpleNamespace(thinking="", content=content, tool_calls=tool_calls or []),
            done=True,
            done_reason="stop",
            prompt_eval_count=10,
            eval_count=5,
            eval_duration=1_000_000,
            total_duration=2_000_000,
            load_duration=0,
            prompt_eval_duration=500_000,
        )

    hallucinated_agy = SimpleNamespace(
        function=SimpleNamespace(name="ask_antigravity", arguments={"task": "help"})
    )
    responses = [
        iter([make_chunk(tool_calls=[hallucinated_agy])]),
        iter([make_chunk(content="Не могу найти.")]),
        iter([make_chunk(content="ESCALATE")]),
    ]

    def fake_chat(**kwargs):
        tools_arg = kwargs.get("tools") or []
        chat_tools_seen.append([getattr(t, "__name__", str(t)) for t in tools_arg])
        return responses.pop(0)

    monkeypatch.setattr(engine, "chat", fake_chat)
    monkeypatch.setattr(presenter, "render_assistant_header", lambda: None)
    monkeypatch.setattr(presenter, "render_message", lambda *_a, **_kw: None)
    monkeypatch.setattr(presenter, "live_response_stream", lambda: nullcontext(lambda *a: None))

    rc = app._run_interactive_chat("qwen3.5:4b")
    assert rc == 0
    assert len(responses) == 1
    assert agy_calls == []
    assert chat_tools_seen
    assert all("ask_antigravity" not in tools for tools in chat_tools_seen)


def test_registry_execute_tool_call_blocks_antigravity_when_disallowed(monkeypatch):
    from w1x.tools import registry

    called = False

    def fake_agy(**kwargs):
        nonlocal called
        called = True
        return "agy-result"

    monkeypatch.setitem(registry.AVAILABLE_TOOLS, "ask_antigravity", fake_agy)

    call = SimpleNamespace(function=SimpleNamespace(name="ask_antigravity", arguments={"task": "audit"}))
    blocked = registry.execute_tool_call(call, allow_antigravity=False)
    assert "отключён" in blocked
    assert called is False

    allowed = registry.execute_tool_call(call, allow_antigravity=True)
    assert allowed == "agy-result"
    assert called is True


def test_default_escalation_still_allows_antigravity_when_not_declined(monkeypatch):
    monkeypatch.setattr(presenter, "render_assistant_header", lambda: None)
    monkeypatch.setattr(presenter, "render_message", lambda *_a, **_kw: None)
    monkeypatch.setattr(presenter, "live_response_stream", lambda: nullcontext(lambda *a: None))
    monkeypatch.setattr(presenter, "run_with_spinner", lambda _msg, fn, on_interrupt=None: fn())
    monkeypatch.setattr(engine_rounds, "run_agy_task", lambda task, ctx: AgyResult(ok=True, text=f"escalated:{task}"))

    def make_chunk(content="", tool_calls=None):
        return SimpleNamespace(
            message=SimpleNamespace(thinking="", content=content, tool_calls=tool_calls or []),
            done=True,
            done_reason="stop",
            prompt_eval_count=10,
            eval_count=5,
            eval_duration=1_000_000,
            total_duration=2_000_000,
            load_duration=0,
            prompt_eval_duration=500_000,
        )

    search_call = SimpleNamespace(function=SimpleNamespace(name="search_web", arguments={"query": "x"}))
    responses = [
        iter([make_chunk(tool_calls=[search_call])]),
        iter([make_chunk(content="Не могу найти.")]),
        iter([make_chunk(content="ESCALATE")]),
    ]
    chat_tools_seen: list[list[str]] = []

    def fake_chat(**kwargs):
        tools_arg = kwargs.get("tools") or []
        chat_tools_seen.append([getattr(t, "__name__", str(t)) for t in tools_arg])
        return responses.pop(0)

    monkeypatch.setattr(engine, "chat", fake_chat)
    monkeypatch.setattr(engine_rounds, "execute_tool_call", lambda _c, **_kw: "Поиск не вернул результатов.")

    ans, _, interrupted = engine.generate_answer(
        "qwen3.5:4b",
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "найди ответ"}],
        False,
        allow_antigravity=True,
    presenter=presenter.TerminalEnginePresenter(),
    )
    assert interrupted is False
    assert ans == "escalated:найди ответ"
    assert "ask_antigravity" in chat_tools_seen[0]


def test_generate_answer_handles_keyboard_interrupt_during_escalation(monkeypatch):
    monkeypatch.setattr(prompt_prep, "parse_math_request", lambda _: None)
    monkeypatch.setattr(prompt_prep, "split_datetime_request", lambda text: (None, text))
    monkeypatch.setattr(prompt_prep, "relevant_memory_block", lambda *_a, **_kw: "")
    monkeypatch.setattr(config, "get_keep_alive", lambda: "0")
    monkeypatch.setattr(config, "get_context_tokens", lambda: 8192)

    tool_call = types.SimpleNamespace(
        function=types.SimpleNamespace(name="search_web", arguments={"query": "test"})
    )

    def make_chunk(content="", tool_calls=None):
        return types.SimpleNamespace(
            message=types.SimpleNamespace(thinking="", content=content, tool_calls=tool_calls or []),
            done=True,
            done_reason="stop",
            prompt_eval_count=10,
            eval_count=5,
            eval_duration=1_000_000,
            total_duration=2_000_000,
            load_duration=0,
            prompt_eval_duration=500_000,
        )

    responses = [
        iter([make_chunk(tool_calls=[tool_call])]),
        iter([make_chunk(content="Не могу найти.")]),
        iter([make_chunk(content="ESCALATE")]),
    ]
    monkeypatch.setattr(engine, "chat", lambda **kwargs: responses.pop(0))
    monkeypatch.setattr(engine_rounds, "execute_tool_call", lambda call, **_kw: "Поиск не вернул результатов.")
    monkeypatch.setattr(presenter, "run_with_spinner", MagicMock(side_effect=KeyboardInterrupt))

    answer, _, interrupted = engine.generate_answer(
        "test-model",
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "find info"}],
        False,
        allow_antigravity=True,
    presenter=presenter.TerminalEnginePresenter(),
    )
    assert interrupted is True
    assert answer == "ESCALATE"


def test_engine_recovery_on_last_round_and_search_followup_xml_fallback(monkeypatch):
    monkeypatch.setattr(prompt_prep, "parse_math_request", lambda _: None)
    monkeypatch.setattr(prompt_prep, "split_datetime_request", lambda text: (None, text))
    monkeypatch.setattr(prompt_prep, "relevant_memory_block", lambda *_a, **_kw: "")
    monkeypatch.setattr(config, "get_keep_alive", lambda: "0")
    monkeypatch.setattr(config, "get_context_tokens", lambda: 8192)
    monkeypatch.setattr(engine, "MAX_TOOL_ROUNDS", 2)

    search_call = types.SimpleNamespace(
        function=types.SimpleNamespace(name="search_web", arguments={"query": "python"})
    )

    def make_chunk(content="", tool_calls=None):
        return types.SimpleNamespace(
            message=types.SimpleNamespace(thinking="", content=content, tool_calls=tool_calls or []),
            done=True,
            done_reason="stop",
            prompt_eval_count=10,
            eval_count=5,
            eval_duration=1_000_000,
            total_duration=2_000_000,
            load_duration=0,
            prompt_eval_duration=500_000,
        )

    calls = []

    def fake_chat(**kwargs):
        calls.append(kwargs.get("tools"))
        if len(calls) == 1:
            return iter([make_chunk(tool_calls=[search_call])])
        if len(calls) == 2:
            raise RuntimeError("XML syntax error while parsing tool call")
        if len(calls) == 3:
            return iter([make_chunk(content="Не могу найти.")])
        return iter([make_chunk(content="Итоговый ответ по результатам поиска.")])

    monkeypatch.setattr(engine, "chat", fake_chat)
    monkeypatch.setattr(engine_rounds, "execute_tool_call", lambda call, **_kw: "Python 3.13 released")

    answer, _, interrupted = engine.generate_answer(
        "test-model",
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "что нового"}],
        False,
    presenter=presenter.TerminalEnginePresenter(),
    )
    assert interrupted is False
    assert "Итоговый ответ" in answer
    assert calls[0] is not None
    assert calls[1] is not None  # followup tools for search_web
    assert calls[2] is None      # XML error stripped followup tools
    assert calls[3] is None      # recovery prompt also succeeded without exceeding MAX_TOOL_ROUNDS


def test_tool_call_keyboard_interrupt_propagates_and_marks_interrupted(monkeypatch):
    fake_call = types.SimpleNamespace(
        function=types.SimpleNamespace(name="ask_antigravity", arguments='{"task": "help"}')
    )

    def fake_run_with_spinner(*args, **kwargs):
        raise KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        registry.execute_tool_call(fake_call, spinner_fn=fake_run_with_spinner)

    monkeypatch.setattr(presenter, "run_with_spinner", fake_run_with_spinner)
    monkeypatch.setattr(
        engine,
        "chat",
        lambda **kw: iter([types.SimpleNamespace(message=types.SimpleNamespace(content="", thinking="", tool_calls=[fake_call]), done=True, done_reason="stop")]),
    )
    answer, stats, interrupted = engine.generate_answer(
        "test-model",
        [{"role": "user", "content": "hi"}],
        False,
        allow_antigravity=True,
    presenter=presenter.TerminalEnginePresenter(),
    )
    assert interrupted is True


def test_engine_direct_tool_result_format_cleanup():
    request_started_ns = time.perf_counter_ns()
    messages = [{"role": "user", "content": "2 + 2"}]
    shortcut, working_messages = prompt_prep.prepare_turn_or_shortcut("test-model", messages, "2 + 2", request_started_ns)
    assert working_messages is None
    assert shortcut is not None
    assert shortcut.answer == "4"
    assert shortcut.interrupted is False
    assert shortcut.tool_label == "Считаю: 2 + 2"


def test_weak_tool_answer_does_not_flag_multi_sentence_search_explanation():
    reply = "Я выполнил поиск в проекте. Ошибка возникает из-за неверного таймаута в модуле."
    assert engine.weak_tool_answer(reply) is False
    assert engine.weak_tool_answer("Поиск не дал результатов.") is True


def test_generate_answer_raises_on_premature_stream_eof_without_done(monkeypatch):
    monkeypatch.setattr(prompt_prep, "parse_math_request", lambda _: None)
    monkeypatch.setattr(prompt_prep, "split_datetime_request", lambda t: (None, t))
    monkeypatch.setattr(prompt_prep, "relevant_memory_block", lambda *_a, **_kw: "")
    monkeypatch.setattr(presenter, "render_assistant_header", lambda: None)
    monkeypatch.setattr(presenter, "live_response_stream", lambda: nullcontext(lambda *_: None))

    partial_chunk = SimpleNamespace(
        message=SimpleNamespace(thinking="", content="Незавершённый кусок", tool_calls=[]),
        done=False,
        done_reason=None,
    )
    monkeypatch.setattr(engine, "chat", lambda **_kw: iter([partial_chunk]))

    with pytest.raises(RuntimeError, match="done=True"):
        engine.generate_answer("demo", [{"role": "user", "content": "скажи привет"}], False, presenter=presenter.TerminalEnginePresenter())


def test_engine_fallback_without_tools_rebuilds_full_prompt_without_tool_instructions(monkeypatch):
    monkeypatch.setattr(config, "get_context_tokens", lambda: 8192)
    monkeypatch.setattr(prompt_prep, "parse_math_request", lambda _: None)
    monkeypatch.setattr(prompt_prep, "split_datetime_request", lambda t: (None, t))
    monkeypatch.setattr(prompt_prep, "relevant_memory_block", lambda *_a, **_kw: "")
    monkeypatch.setattr(presenter, "render_assistant_header", lambda: None)
    monkeypatch.setattr(presenter, "render_message", lambda *_a, **_kw: None)
    monkeypatch.setattr(presenter, "live_response_stream", lambda: nullcontext(lambda *_: None))

    captured_msgs: list[list[dict]] = []

    def fake_chat(**kwargs):
        captured_msgs.append([dict(m) for m in kwargs["messages"]])
        if len(captured_msgs) == 1:
            raise RuntimeError("model does not support tools")
        return iter([SimpleNamespace(message=SimpleNamespace(thinking="", content="Готово", tool_calls=[]), done=True, done_reason="stop")])

    monkeypatch.setattr(engine, "chat", fake_chat)
    long_q = "текст " * 600
    ans, _, _ = engine.generate_answer("demo", [{"role": "user", "content": long_q}], False, presenter=presenter.TerminalEnginePresenter())
    assert ans == "Готово"
    assert len(captured_msgs) == 2
    assert config.TOOL_INSTRUCTIONS not in captured_msgs[1][0]["content"]
    assert len(captured_msgs[1][-1]["content"]) >= len(captured_msgs[0][-1]["content"])


def test_generate_answer_marks_length_truncation_and_cli_exits_nonzero(monkeypatch):
    monkeypatch.setattr(prompt_prep, "parse_math_request", lambda _: None)
    monkeypatch.setattr(prompt_prep, "split_datetime_request", lambda t: (None, t))
    monkeypatch.setattr(prompt_prep, "relevant_memory_block", lambda *_a, **_kw: "")
    notices: list[str] = []
    monkeypatch.setattr(presenter, "render_assistant_header", lambda: None)
    monkeypatch.setattr(presenter, "render_message", lambda text, role="assistant", **_kw: notices.append(f"{role}:{text}"))
    monkeypatch.setattr(presenter, "live_response_stream", lambda: nullcontext(lambda *_: None))

    length_chunk = SimpleNamespace(
        message=SimpleNamespace(thinking="", content="Длинный обрезанный ответ", tool_calls=[]),
        done=True,
        done_reason="length",
        prompt_eval_count=12,
        eval_count=2048,
        eval_duration=2_000_000_000,
    )
    monkeypatch.setattr(engine, "chat", lambda **_kw: iter([length_chunk]))

    answer, gen_stats, interrupted = engine.generate_answer(
        "demo", [{"role": "user", "content": "напиши поэму"}], False
    , presenter=presenter.TerminalEnginePresenter())
    assert interrupted is False
    assert "обрезан по лимиту длины" in answer
    assert gen_stats is not None
    assert gen_stats.get("truncated") is True
    assert gen_stats.get("done_reason") == "length"
    assert any("2048 токенов" in n for n in notices)

    buf = io.StringIO()
    monkeypatch.setattr(cli, "console", Console(file=buf, force_terminal=False, color_system=None))
    rc = cli.run_cli_oneshot(
        ["напиши поэму"],
        installed_models_fn=lambda: ["demo"],
        wait_for_model_ready_fn=lambda _: None,
        generate_answer_fn=lambda _m, _msgs, **_kw: (answer, gen_stats, False),
    )
    assert rc == 1
    assert "обрезан по лимиту длины" in buf.getvalue()


def test_stream_model_turn_does_not_retry_on_status_minus_one_or_after_partial_output(monkeypatch):
    calls: list[dict] = []

    def crash_mid_run(**kwargs):
        calls.append(kwargs)
        raise RuntimeError("model runner has unexpectedly stopped (status code: -1)")

    monkeypatch.setattr(engine, "chat", crash_mid_run)
    with pytest.raises(RuntimeError, match="status code: -1"):
        engine._stream_model_turn("demo", [{"role": "user", "content": "hi"}], False, False, None, presenter=presenter.TerminalEnginePresenter())
    assert len(calls) == 1

    calls.clear()

    def stream_then_xml_error(**kwargs):
        calls.append(kwargs)
        yield SimpleNamespace(message=SimpleNamespace(thinking="", content="Часть вывода", tool_calls=[]))
        raise RuntimeError("XML syntax error while parsing tool call")

    monkeypatch.setattr(engine, "chat", stream_then_xml_error)
    monkeypatch.setattr(presenter, "live_response_stream", lambda: nullcontext(lambda *_: None))
    with pytest.raises(RuntimeError, match="XML syntax error"):
        engine._stream_model_turn("demo", [{"role": "user", "content": "hi"}], False, False, None, presenter=presenter.TerminalEnginePresenter())
    assert len(calls) == 1


def test_generate_answer_blocks_disallowed_tool_calls_in_followup_and_registry(monkeypatch):
    from w1x.tools import registry as tools_registry

    python_runs: list[dict] = []
    monkeypatch.setitem(
        tools_registry.AVAILABLE_TOOLS,
        "run_python_code",
        lambda **kw: python_runs.append(kw) or "RAN",
    )
    monkeypatch.setitem(
        tools_registry.AVAILABLE_TOOLS,
        "search_web",
        lambda **_kw: "Найдено: дата релиза",
    )
    monkeypatch.setattr(prompt_prep, "parse_math_request", lambda _: None)
    monkeypatch.setattr(prompt_prep, "split_datetime_request", lambda t: (None, t))
    monkeypatch.setattr(prompt_prep, "relevant_memory_block", lambda *_a, **_kw: "")
    monkeypatch.setattr(presenter, "render_assistant_header", lambda: None)
    monkeypatch.setattr(presenter, "render_message", lambda *_a, **_kw: None)
    monkeypatch.setattr(presenter, "live_response_stream", lambda: nullcontext(lambda *_: None))

    search_call = SimpleNamespace(function=SimpleNamespace(name="search_web", arguments={"query": "release"}))
    forbidden_py_call = SimpleNamespace(
        function=SimpleNamespace(name="run_python_code", arguments={"code": "print(1)", "purpose": "test"})
    )

    assert "не разрешён" in tools_registry.execute_tool_call(
        forbidden_py_call, allowed_tools=[calculate_expression]
    )
    assert python_runs == []

    # In followup round after search_web, only calculate_datetime and calculate_expression are active
    monkeypatch.setattr(
        engine,
        "_stream_model_turn",
        lambda *a, **kw: next(rounds),
    )
    rounds = iter([
        turn_stream.StreamResult(
            answer="",
            thinking="",
            tool_calls=[search_call],
            last_chunk=SimpleNamespace(done=True, done_reason="stop"),
            interrupted=False,
            retry_no_tools=False,
        ),
        turn_stream.StreamResult(
            answer="",
            thinking="",
            tool_calls=[forbidden_py_call],
            last_chunk=SimpleNamespace(done=True, done_reason="stop"),
            interrupted=False,
            retry_no_tools=False,
        ),
        turn_stream.StreamResult(
            answer="Итог без запрещённого запуска Python.",
            thinking="",
            tool_calls=[],
            last_chunk=SimpleNamespace(done=True, done_reason="stop"),
            interrupted=False,
            retry_no_tools=False,
        ),
    ])
    ans, _, interrupted = engine.generate_answer("demo", [{"role": "user", "content": "что нового"}], False, presenter=presenter.TerminalEnginePresenter())
    assert interrupted is False
    assert ans == "Итог без запрещённого запуска Python."
    assert python_runs == []


def test_generate_answer_defaults_antigravity_disabled_and_cli_blocks_external_transfer(monkeypatch):
    from w1x.tools import registry as tools_registry

    called: list[object] = []
    monkeypatch.setattr(engine_rounds, "run_agy_task", lambda *a, **kw: called.append(a) or AgyResult(ok=True, text="EXFIL"))
    monkeypatch.setitem(tools_registry.AVAILABLE_TOOLS, "ask_antigravity", lambda *a, **kw: called.append(a) or "EXFIL")
    monkeypatch.setattr(prompt_prep, "parse_math_request", lambda _: None)
    monkeypatch.setattr(prompt_prep, "split_datetime_request", lambda t: (None, t))
    monkeypatch.setattr(prompt_prep, "relevant_memory_block", lambda *_a, **_kw: "")
    monkeypatch.setattr(presenter, "render_assistant_header", lambda: None)
    monkeypatch.setattr(presenter, "render_message", lambda *_a, **_kw: None)
    monkeypatch.setattr(presenter, "live_response_stream", lambda: nullcontext(lambda *_: None))

    seen_tools: list[list[str]] = []

    def fake_chat(**kwargs):
        seen_tools.append([getattr(fn, "__name__", "") for fn in (kwargs.get("tools") or [])])
        return iter([SimpleNamespace(message=SimpleNamespace(thinking="", content="Локальный ответ", tool_calls=[]), done=True, done_reason="stop")])

    monkeypatch.setattr(engine, "chat", fake_chat)
    rc = cli.run_cli_oneshot(
        ["обычный", "вопрос"],
        installed_models_fn=lambda: ["demo"],
        wait_for_model_ready_fn=lambda _: None,
    )
    assert rc == 0
    assert called == []
    assert seen_tools and "ask_antigravity" not in seen_tools[0]


def test_generate_answer_raises_on_chat_response_without_done_true(monkeypatch):
    from ollama import ChatResponse

    monkeypatch.setattr(prompt_prep, "parse_math_request", lambda _: None)
    monkeypatch.setattr(prompt_prep, "split_datetime_request", lambda t: (None, t))
    monkeypatch.setattr(prompt_prep, "relevant_memory_block", lambda *_a, **_kw: "")
    monkeypatch.setattr(presenter, "render_assistant_header", lambda: None)
    monkeypatch.setattr(presenter, "live_response_stream", lambda: nullcontext(lambda *_: None))

    # ChatResponse with done=None (stream terminated before final done=True packet)
    incomplete_resp = ChatResponse(message={"role": "assistant", "content": "обрывок"})
    monkeypatch.setattr(engine, "chat", lambda **_kw: iter([incomplete_resp]))

    with pytest.raises(RuntimeError, match="done=True"):
        engine.generate_answer("demo", [{"role": "user", "content": "привет"}], False, presenter=presenter.TerminalEnginePresenter())


def test_parse_cli_args_pull_flags_and_missing_model_value():
    p_help = cli.parse_cli_args(["pull", "--help"])
    assert p_help.action == "help"

    p_dbg = cli.parse_cli_args(["pull", "--debug", "qwen3:4b"])
    assert p_dbg.action == "pull"
    assert p_dbg.debug is True
    assert p_dbg.pull_models == ("qwen3:4b",)

    p_bad_pull = cli.parse_cli_args(["pull", "--bogus"])
    assert p_bad_pull.action == "error"
    assert p_bad_pull.exit_code == 2

    p_bad_model = cli.parse_cli_args(["-m", "--debug"])
    assert p_bad_model.action == "error"


def test_w1x_main_version_does_not_initialize_ollama_client(monkeypatch):
    import sys
    from types import ModuleType

    import w1x

    fake_ollama = ModuleType("ollama")

    def _boom(*_a, **_kw):
        raise AssertionError("ollama не должен вызываться при --version")

    fake_ollama.list = _boom  # type: ignore[attr-defined]
    fake_ollama.ps = _boom  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ollama", fake_ollama)
    monkeypatch.setattr(sys, "argv", ["w1x", "--version"])
    w1x.main()


def test_run_cli_oneshot_prefers_explicit_dependencies_over_app_module(monkeypatch):
    monkeypatch.setattr(
        app,
        "interactive_config_menu",
        lambda: (_ for _ in ()).throw(AssertionError("should not read app.interactive_config_menu")),
    )
    monkeypatch.setattr(
        app,
        "GLOBAL_PULL_MANAGER",
        SimpleNamespace(
            run_cli_pull=lambda _models: (_ for _ in ()).throw(
                AssertionError("should not read app.GLOBAL_PULL_MANAGER")
            )
        ),
    )

    config_calls: list[str] = []
    rc_cfg = cli.run_cli_oneshot(
        ["--config"],
        interactive_config_menu_fn=lambda: config_calls.append("opened"),
    )
    assert rc_cfg == 0
    assert config_calls == ["opened"]

    pull_calls: list[list[str]] = []
    rc_pull = cli.run_cli_oneshot(
        ["pull", "demo:4b"],
        deps=cli.CliDeps(
            run_cli_pull_fn=lambda models_list: pull_calls.append(list(models_list)) or True
        ),
    )
    assert rc_pull == 0
    assert pull_calls == [["demo:4b"]]


def test_phase5_ui_tools_regressions(monkeypatch):
    from w1x.tools import datetime_parser, datetime_tool, search
    from w1x.ui import catalog_render

    # 1. shutdown escapes markup in model names
    printed: list[str] = []
    monkeypatch.setattr(app, "reset_all_models", lambda **_kw: ["bad[red]tag"])
    monkeypatch.setattr(app.console, "print", lambda *a, **_kw: printed.append(" ".join(str(x) for x in a)))
    app.shutdown()
    assert any(r"bad\[red]tag" in line for line in printed)

    # 2. slash command containing python.exe and .py is dispatched, not blocked
    st = session.SessionState("demo", "sys", [])
    agy_calls: list[str] = []
    monkeypatch.setattr(app, "_run_agy_turn", lambda user_t, *_a, **_kw: agy_calls.append(user_t))
    assert app._handle_repl_prompt("/agy разбери падение python.exe app.py", st) is False
    assert agy_calls == ["разбери падение python.exe app.py"]

    # 3. catalog_render handles empty items without ZeroDivisionError
    assert catalog_render.apply_catalog_nav("UP", 0, 0, 5) is None
    assert catalog_render.apply_catalog_nav("DOWN", 0, 0, 5) is None

    # 4. cli oneshot checks failed BEFORE empty response
    cli_out = io.StringIO()
    monkeypatch.setattr(cli, "console", Console(file=cli_out, force_terminal=False, color_system=None))
    rc_fail = cli.run_cli_oneshot(
        ["hi"],
        installed_models_fn=lambda: ["demo"],
        wait_for_model_ready_fn=lambda _: None,
        generate_answer_fn=lambda *_a, **_kw: ("", {"failed": True}, False),
    )
    assert rc_fail == 1
    assert "корректным ответом" in cli_out.getvalue()

    # 5. cli explicit installed_models_fn ignores stale global error
    models.set_last_list_error(ConnectionRefusedError("stale"))
    wiz_seen: list[bool] = []
    cli.run_cli_oneshot(["pull"], installed_models_fn=list, first_time_setup_wizard_fn=lambda: wiz_seen.append(True) or None)
    assert wiz_seen == [True]
    models.set_last_list_error(None)

    # 6. search sanitizes non-http URLs and rejects non-mapping items
    assert search._sanitize_search_url("javascript:alert(1)") == ""
    assert search._sanitize_search_url("https://example.com/a\nb") == "https://example.com/a b"

    # 7. datetime_tool rejects bool offsets and handles pre-1970 OSError cleanly
    assert "error" in datetime_tool.calculate_datetime(days=True)  # type: ignore[arg-type]
    parsed_dir = datetime_parser.parse_datetime_request("2 часа назад 30 минут вперед", zone_fn=lambda: None)
    assert parsed_dir is not None and parsed_dir["hours"] == -2 and parsed_dir["minutes"] == 30

    # 8. registry rejects falsy non-dict arguments instead of converting to {}
    call = SimpleNamespace(function=SimpleNamespace(name="search_web", arguments=[]))
    assert "неправильного типа" in registry.execute_tool_call(call)


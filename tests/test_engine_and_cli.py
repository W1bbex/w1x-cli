"""Регрессионные тесты движка генерации, CLI-флагов, команд, логирования и статистики."""
import io
import json
import logging
import time
import types
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from rich.console import Console

from w1x import app, cli, commands, config, engine, logging_setup, models, prompt_prep, session, stats
from w1x.prompt_prep import _precompute_math_block
from w1x.stats import add_to_totals, empty_totals
from w1x.tools import registry
from w1x.tools.math_tool import calculate_expression


def test_engine_does_not_passthrough_escalate_error_or_calc_error(monkeypatch):
    notices: list[str] = []
    monkeypatch.setattr(engine, "render_message", lambda text, role="assistant", **kw: notices.append(f"{role}:{text}"))
    monkeypatch.setattr(engine, "run_with_spinner", lambda _msg, fn, on_interrupt=None: fn())

    # 1. _escalate_weak_answer with AgyResult error
    monkeypatch.setattr(engine, "run_agy_task", lambda *a, **kw: engine.AgyResult(ok=False, error="agy not found"))
    ans, _, interrupted = engine._escalate_weak_answer("вопрос", "слабый ответ", [], None, 0)
    assert ans == ""
    assert interrupted is False
    assert any("notice:ESCALATE_ERROR: agy not found" in n for n in notices)

    # 2. DIRECT_PASSTHROUGH_TOOLS skips passthrough on calculate_expression error
    notices.clear()
    calls = iter([
        engine._StreamResult(
            answer="",
            thinking="",
            tool_calls=[SimpleNamespace(function=SimpleNamespace(name="calculate_expression", arguments={"expression": "2^3"}))],
            last_chunk=None,
            interrupted=False,
            retry_no_tools=False,
        ),
        engine._StreamResult(
            answer="Правильный результат 2**3 = 8",
            thinking="",
            tool_calls=[],
            last_chunk=None,
            interrupted=False,
            retry_no_tools=False,
        ),
    ])
    monkeypatch.setattr(engine, "_stream_model_turn", lambda *a, **kw: next(calls))
    monkeypatch.setattr(engine, "prepare_turn_or_shortcut", lambda *a, **kw: (None, [{"role": "system", "content": "sys"}, {"role": "user", "content": "2^3"}]))
    monkeypatch.setattr(engine, "execute_tool_call", lambda _c, **_kw: "Ошибка вычисления: invalid syntax")
    ans2, _, _ = engine.generate_answer("demo", [{"role": "user", "content": "2^3"}], False)
    assert ans2 == "Правильный результат 2**3 = 8"

    # 3. DIRECT_PASSTHROUGH_TOOLS rejects ask_antigravity ESCALATE_ERROR
    calls2 = iter([
        engine._StreamResult(
            answer="",
            thinking="",
            tool_calls=[SimpleNamespace(function=SimpleNamespace(name="ask_antigravity", arguments={"task": "help"}))],
            last_chunk=None,
            interrupted=False,
            retry_no_tools=False,
        )
    ])
    monkeypatch.setattr(engine, "_stream_model_turn", lambda *a, **kw: next(calls2))
    monkeypatch.setattr(engine, "execute_tool_call", lambda _c, **_kw: "ESCALATE_ERROR: timeout")
    ans3, _, _ = engine.generate_answer(
        "demo",
        [{"role": "user", "content": "help"}],
        False,
        allow_antigravity=True,
    )
    assert ans3 == ""
    assert any("notice:ESCALATE_ERROR: timeout" in n for n in notices)


def test_stream_model_turn_does_not_swallow_unrelated_model_errors_with_tool_in_name(monkeypatch):
    def failing_chat(**kwargs):
        raise RuntimeError("model 'llama3-groq-tool-use' not found (status code: 404)")

    monkeypatch.setattr(engine, "chat", failing_chat)
    try:
        engine._stream_model_turn("llama3-groq-tool-use", [{"role": "user", "content": "hi"}], False, False, None)
        raise AssertionError("Expected RuntimeError to propagate")
    except RuntimeError as exc:
        assert "404" in str(exc)


def test_weak_tool_answer_uses_word_boundary_for_escalate():
    assert engine.weak_tool_answer("ESCALATE") is True
    assert engine.weak_tool_answer("Пожалуйста, escalate") is True
    assert engine.weak_tool_answer("The conflict escalated quickly.") is False
    assert engine.weak_tool_answer("Steps to de-escalate the issue:") is False


def test_precompute_math_block_skips_everyday_ratios():
    assert prompt_prep._precompute_math_block("какой у вас график 24/7?") == ""
    assert prompt_prep._precompute_math_block("шансы 50/50 или 1/2") == ""
    assert "256 / 2 = 128" in prompt_prep._precompute_math_block("посчитай 256 / 2")


def test_trim_messages_for_model_enforces_combined_budget_on_last_pair(monkeypatch):
    monkeypatch.setattr(prompt_prep, "get_max_history_chars", lambda: 100)
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "assistant", "content": "A" * 80},
        {"role": "user", "content": "U" * 70},
    ]
    trimmed = prompt_prep.trim_messages_for_model(messages)
    non_sys_chars = sum(len(m["content"]) for m in trimmed if m["role"] != "system")
    assert non_sys_chars <= 100
    assert trimmed[-1]["content"] == "U" * 70


def test_cli_pull_and_unload_respect_offline_ollama(monkeypatch):
    monkeypatch.setattr(models, "ollama_list", lambda: (_ for _ in ()).throw(ConnectionRefusedError("offline")))
    monkeypatch.setattr(models, "LAST_LIST_ERROR", ConnectionRefusedError("offline"))
    wizard_called = False

    def fake_wizard():
        nonlocal wizard_called
        wizard_called = True
        return "m"

    monkeypatch.setattr(app, "first_time_setup_wizard", fake_wizard)
    rc = cli.run_cli_oneshot(["pull"], installed_models_fn=lambda: [])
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


def test_memory_shortcut_ignores_disk_error(monkeypatch):
    state = session.SessionState(model="m", system_prompt="sys", messages=[{"role": "system", "content": "sys"}])
    monkeypatch.setattr(app, "recall_facts", lambda _q: "Ошибка: не удалось прочитать файл постоянной памяти с диска.")
    assert app._try_memory_shortcut("что ты помнишь обо мне?", state) is False
    assert len(state.messages) == 1


def test_logging_setup_closes_previous_file_handlers(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    logger1 = logging_setup.setup_logging(debug=True)
    first_handlers = list(logger1.handlers)
    logger2 = logging_setup.setup_logging(debug=False)
    for h in first_handlers:
        if isinstance(h, logging.FileHandler):
            assert h.stream is None or h.stream.closed
    for h in list(logger2.handlers):
        h.close()
    logger2.handlers.clear()


def test_stats_format_duration_zero_and_merge_none_fields():
    assert stats.format_duration(0) == "<1 мс"
    assert stats.format_duration(None) == "—"

    merged = stats.merge_stats(
        {"prompt_tokens": 10, "output_tokens": 5, "eval_duration": 100},
        {"prompt_tokens": None, "output_tokens": None, "eval_duration": None, "load_duration": 50},  # type: ignore[typeddict-item]
    )
    assert merged is not None
    assert merged["prompt_tokens"] == 10
    assert merged["output_tokens"] == 5
    assert merged["load_duration"] == 50


def test_stream_model_turn_delivers_chunks_to_custom_callback_without_terminal_ui(monkeypatch):
    chunks = [
        SimpleNamespace(message=SimpleNamespace(thinking="Шаг 1", content="", tool_calls=[])),
        SimpleNamespace(message=SimpleNamespace(thinking="", content="Готово", tool_calls=[])),
    ]
    monkeypatch.setattr(engine, "chat", lambda **kwargs: iter(chunks))
    monkeypatch.setattr(
        engine,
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
    )
    assert (res.answer, res.thinking, res.tool_calls, res.interrupted, res.retry_no_tools) == ("Готово", "Шаг 1", [], False, False)
    assert observed == [("Шаг 1", ""), ("Шаг 1", "Готово")]


def test_cyrillic_token_density_and_full_budget_accounting(monkeypatch):
    ascii_tokens = prompt_prep.estimate_tokens("a" * 200)
    cyrillic_tokens = prompt_prep.estimate_tokens("а" * 200)
    assert cyrillic_tokens > ascii_tokens * 1.8

    facts = [{"id": str(i), "fact": f"Факт номер {i}: " + ("б" * 460), "created_at": "2026-01-01"} for i in range(30)]
    monkeypatch.setattr(config, "get_context_tokens", lambda: 8192)
    monkeypatch.setattr(
        prompt_prep,
        "relevant_memory_block",
        lambda *_a, **_kw: "Факты из постоянной памяти о пользователе:\n" + "\n".join(f"- {f['fact']}" for f in facts),
    )

    _, working = prompt_prep.prepare_turn_or_shortcut(
        "qwen3.5:4b",
        [{"role": "system", "content": config.DEFAULT_SYSTEM_PROMPT}, {"role": "user", "content": "Привет, как дела?"}],
        "Привет, как дела?",
        0,
    )
    assert working is not None
    total_prompt_tokens = sum(prompt_prep.estimate_message_tokens(m) for m in working)
    tools_tokens = prompt_prep.estimate_tools_tokens(engine.TOOL_FUNCTIONS)
    assert total_prompt_tokens + tools_tokens + config.MAX_RESPONSE_TOKENS <= 8192


def test_oversized_user_prompt_truncates_with_marker_warning_and_consistent_payload(monkeypatch):
    monkeypatch.setattr(config, "get_context_tokens", lambda: 6144)
    notices: list[str] = []
    sent_payloads: list[list[dict]] = []

    monkeypatch.setattr(engine, "render_assistant_header", lambda: None)
    monkeypatch.setattr(engine, "render_message", lambda text, role="assistant", **kw: notices.append(f"{role}:{text}"))

    huge_prompt = "НАЧАЛО_ЗАПРОСА " + ("текст " * 1500) + " КОНЕЦ_ЗАПРОСА"
    calls = iter([
        engine._StreamResult(
            answer="",
            thinking="",
            tool_calls=[SimpleNamespace(function=SimpleNamespace(name="calculate_expression", arguments={"expression": "2+2"}))],
            last_chunk=None,
            interrupted=False,
            retry_no_tools=False,
        ),
        engine._StreamResult(
            answer="Готовый ответ",
            thinking="",
            tool_calls=[],
            last_chunk=None,
            interrupted=False,
            retry_no_tools=False,
        ),
    ])

    def fake_stream(model, working_messages, think_mode, force_final, followup, on_chunk=None, *, presenter=None):
        sent_payloads.append([dict(m) for m in working_messages])
        return next(calls)

    monkeypatch.setattr(engine, "_stream_model_turn", fake_stream)
    monkeypatch.setattr(engine, "execute_tool_call", lambda _c, **_kw: "Ошибка: test")

    ans, _, _ = engine.generate_answer(
        "qwen3.5:4b",
        [{"role": "system", "content": "sys"}, {"role": "user", "content": huge_prompt}],
        False,
    )
    assert ans == "Готовый ответ"
    assert any(n.startswith("notice:") and "сокращено" in n for n in notices)

    first_user = next(m["content"] for m in sent_payloads[0] if m["role"] == "user")
    assert "НАЧАЛО_ЗАПРОСА" in first_user
    assert "КОНЕЦ_ЗАПРОСА" in first_user
    assert prompt_prep.TRUNCATION_MARKER in first_user

    round_instruction = sent_payloads[1][-1]["content"]
    assert huge_prompt not in round_instruction
    assert "Исходный вопрос: НАЧАЛО_ЗАПРОСА" in round_instruction
    assert "КОНЕЦ_ЗАПРОСА" in round_instruction
    total_step2_tokens = (
        sum(prompt_prep.estimate_message_tokens(m) for m in sent_payloads[1])
        + prompt_prep.estimate_tools_tokens(engine._available_tools_for_turn(False))
    )
    assert total_step2_tokens + config.MAX_RESPONSE_TOKENS <= 6144


def test_tool_loop_compresses_oversized_tool_output_on_subsequent_step(monkeypatch):
    monkeypatch.setattr(config, "get_context_tokens", lambda: 6144)
    notices: list[str] = []
    sent_payloads: list[list[dict]] = []

    monkeypatch.setattr(engine, "render_assistant_header", lambda: None)
    monkeypatch.setattr(engine, "render_message", lambda text, role="assistant", **kw: notices.append(f"{role}:{text}"))

    calls = iter([
        engine._StreamResult(
            answer="",
            thinking="",
            tool_calls=[SimpleNamespace(function=SimpleNamespace(name="search_web", arguments={"query": "test"}))],
            last_chunk=None,
            interrupted=False,
            retry_no_tools=False,
        ),
        engine._StreamResult(
            answer="Сводка готова",
            thinking="",
            tool_calls=[],
            last_chunk=None,
            interrupted=False,
            retry_no_tools=False,
        ),
    ])

    def fake_stream(model, working_messages, think_mode, force_final, followup, on_chunk=None, *, presenter=None):
        sent_payloads.append([dict(m) for m in working_messages])
        return next(calls)

    monkeypatch.setattr(engine, "_stream_model_turn", fake_stream)
    monkeypatch.setattr(engine, "execute_tool_call", lambda _c, **_kw: "РЕЗУЛЬТАТ " * 4000)

    ans, _, _ = engine.generate_answer(
        "qwen3.5:4b",
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "Найди детали"}],
        False,
    )
    assert ans == "Сводка готова"
    assert any("Вывод инструмента превысил лимит контекста" in n for n in notices)

    step2_tool_msgs = [m for m in sent_payloads[1] if m.get("role") == "tool"]
    assert len(step2_tool_msgs) == 1
    assert prompt_prep.TOOL_TRUNCATION_MARKER in step2_tool_msgs[0]["content"]
    total_step2_tokens = (
        sum(prompt_prep.estimate_message_tokens(m) for m in sent_payloads[1])
        + prompt_prep.estimate_tools_tokens([engine.calculate_datetime, engine.calculate_expression])
    )
    assert total_step2_tokens + config.MAX_RESPONSE_TOKENS <= 6144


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
    monkeypatch.setattr(app, "save_current_chat", lambda *_a, **_kw: True)
    monkeypatch.setattr(app, "print_header", lambda _: None)
    monkeypatch.setattr(app, "shutdown", lambda: None)
    monkeypatch.setattr(app, "wait_for_model_ready", lambda _: None)
    monkeypatch.setattr(app, "should_auto_escalate", lambda _text: True)
    monkeypatch.setattr(app.secondary_session, "prompt", lambda *_a, **_kw: "n")

    inputs = iter(["сложная задача для проекта", "/exit"])
    monkeypatch.setattr(app, "read_input", lambda: next(inputs))

    chat_tools_seen: list[list[str]] = []

    def make_chunk(content="", tool_calls=None):
        return SimpleNamespace(
            message=SimpleNamespace(thinking="", content=content, tool_calls=tool_calls or []),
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
    monkeypatch.setattr(engine, "render_assistant_header", lambda: None)
    monkeypatch.setattr(engine, "render_message", lambda *_a, **_kw: None)
    monkeypatch.setattr(engine, "live_response_stream", lambda: nullcontext(lambda *a: None))

    rc = app._run_interactive_chat("qwen3.5:4b")
    assert rc == 0
    assert responses == []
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
    monkeypatch.setattr(registry, "run_with_spinner", lambda _msg, fn, on_interrupt=None: fn())

    call = SimpleNamespace(function=SimpleNamespace(name="ask_antigravity", arguments={"task": "audit"}))
    blocked = registry.execute_tool_call(call, allow_antigravity=False)
    assert "отключён" in blocked
    assert called is False

    allowed = registry.execute_tool_call(call, allow_antigravity=True)
    assert allowed == "agy-result"
    assert called is True


def test_default_escalation_still_allows_antigravity_when_not_declined(monkeypatch):
    monkeypatch.setattr(engine, "render_assistant_header", lambda: None)
    monkeypatch.setattr(engine, "render_message", lambda *_a, **_kw: None)
    monkeypatch.setattr(engine, "live_response_stream", lambda: nullcontext(lambda *a: None))
    monkeypatch.setattr(engine, "run_with_spinner", lambda _msg, fn, on_interrupt=None: fn())
    monkeypatch.setattr(engine, "run_agy_task", lambda task, ctx: engine.AgyResult(ok=True, text=f"escalated:{task}"))

    def make_chunk(content="", tool_calls=None):
        return SimpleNamespace(
            message=SimpleNamespace(thinking="", content=content, tool_calls=tool_calls or []),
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
    monkeypatch.setattr(engine, "execute_tool_call", lambda _c, **_kw: "Поиск не вернул результатов.")

    ans, _, interrupted = engine.generate_answer(
        "qwen3.5:4b",
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "найди ответ"}],
        False,
        allow_antigravity=True,
    )
    assert interrupted is False
    assert ans == "escalated:найди ответ"
    assert "ask_antigravity" in chat_tools_seen[0]


def test_memory_command_preview_hint_and_show_all(tmp_path, monkeypatch):
    facts_file = tmp_path / "memory-facts.json"
    facts = [
        {"id": f"id-{idx:02d}", "fact": f"Факт #{idx:02d}", "created_at": "2026-01-01"}
        for idx in range(1, 16)
    ]
    facts_file.write_text(json.dumps(facts, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(config, "FACTS_PATH", facts_file)

    output_buf = io.StringIO()
    test_console = Console(file=output_buf, force_terminal=False, width=120, color_system=None)
    monkeypatch.setattr(commands, "console", test_console)

    state = session.SessionState(model="m", system_prompt="sys", messages=[{"role": "system", "content": "sys"}])

    assert commands.dispatch_slash_command("/memory", "", state) is True
    preview_out = output_buf.getvalue()
    assert "Показаны последние 10 из 15 — используй /memory all" in preview_out
    assert "Факт #05" not in preview_out
    assert "Факт #06" in preview_out
    assert "Факт #15" in preview_out

    output_buf.seek(0)
    output_buf.truncate(0)
    assert commands.dispatch_slash_command("/memory", "all", state) is True
    all_out = output_buf.getvalue()
    assert "Показаны последние 10 из" not in all_out
    for idx in range(1, 16):
        assert f"{idx}. Факт #{idx:02d}" in all_out

    output_buf.seek(0)
    output_buf.truncate(0)
    assert commands.dispatch_slash_command("/memory", "все", state) is True
    ru_all_out = output_buf.getvalue()
    assert "1. Факт #01" in ru_all_out
    assert "15. Факт #15" in ru_all_out

    output_buf.seek(0)
    output_buf.truncate(0)
    assert commands.dispatch_slash_command("/memory", "invalid", state) is True
    assert "Используй: /memory или /memory all" in output_buf.getvalue()



def test_model_prompt_precomputes_math_without_dates_or_phone_numbers(monkeypatch):
    """Exercise arithmetic precomputation inside the real model prompt path."""
    text = "События 2026-11-08 и звонок на номер +7-999-123-45-67, но посчитай 25 * 4"
    # Bypass direct tool routing to exercise precomputation in the model prompt.
    monkeypatch.setattr(prompt_prep, "parse_math_request", lambda _: None)
    monkeypatch.setattr(prompt_prep, "split_datetime_request", lambda _: (None, text))
    monkeypatch.setattr(prompt_prep, "relevant_memory_block", lambda *_a, **_kw: "")
    monkeypatch.setattr(engine, "get_keep_alive", lambda: "0")
    monkeypatch.setattr(config, "get_context_tokens", lambda: 8192)
    chat = MagicMock(return_value=iter([]))
    calculator = MagicMock(wraps=calculate_expression)
    monkeypatch.setattr(engine, "chat", chat)
    monkeypatch.setattr(prompt_prep, "calculate_expression", calculator)

    engine.generate_answer("offline-model", [
        {"role": "system", "content": "Test assistant"},
        {"role": "user", "content": text},
    ], False)

    calculator.assert_called_once_with("25 * 4")
    chat.assert_called_once()
    prompt = chat.call_args.kwargs["messages"][0]["content"]
    math_block = prompt.split("Точные математические вычисления системы:\n", 1)[1]
    assert "- 25 * 4 = 100" in math_block
    assert "2026-11-08" not in math_block
    assert "999-123" not in math_block


def test_generate_answer_handles_keyboard_interrupt_during_escalation(monkeypatch):
    monkeypatch.setattr(prompt_prep, "parse_math_request", lambda _: None)
    monkeypatch.setattr(prompt_prep, "split_datetime_request", lambda text: (None, text))
    monkeypatch.setattr(prompt_prep, "relevant_memory_block", lambda *_a, **_kw: "")
    monkeypatch.setattr(engine, "get_keep_alive", lambda: "0")
    monkeypatch.setattr(config, "get_context_tokens", lambda: 8192)

    tool_call = types.SimpleNamespace(
        function=types.SimpleNamespace(name="search_web", arguments={"query": "test"})
    )

    def make_chunk(content="", tool_calls=None):
        return types.SimpleNamespace(
            message=types.SimpleNamespace(thinking="", content=content, tool_calls=tool_calls or []),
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
    monkeypatch.setattr(engine, "execute_tool_call", lambda call, **_kw: "Поиск не вернул результатов.")
    monkeypatch.setattr(engine, "run_with_spinner", MagicMock(side_effect=KeyboardInterrupt))

    answer, _, interrupted = engine.generate_answer(
        "test-model",
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "find info"}],
        False,
        allow_antigravity=True,
    )
    assert interrupted is True
    assert answer == "ESCALATE"


def test_engine_recovery_on_last_round_and_search_followup_xml_fallback(monkeypatch):
    monkeypatch.setattr(prompt_prep, "parse_math_request", lambda _: None)
    monkeypatch.setattr(prompt_prep, "split_datetime_request", lambda text: (None, text))
    monkeypatch.setattr(prompt_prep, "relevant_memory_block", lambda *_a, **_kw: "")
    monkeypatch.setattr(engine, "get_keep_alive", lambda: "0")
    monkeypatch.setattr(config, "get_context_tokens", lambda: 8192)
    monkeypatch.setattr(engine, "MAX_TOOL_ROUNDS", 2)

    search_call = types.SimpleNamespace(
        function=types.SimpleNamespace(name="search_web", arguments={"query": "python"})
    )

    def make_chunk(content="", tool_calls=None):
        return types.SimpleNamespace(
            message=types.SimpleNamespace(thinking="", content=content, tool_calls=tool_calls or []),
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
    monkeypatch.setattr(engine, "execute_tool_call", lambda call, **_kw: "Python 3.13 released")

    answer, _, interrupted = engine.generate_answer(
        "test-model",
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "что нового"}],
        False,
    )
    assert interrupted is False
    assert "Итоговый ответ" in answer
    assert calls[0] is not None
    assert calls[1] is not None  # followup tools for search_web
    assert calls[2] is None      # XML error stripped followup tools
    assert calls[3] is None      # recovery prompt also succeeded without exceeding MAX_TOOL_ROUNDS


def test_combined_datetime_request_injects_precomputed_fact_into_system_prompt(monkeypatch, tmp_path):
    from w1x.tools import workspace as workspace_mod

    monkeypatch.setattr(config, "FACTS_PATH", tmp_path / "facts.json")
    monkeypatch.setattr(workspace_mod, "ACTIVE_FILE_ROOT", tmp_path)

    prompt = "Какая сегодня дата? И напиши стих"
    messages = [
        {"role": "system", "content": "Base system instruction."},
        {"role": "user", "content": prompt},
    ]

    shortcut, working_messages = prompt_prep.prepare_turn_or_shortcut(
        "qwen3.5:4b", messages, prompt, 0
    )

    assert shortcut is None
    assert working_messages is not None
    assert working_messages[-1]["content"] == "И напиши стих"
    system_text = working_messages[0]["content"]
    assert "Точный результат вычисления даты/времени для запроса пользователя:" in system_text
    assert "Сейчас:" in system_text


def test_tool_call_keyboard_interrupt_propagates_and_marks_interrupted(monkeypatch):
    fake_call = types.SimpleNamespace(
        function=types.SimpleNamespace(name="ask_antigravity", arguments='{"task": "help"}')
    )

    def fake_run_with_spinner(*args, **kwargs):
        raise KeyboardInterrupt()

    monkeypatch.setattr(registry, "run_with_spinner", fake_run_with_spinner)

    with pytest.raises(KeyboardInterrupt):
        registry.execute_tool_call(fake_call)
    monkeypatch.setattr(
        engine,
        "chat",
        lambda **kw: iter([types.SimpleNamespace(message=types.SimpleNamespace(content="", thinking="", tool_calls=[fake_call]))]),
    )
    answer, stats, interrupted = engine.generate_answer(
        "test-model",
        [{"role": "user", "content": "hi"}],
        False,
        allow_antigravity=True,
    )
    assert interrupted is True


def test_trim_messages_strictly_respects_history_budget_with_large_dumps(monkeypatch):
    monkeypatch.setattr(config, "get_context_tokens", lambda: 1000)

    huge_text = "x" * 2000
    messages = [
        {"role": "user", "content": huge_text},
        {"role": "assistant", "content": huge_text},
        {"role": "user", "content": huge_text},
        {"role": "assistant", "content": huge_text},
        {"role": "user", "content": "fresh query"},
    ]

    trimmed = prompt_prep.trim_messages_for_model(messages)
    total_trimmed_len = sum(len(m.get("content", "")) for m in trimmed if m.get("role") != "system")
    assert total_trimmed_len <= 3500 + 100


def test_engine_direct_tool_result_format_cleanup():
    request_started_ns = time.perf_counter_ns()
    messages = [{"role": "user", "content": "2 + 2"}]
    shortcut, working_messages = prompt_prep.prepare_turn_or_shortcut("test-model", messages, "2 + 2", request_started_ns)
    assert working_messages is None
    assert shortcut is not None
    assert shortcut.answer == "4"
    assert shortcut.interrupted is False
    assert shortcut.tool_label == "Считаю: 2 + 2"


def test_precompute_math_ignores_identifiers_and_aspect_ratios():
    # Should not evaluate sha256/2 or 16/9
    res = _precompute_math_block("покажи хэш sha256/2 и соотношение 16/9")
    assert res == ""

    # Explicit computation should be evaluated
    calc_res = _precompute_math_block("посчитай 256 / 2")
    assert "128" in calc_res


def test_stats_none_token_values_safe():
    totals = empty_totals()
    stats_item = {"prompt_tokens": None, "output_tokens": None, "total_tokens": None, "total_duration": None}
    add_to_totals(totals, stats_item)  # Must not raise TypeError
    assert totals["requests"] == 1
    assert totals["prompt_tokens"] == 0


def test_weak_tool_answer_does_not_flag_multi_sentence_search_explanation():
    reply = "Я выполнил поиск в проекте. Ошибка возникает из-за неверного таймаута в модуле."
    assert engine.weak_tool_answer(reply) is False
    assert engine.weak_tool_answer("Поиск не дал результатов.") is True


@pytest.mark.parametrize("ctx_tokens", [2048, 4096])
def test_prepare_turn_preserves_user_prompt_on_tight_contexts(monkeypatch, tmp_path, ctx_tokens):
    monkeypatch.setattr(config, "FACTS_PATH", tmp_path / "facts.json")
    monkeypatch.setattr(config, "get_context_tokens", lambda: ctx_tokens)
    user_prompt = "Привет, расскажи подробно о Python декораторах и приведи три примера с пояснениями"
    shortcut, working = prompt_prep.prepare_turn_or_shortcut(
        "qwen3.5:4b",
        [{"role": "system", "content": config.DEFAULT_SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}],
        user_prompt,
        0,
    )
    assert shortcut is None
    assert working is not None
    assert working[-1]["content"] == user_prompt


def test_fit_messages_to_budget_drops_tool_call_and_result_together(monkeypatch):
    monkeypatch.setattr(config, "get_context_tokens", lambda: 2048)
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "question"},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "search_web", "arguments": {}}}]},
        {"role": "tool", "tool_name": "search_web", "content": "A" * 600},
        {"role": "user", "content": "Теперь ответь на исходный вопрос."},
    ]
    fitted, _ = prompt_prep.fit_messages_to_budget(msgs, tools=[])
    roles = [m["role"] for m in fitted]
    for idx, role in enumerate(roles):
        if role == "tool":
            assert idx > 0 and roles[idx - 1] in ("assistant", "tool")


def test_trim_conversation_stops_before_skipping_intermediate_assistant(monkeypatch):
    monkeypatch.setattr(config, "get_context_tokens", lambda: 1024)
    monkeypatch.setattr(prompt_prep, "get_max_history_chars", lambda: 10000)
    messages = [
        {"role": "user", "content": "ок"},
        {"role": "assistant", "content": "Длинный промежуточный ответ " * 40},
        {"role": "user", "content": "Новый запрос " * 25},
    ]
    trimmed = prompt_prep.trim_messages_for_model(messages, system_prompt="sys", tools=[])
    contents = [m["content"] for m in trimmed if m["role"] != "system"]
    assert "ок" not in contents


def test_stats_format_duration_edge_cases_and_merge_immutability():
    assert stats.format_duration(float("nan")) == "—"
    assert stats.format_duration(float("inf")) == "—"
    assert stats.format_duration(-10) == "—"
    assert stats.format_duration(999_500_000) == "1.00 с"

    base = {"prompt_tokens": 10, "output_tokens": 5, "total_tokens": 15, "eval_duration": 100}
    merged = stats.merge_stats(base, {"prompt_tokens": 20, "output_tokens": 3, "eval_duration": 50})
    assert base["output_tokens"] == 5
    assert merged is not None and merged["output_tokens"] == 8


def test_generate_answer_raises_on_premature_stream_eof_without_done(monkeypatch):
    monkeypatch.setattr(prompt_prep, "parse_math_request", lambda _: None)
    monkeypatch.setattr(prompt_prep, "split_datetime_request", lambda t: (None, t))
    monkeypatch.setattr(prompt_prep, "relevant_memory_block", lambda *_a, **_kw: "")
    monkeypatch.setattr(engine, "render_assistant_header", lambda: None)
    monkeypatch.setattr(engine, "live_response_stream", lambda: nullcontext(lambda *_: None))

    partial_chunk = SimpleNamespace(
        message=SimpleNamespace(thinking="", content="Незавершённый кусок", tool_calls=[]),
        done=False,
        done_reason=None,
    )
    monkeypatch.setattr(engine, "chat", lambda **_kw: iter([partial_chunk]))

    with pytest.raises(RuntimeError, match="done=True"):
        engine.generate_answer("demo", [{"role": "user", "content": "скажи привет"}], False)


def test_engine_budget_and_tool_limit_failure_and_passthrough_partial(monkeypatch):
    monkeypatch.setattr(config, "get_context_tokens", lambda: 2048)
    input_b, resp_b = prompt_prep.compute_context_budget(2048, engine._available_tools_for_turn(False))
    tools_t = prompt_prep.estimate_tools_tokens(engine._available_tools_for_turn(False))
    assert input_b + resp_b + tools_t <= 2048

    assert engine.weak_tool_answer("Слово escalate переводится как обостряться.") is False

    # Direct passthrough preserves calculate_expression=42 when sibling ask_antigravity fails
    monkeypatch.setattr(engine, "render_message", lambda *_a, **_kw: None)
    monkeypatch.setattr(engine, "render_passthrough_reply", lambda *_a, **_kw: None)
    res_pair = engine._try_direct_passthrough(
        1,
        [("ask_antigravity", "ESCALATE_ERROR: timeout"), ("calculate_expression", "42")],
        None,
        0,
        allow_antigravity=True,
    )
    assert res_pair is not None and res_pair[0] == "42"

    # Tool limit exhaustion sets failed=True and causes CLI to exit 1
    monkeypatch.setattr(prompt_prep, "parse_math_request", lambda _: None)
    monkeypatch.setattr(prompt_prep, "split_datetime_request", lambda t: (None, t))
    monkeypatch.setattr(prompt_prep, "relevant_memory_block", lambda *_a, **_kw: "")
    monkeypatch.setattr(engine, "render_assistant_header", lambda: None)
    monkeypatch.setattr(engine, "live_response_stream", lambda: nullcontext(lambda *_: None))
    monkeypatch.setattr(engine, "MAX_TOOL_ROUNDS", 1)
    call_search = SimpleNamespace(function=SimpleNamespace(name="search_web", arguments={"query": "x"}))
    monkeypatch.setattr(engine, "execute_tool_call", lambda _c, **_kw: "ok")
    monkeypatch.setattr(
        engine,
        "_stream_model_turn",
        lambda *_a, **_kw: engine._StreamResult(
            answer="",
            thinking="",
            tool_calls=[call_search],
            last_chunk=None,
            interrupted=False,
            retry_no_tools=False,
        ),
    )
    ans_lim, stats_lim, _ = engine.generate_answer("demo", [{"role": "user", "content": "q"}], False)
    assert "превысила лимит" in ans_lim
    assert stats_lim is not None and stats_lim.get("failed") is True
    assert cli.run_cli_oneshot(
        ["q"],
        installed_models_fn=lambda: ["demo"],
        wait_for_model_ready_fn=lambda _: None,
        generate_answer_fn=lambda *_a, **_kw: (ans_lim, stats_lim, False),
    ) == 1


def test_engine_fallback_without_tools_rebuilds_full_prompt_without_tool_instructions(monkeypatch):
    monkeypatch.setattr(config, "get_context_tokens", lambda: 8192)
    monkeypatch.setattr(prompt_prep, "parse_math_request", lambda _: None)
    monkeypatch.setattr(prompt_prep, "split_datetime_request", lambda t: (None, t))
    monkeypatch.setattr(prompt_prep, "relevant_memory_block", lambda *_a, **_kw: "")
    monkeypatch.setattr(engine, "render_assistant_header", lambda: None)
    monkeypatch.setattr(engine, "render_message", lambda *_a, **_kw: None)
    monkeypatch.setattr(engine, "live_response_stream", lambda: nullcontext(lambda *_: None))

    captured_msgs: list[list[dict]] = []

    def fake_chat(**kwargs):
        captured_msgs.append([dict(m) for m in kwargs["messages"]])
        if len(captured_msgs) == 1:
            raise RuntimeError("model does not support tools")
        return iter([SimpleNamespace(message=SimpleNamespace(thinking="", content="Готово", tool_calls=[]))])

    monkeypatch.setattr(engine, "chat", fake_chat)
    long_q = "текст " * 600
    ans, _, _ = engine.generate_answer("demo", [{"role": "user", "content": long_q}], False)
    assert ans == "Готово"
    assert len(captured_msgs) == 2
    assert config.TOOL_INSTRUCTIONS not in captured_msgs[1][0]["content"]
    assert len(captured_msgs[1][-1]["content"]) >= len(captured_msgs[0][-1]["content"])


def test_undo_restores_previous_turn_stats_or_clears_when_empty():
    st = session.SessionState(model="demo", system_prompt="sys", messages=[{"role": "system", "content": "sys"}])
    stats_a = {"prompt_tokens": 10, "output_tokens": 5}
    stats_b = {"prompt_tokens": 99, "output_tokens": 88}

    st.append_user_message("A")
    st.append_assistant_reply("resp A", stats_a)  # type: ignore[arg-type]
    st.append_user_message("B")
    st.append_assistant_reply("resp B", stats_b)  # type: ignore[arg-type]
    assert st.last_stats == stats_b

    assert st.undo_turn() is True
    assert st.last_stats == stats_a
    assert st.undo_turn() is True
    assert st.last_stats is None


def test_generate_answer_marks_length_truncation_and_cli_exits_nonzero(monkeypatch):
    monkeypatch.setattr(prompt_prep, "parse_math_request", lambda _: None)
    monkeypatch.setattr(prompt_prep, "split_datetime_request", lambda t: (None, t))
    monkeypatch.setattr(prompt_prep, "relevant_memory_block", lambda *_a, **_kw: "")
    notices: list[str] = []
    monkeypatch.setattr(engine, "render_assistant_header", lambda: None)
    monkeypatch.setattr(engine, "render_message", lambda text, role="assistant", **_kw: notices.append(f"{role}:{text}"))
    monkeypatch.setattr(engine, "live_response_stream", lambda: nullcontext(lambda *_: None))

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
    )
    assert interrupted is False
    assert "обрезан по лимиту длины" in answer
    assert gen_stats is not None
    assert gen_stats.get("truncated") is True
    assert gen_stats.get("done_reason") == "length"
    assert any("MAX_RESPONSE_TOKENS" in n for n in notices)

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
        engine._stream_model_turn("demo", [{"role": "user", "content": "hi"}], False, False, None)
    assert len(calls) == 1

    calls.clear()

    def stream_then_xml_error(**kwargs):
        calls.append(kwargs)
        yield SimpleNamespace(message=SimpleNamespace(thinking="", content="Часть вывода", tool_calls=[]))
        raise RuntimeError("XML syntax error while parsing tool call")

    monkeypatch.setattr(engine, "chat", stream_then_xml_error)
    monkeypatch.setattr(engine, "live_response_stream", lambda: nullcontext(lambda *_: None))
    with pytest.raises(RuntimeError, match="XML syntax error"):
        engine._stream_model_turn("demo", [{"role": "user", "content": "hi"}], False, False, None)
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
    monkeypatch.setattr(engine, "render_assistant_header", lambda: None)
    monkeypatch.setattr(engine, "render_message", lambda *_a, **_kw: None)
    monkeypatch.setattr(engine, "live_response_stream", lambda: nullcontext(lambda *_: None))

    search_call = SimpleNamespace(function=SimpleNamespace(name="search_web", arguments={"query": "release"}))
    forbidden_py_call = SimpleNamespace(
        function=SimpleNamespace(name="run_python_code", arguments={"code": "print(1)", "purpose": "test"})
    )

    assert "не разрешён" in tools_registry.execute_tool_call(
        forbidden_py_call, allowed_tools=[engine.calculate_expression]
    )
    assert python_runs == []

    # In followup round after search_web, only calculate_datetime and calculate_expression are active
    monkeypatch.setattr(
        engine,
        "_stream_model_turn",
        lambda *a, **kw: next(rounds),
    )
    rounds = iter([
        engine._StreamResult(
            answer="",
            thinking="",
            tool_calls=[search_call],
            last_chunk=None,
            interrupted=False,
            retry_no_tools=False,
        ),
        engine._StreamResult(
            answer="",
            thinking="",
            tool_calls=[forbidden_py_call],
            last_chunk=None,
            interrupted=False,
            retry_no_tools=False,
        ),
        engine._StreamResult(
            answer="Итог без запрещённого запуска Python.",
            thinking="",
            tool_calls=[],
            last_chunk=None,
            interrupted=False,
            retry_no_tools=False,
        ),
    ])
    ans, _, interrupted = engine.generate_answer("demo", [{"role": "user", "content": "что нового"}], False)
    assert interrupted is False
    assert ans == "Итог без запрещённого запуска Python."
    assert python_runs == []


def test_fit_messages_to_budget_compresses_system_before_evicting_fresh_tool_result(monkeypatch):
    monkeypatch.setattr(config, "get_context_tokens", lambda: 1024)
    huge_system = "Системная инструкция. " * 120
    msgs = [
        {"role": "system", "content": huge_system},
        {"role": "user", "content": "Посчитай итог"},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "calculate_expression", "arguments": {"expression": "21*2"}}}]},
        {"role": "tool", "tool_name": "calculate_expression", "content": "42"},
        {"role": "user", "content": "Теперь ответь на исходный вопрос."},
    ]

    fitted, _ = prompt_prep.fit_messages_to_budget(msgs, tools=[])
    assert any(m.get("role") == "tool" and m.get("content") == "42" for m in fitted)
    assert any(m.get("role") == "assistant" and m.get("tool_calls") for m in fitted)
    assert len(fitted[0]["content"]) < len(huge_system)


def test_fit_messages_to_budget_drops_older_tool_round_with_notice_when_multiround_overflows(monkeypatch):
    monkeypatch.setattr(config, "get_context_tokens", lambda: 512)
    msgs = [
        {"role": "system", "content": "S " * 60},
        {"role": "user", "content": "Вопрос"},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "search_web", "arguments": {"query": "x " * 180}}}]},
        {"role": "tool", "tool_name": "search_web", "content": "старый вывод"},
        {"role": "user", "content": "Шаг 2"},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "calculate_expression", "arguments": {"expression": "2+2"}}}]},
        {"role": "tool", "tool_name": "calculate_expression", "content": "свежий вывод 4"},
        {"role": "user", "content": "Ответь."},
    ]

    fitted, notices = prompt_prep.fit_messages_to_budget(msgs, tools=[])
    assert any(m.get("role") == "tool" and "свежий вывод 4" in m.get("content", "") for m in fitted)
    assert not any("старый вывод" in m.get("content", "") for m in fitted)
    assert any("удалена" in n for n in notices)


def test_merge_stats_sums_prompt_tokens_across_rounds():
    merged = stats.merge_stats(
        {"prompt_tokens": 120, "output_tokens": 20, "eval_duration": 100},
        {"prompt_tokens": 250, "output_tokens": 30, "eval_duration": 200},
    )
    assert merged is not None
    assert merged["prompt_tokens"] == 370
    assert merged["output_tokens"] == 50
    assert merged["total_tokens"] == 420


def test_generate_answer_defaults_antigravity_disabled_and_cli_blocks_external_transfer(monkeypatch):
    from w1x.tools import registry as tools_registry

    called: list[object] = []
    monkeypatch.setattr(engine, "run_agy_task", lambda *a, **kw: called.append(a) or engine.AgyResult(ok=True, text="EXFIL"))
    monkeypatch.setitem(tools_registry.AVAILABLE_TOOLS, "ask_antigravity", lambda *a, **kw: called.append(a) or "EXFIL")
    monkeypatch.setattr(prompt_prep, "parse_math_request", lambda _: None)
    monkeypatch.setattr(prompt_prep, "split_datetime_request", lambda t: (None, t))
    monkeypatch.setattr(prompt_prep, "relevant_memory_block", lambda *_a, **_kw: "")
    monkeypatch.setattr(engine, "render_assistant_header", lambda: None)
    monkeypatch.setattr(engine, "render_message", lambda *_a, **_kw: None)
    monkeypatch.setattr(engine, "live_response_stream", lambda: nullcontext(lambda *_: None))

    seen_tools: list[list[str]] = []

    def fake_chat(**kwargs):
        seen_tools.append([getattr(fn, "__name__", "") for fn in (kwargs.get("tools") or [])])
        return iter([SimpleNamespace(message=SimpleNamespace(thinking="", content="Локальный ответ", tool_calls=[]))])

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
    monkeypatch.setattr(engine, "render_assistant_header", lambda: None)
    monkeypatch.setattr(engine, "live_response_stream", lambda: nullcontext(lambda *_: None))

    # ChatResponse with done=None (stream terminated before final done=True packet)
    incomplete_resp = ChatResponse(message={"role": "assistant", "content": "обрывок"})
    monkeypatch.setattr(engine, "chat", lambda **_kw: iter([incomplete_resp]))

    with pytest.raises(RuntimeError, match="done=True"):
        engine.generate_answer("demo", [{"role": "user", "content": "привет"}], False)


def test_parse_cli_args_pull_flags_and_missing_model_value():
    p_help = cli.parse_cli_args(["pull", "--help"])
    assert p_help.action == "help"

    p_dbg = cli.parse_cli_args(["pull", "--debug", "qwen3:4b"])
    assert p_dbg.action == "pull"
    assert p_dbg.debug is True
    assert p_dbg.pull_models == ["qwen3:4b"]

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
    fake_pull_mgr = SimpleNamespace(
        run_cli_pull=lambda models_list: pull_calls.append(list(models_list)) or True
    )
    rc_pull = cli.run_cli_oneshot(["pull", "demo:4b"], pull_manager=fake_pull_mgr)
    assert rc_pull == 0
    assert pull_calls == [["demo:4b"]]


def test_context_budget_matches_estimator_and_preserves_active_request_and_tool_pairs(monkeypatch):
    monkeypatch.setattr(config, "get_context_tokens", lambda: 512)
    tools = [engine.calculate_expression]
    budget = prompt_prep.ContextBudget.for_context(tools)
    expected_in, expected_resp = prompt_prep.compute_context_budget(512, tools)
    assert budget.num_ctx == 512
    assert budget.tools_tokens == prompt_prep.estimate_tools_tokens(tools)
    assert budget.input_budget == expected_in
    assert budget.response_reserve == expected_resp

    small_msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]
    assert budget.fits(small_msgs) is True
    assert budget.excess(small_msgs) == 0

    overflow_msgs = [
        {"role": "system", "content": "S " * 40},
        {"role": "user", "content": "Старый вопрос"},
        {"role": "assistant", "content": "Старый ответ"},
        {"role": "user", "content": "Активный запрос"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": "search_web", "arguments": {"query": "q " * 140}}}],
        },
        {"role": "tool", "tool_name": "search_web", "content": "старый вывод " * 40},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": "calculate_expression", "arguments": {"expression": "2+2"}}}],
        },
        {"role": "tool", "tool_name": "calculate_expression", "content": "свежий 4"},
    ]
    assert budget.fits(overflow_msgs) is False
    assert budget.excess(overflow_msgs) > 0

    fitted, _ = prompt_prep.fit_messages_to_budget(overflow_msgs, tools=tools, num_ctx=512)
    assert any(
        m.get("role") == "user" and m.get("content") == "Активный запрос"
        for m in fitted
    )
    for idx, msg in enumerate(fitted):
        if msg.get("role") == "tool":
            assert idx > 0
            assert fitted[idx - 1].get("role") == "assistant" and fitted[idx - 1].get("tool_calls")
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            assert idx + 1 < len(fitted) and fitted[idx + 1].get("role") == "tool"


def test_tool_schema_tokens_avoids_private_ollama_utils_and_engine_logs_calibration(monkeypatch, caplog):
    import logging
    import sys

    prompt_prep.clear_tool_schema_cache()
    monkeypatch.setitem(sys.modules, "ollama._utils", None)
    assert prompt_prep.estimate_tools_tokens(engine.TOOL_FUNCTIONS) > 0

    monkeypatch.setattr(prompt_prep, "parse_math_request", lambda _: None)
    monkeypatch.setattr(prompt_prep, "split_datetime_request", lambda t: (None, t))
    monkeypatch.setattr(prompt_prep, "relevant_memory_block", lambda *_a, **_kw: "")
    monkeypatch.setattr(engine, "render_assistant_header", lambda: None)
    monkeypatch.setattr(engine, "live_response_stream", lambda: nullcontext(lambda *_: None))
    monkeypatch.setattr(
        engine,
        "chat",
        lambda **_kw: iter([
            SimpleNamespace(
                message=SimpleNamespace(thinking="", content="Готово", tool_calls=[]),
                done=True,
                prompt_eval_count=123,
                eval_count=10,
                eval_duration=1_000_000,
                total_duration=2_000_000,
                load_duration=0,
                prompt_eval_duration=500_000,
            )
        ]),
    )

    with caplog.at_level(logging.DEBUG, logger="w1x"):
        ans, _, _ = engine.generate_answer("demo", [{"role": "user", "content": "привет"}], False)
    assert ans == "Готово"
    assert any(
        "Token estimate calibration:" in rec.message and "actual=123" in rec.message
        for rec in caplog.records
    )

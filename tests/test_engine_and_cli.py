"""Регрессионные тесты движка генерации, CLI-флагов, команд, логирования и статистики."""
import io
import json
import logging
from contextlib import nullcontext
from types import SimpleNamespace

from rich.console import Console

from w1x import app, cli, commands, config, engine, logging_setup, models, prompt_prep, session, stats


def test_engine_does_not_passthrough_escalate_error_or_calc_error(monkeypatch):
    notices: list[str] = []
    monkeypatch.setattr(engine, "render_message", lambda text, role="assistant", **kw: notices.append(f"{role}:{text}"))
    monkeypatch.setattr(engine, "run_with_spinner", lambda _msg, fn, on_interrupt=None: fn())

    # 1. _escalate_weak_answer with ESCALATE_ERROR
    monkeypatch.setattr(engine, "ask_antigravity", lambda *a, **kw: "ESCALATE_ERROR: agy not found")
    ans, _, interrupted = engine._escalate_weak_answer("вопрос", "слабый ответ", [], None, 0)
    assert ans == ""
    assert interrupted is False
    assert any("notice:ESCALATE_ERROR: agy not found" in n for n in notices)

    # 2. DIRECT_PASSTHROUGH_TOOLS skips passthrough on calculate_expression error
    notices.clear()
    calls = iter([
        (
            "",
            "",
            [SimpleNamespace(function=SimpleNamespace(name="calculate_expression", arguments={"expression": "2^3"}))],
            None,
            False,
            False,
        ),
        ("Правильный результат 2**3 = 8", "", [], None, False, False),
    ])
    monkeypatch.setattr(engine, "_stream_model_turn", lambda *a, **kw: next(calls))
    monkeypatch.setattr(engine, "prepare_turn_or_shortcut", lambda *a, **kw: (None, [{"role": "system", "content": "sys"}, {"role": "user", "content": "2^3"}]))
    monkeypatch.setattr(engine, "execute_tool_call", lambda _c: "Ошибка вычисления: invalid syntax")
    ans2, _, _ = engine.generate_answer("demo", [{"role": "user", "content": "2^3"}], False)
    assert ans2 == "Правильный результат 2**3 = 8"

    # 3. DIRECT_PASSTHROUGH_TOOLS rejects ask_antigravity ESCALATE_ERROR
    calls2 = iter([
        (
            "",
            "",
            [SimpleNamespace(function=SimpleNamespace(name="ask_antigravity", arguments={"task": "help"}))],
            None,
            False,
            False,
        )
    ])
    monkeypatch.setattr(engine, "_stream_model_turn", lambda *a, **kw: next(calls2))
    monkeypatch.setattr(engine, "execute_tool_call", lambda _c: "ESCALATE_ERROR: timeout")
    ans3, _, _ = engine.generate_answer("demo", [{"role": "user", "content": "help"}], False)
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
    monkeypatch.setattr(app, "interactive_config_menu", lambda: False)
    monkeypatch.setattr(app, "load_user_config", lambda: {"default_model": "qwen3.5:4b", "stats_enabled": True})
    reset_calls = []
    monkeypatch.setattr(app, "reset_all_models", lambda: reset_calls.append(True))

    assert commands.dispatch_slash_command("/config", "", state) is True
    assert state.model == "custom:7b"
    assert state.stats_enabled is True
    assert reset_calls == []


def test_memory_shortcut_ignores_disk_error_and_logging_closes_handlers(tmp_path, monkeypatch):
    state = session.SessionState(model="m", system_prompt="sys", messages=[{"role": "system", "content": "sys"}])
    monkeypatch.setattr(app, "recall_facts", lambda _q: "Ошибка: не удалось прочитать файл постоянной памяти с диска.")
    assert app._try_memory_shortcut("что ты помнишь обо мне?", state) is False
    assert len(state.messages) == 1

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
    answer, thinking, tool_calls, _, interrupted, retry = engine._stream_model_turn(
        "demo",
        [{"role": "user", "content": "hi"}],
        True,
        False,
        None,
        on_chunk=lambda t, a: observed.append((t, a)),
    )
    assert (answer, thinking, tool_calls, interrupted, retry) == ("Готово", "Шаг 1", [], False, False)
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
        lambda _q: "Факты из постоянной памяти о пользователе:\n" + "\n".join(f"- {f['fact']}" for f in facts),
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
        (
            "",
            "",
            [SimpleNamespace(function=SimpleNamespace(name="calculate_expression", arguments={"expression": "2+2"}))],
            None,
            False,
            False,
        ),
        ("Готовый ответ", "", [], None, False, False),
    ])

    def fake_stream(model, working_messages, think_mode, force_final, followup, on_chunk=None):
        sent_payloads.append([dict(m) for m in working_messages])
        return next(calls)

    monkeypatch.setattr(engine, "_stream_model_turn", fake_stream)
    monkeypatch.setattr(engine, "execute_tool_call", lambda _c: "Ошибка: test")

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
        + prompt_prep.estimate_tools_tokens(engine.TOOL_FUNCTIONS)
    )
    assert total_step2_tokens + config.MAX_RESPONSE_TOKENS <= 6144


def test_tool_loop_compresses_oversized_tool_output_on_subsequent_step(monkeypatch):
    monkeypatch.setattr(config, "get_context_tokens", lambda: 6144)
    notices: list[str] = []
    sent_payloads: list[list[dict]] = []

    monkeypatch.setattr(engine, "render_assistant_header", lambda: None)
    monkeypatch.setattr(engine, "render_message", lambda text, role="assistant", **kw: notices.append(f"{role}:{text}"))

    calls = iter([
        (
            "",
            "",
            [SimpleNamespace(function=SimpleNamespace(name="search_web", arguments={"query": "test"}))],
            None,
            False,
            False,
        ),
        ("Сводка готова", "", [], None, False, False),
    ])

    def fake_stream(model, working_messages, think_mode, force_final, followup, on_chunk=None):
        sent_payloads.append([dict(m) for m in working_messages])
        return next(calls)

    monkeypatch.setattr(engine, "_stream_model_turn", fake_stream)
    monkeypatch.setattr(engine, "execute_tool_call", lambda _c: "РЕЗУЛЬТАТ " * 4000)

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
    monkeypatch.setattr(app, "is_explicit_agy_request", lambda _text: False)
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
    monkeypatch.setattr(engine, "ask_antigravity", lambda task, ctx: f"escalated:{task}")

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
    monkeypatch.setattr(engine, "execute_tool_call", lambda _c: "Поиск не вернул результатов.")

    ans, _, interrupted = engine.generate_answer(
        "qwen3.5:4b",
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "найди ответ"}],
        False,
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

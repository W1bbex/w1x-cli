"""Регрессионные тесты движка генерации, CLI-флагов, команд, логирования и статистики."""

import io
import json
import logging
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from rich.console import Console

from w1x import config, logging_setup
from w1x.core import engine, engine_rounds, prompt_prep, session, shortcuts, stats, turn_stream
from w1x.core.stats import add_to_totals, empty_totals
from w1x.tools.datetime_tool import calculate_datetime
from w1x.tools.math_tool import calculate_expression
from w1x.ui import app, cli, commands, presenter


def test_precompute_math_block_skips_everyday_ratios():
    assert shortcuts.precompute_math_block("какой у вас график 24/7?", calculate_fn=calculate_expression) == ""
    assert shortcuts.precompute_math_block("шансы 50/50 или 1/2", calculate_fn=calculate_expression) == ""
    assert "256 / 2 = 128" in shortcuts.precompute_math_block("посчитай 256 / 2", calculate_fn=calculate_expression)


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


def test_memory_shortcut_ignores_disk_error(monkeypatch):
    state = session.SessionState(model="m", system_prompt="sys", messages=[{"role": "system", "content": "sys"}])
    monkeypatch.setattr(app, "recall_facts", lambda _q: "Ошибка: не удалось прочитать файл постоянной памяти с диска.")
    assert app._try_memory_shortcut("что ты помнишь обо мне?", state) is False
    assert len(state.messages) == 1


def test_logging_setup_closes_previous_file_handlers(tmp_path, monkeypatch):
    import logging as _logging

    base_logger = _logging.getLogger("w1x")
    orig_handlers = list(base_logger.handlers)
    orig_level = base_logger.level
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    try:
        logger1 = logging_setup.setup_logging(debug=True)
        first_handlers = list(logger1.handlers)
        logger2 = logging_setup.setup_logging(debug=False)
        for h in first_handlers:
            if isinstance(h, logging.FileHandler):
                assert h.stream is None or h.stream.closed
        for h in list(logger2.handlers):
            h.close()
    finally:
        base_logger.handlers[:] = orig_handlers
        base_logger.setLevel(orig_level)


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

    monkeypatch.setattr(presenter, "render_assistant_header", lambda: None)
    monkeypatch.setattr(presenter, "render_message", lambda text, role="assistant", **kw: notices.append(f"{role}:{text}"))

    huge_prompt = "НАЧАЛО_ЗАПРОСА " + ("текст " * 1500) + " КОНЕЦ_ЗАПРОСА"
    calls = iter([
        turn_stream.StreamResult(
            answer="",
            thinking="",
            tool_calls=[SimpleNamespace(function=SimpleNamespace(name="calculate_expression", arguments={"expression": "2+2"}))],
            last_chunk=SimpleNamespace(done=True, done_reason="stop"),
            interrupted=False,
            retry_no_tools=False,
        ),
        turn_stream.StreamResult(
            answer="Готовый ответ",
            thinking="",
            tool_calls=[],
            last_chunk=SimpleNamespace(done=True, done_reason="stop"),
            interrupted=False,
            retry_no_tools=False,
        ),
    ])

    def fake_stream(model, working_messages, think_mode, force_final, followup, on_chunk=None, *, presenter=None, **_kw):
        sent_payloads.append([dict(m) for m in working_messages])
        return next(calls)

    monkeypatch.setattr(engine, "_stream_model_turn", fake_stream)
    monkeypatch.setattr(engine_rounds, "execute_tool_call", lambda _c, **_kw: "Ошибка: test")

    ans, _, _ = engine.generate_answer(
        "qwen3.5:4b",
        [{"role": "system", "content": "sys"}, {"role": "user", "content": huge_prompt}],
        False,
    presenter=presenter.TerminalEnginePresenter(),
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

    monkeypatch.setattr(presenter, "render_assistant_header", lambda: None)
    monkeypatch.setattr(presenter, "render_message", lambda text, role="assistant", **kw: notices.append(f"{role}:{text}"))

    calls = iter([
        turn_stream.StreamResult(
            answer="",
            thinking="",
            tool_calls=[SimpleNamespace(function=SimpleNamespace(name="search_web", arguments={"query": "test"}))],
            last_chunk=SimpleNamespace(done=True, done_reason="stop"),
            interrupted=False,
            retry_no_tools=False,
        ),
        turn_stream.StreamResult(
            answer="Сводка готова",
            thinking="",
            tool_calls=[],
            last_chunk=SimpleNamespace(done=True, done_reason="stop"),
            interrupted=False,
            retry_no_tools=False,
        ),
    ])

    def fake_stream(model, working_messages, think_mode, force_final, followup, on_chunk=None, *, presenter=None, **_kw):
        sent_payloads.append([dict(m) for m in working_messages])
        return next(calls)

    monkeypatch.setattr(engine, "_stream_model_turn", fake_stream)
    monkeypatch.setattr(engine_rounds, "execute_tool_call", lambda _c, **_kw: "РЕЗУЛЬТАТ " * 4000)

    ans, _, _ = engine.generate_answer(
        "qwen3.5:4b",
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "Найди детали"}],
        False,
    presenter=presenter.TerminalEnginePresenter(),
    )
    assert ans == "Сводка готова"
    assert any("Вывод инструмента превысил лимит контекста" in n for n in notices)

    step2_tool_msgs = [m for m in sent_payloads[1] if m.get("role") == "tool"]
    assert len(step2_tool_msgs) == 1
    assert prompt_prep.TOOL_TRUNCATION_MARKER in step2_tool_msgs[0]["content"]
    total_step2_tokens = (
        sum(prompt_prep.estimate_message_tokens(m) for m in sent_payloads[1])
        + prompt_prep.estimate_tools_tokens([calculate_datetime, calculate_expression])
    )
    assert total_step2_tokens + config.MAX_RESPONSE_TOKENS <= 6144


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
    monkeypatch.setattr(config, "get_keep_alive", lambda: "0")
    monkeypatch.setattr(config, "get_context_tokens", lambda: 8192)
    chat = MagicMock(
        return_value=iter(
            [SimpleNamespace(message=SimpleNamespace(thinking="", content="100", tool_calls=[]), done=True, done_reason="stop")]
        )
    )
    calculator = MagicMock(wraps=calculate_expression)
    monkeypatch.setattr(engine, "chat", chat)
    monkeypatch.setattr(prompt_prep, "calculate_expression", calculator)

    engine.generate_answer("offline-model", [
        {"role": "system", "content": "Test assistant"},
        {"role": "user", "content": text},
    ], False, presenter=presenter.TerminalEnginePresenter())

    calculator.assert_called_once_with("25 * 4")
    chat.assert_called_once()
    prompt = chat.call_args.kwargs["messages"][0]["content"]
    math_block = prompt.split("Точные математические вычисления системы:\n", 1)[1]
    assert "- 25 * 4 = 100" in math_block
    assert "2026-11-08" not in math_block
    assert "999-123" not in math_block


def test_combined_datetime_request_injects_precomputed_fact_into_system_prompt(monkeypatch, tmp_path):
    from w1x.tools import workspace as workspace_mod

    monkeypatch.setattr(config, "FACTS_PATH", tmp_path / "facts.json")
    workspace_mod.set_file_workspace(str(tmp_path))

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


def test_precompute_math_ignores_identifiers_and_aspect_ratios():
    # Should not evaluate sha256/2 or 16/9
    res = shortcuts.precompute_math_block("покажи хэш sha256/2 и соотношение 16/9", calculate_fn=calculate_expression)
    assert res == ""

    # Explicit computation should be evaluated
    calc_res = shortcuts.precompute_math_block("посчитай 256 / 2", calculate_fn=calculate_expression)
    assert "128" in calc_res


def test_stats_none_token_values_safe():
    totals = empty_totals()
    stats_item = {"prompt_tokens": None, "output_tokens": None, "total_tokens": None, "total_duration": None}
    add_to_totals(totals, stats_item)  # Must not raise TypeError
    assert totals["requests"] == 1
    assert totals["prompt_tokens"] == 0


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


def test_engine_budget_and_tool_limit_failure_and_passthrough_partial(monkeypatch):
    monkeypatch.setattr(config, "get_context_tokens", lambda: 2048)
    input_b, resp_b = prompt_prep.compute_context_budget(2048, engine._available_tools_for_turn(False))
    tools_t = prompt_prep.estimate_tools_tokens(engine._available_tools_for_turn(False))
    assert input_b + resp_b + tools_t <= 2048

    assert engine.weak_tool_answer("Слово escalate переводится как обостряться.") is False

    # Direct passthrough preserves calculate_expression=42 when sibling ask_antigravity fails
    monkeypatch.setattr(presenter, "render_message", lambda *_a, **_kw: None)
    monkeypatch.setattr(presenter, "render_passthrough_reply", lambda *_a, **_kw: None)
    res_pair = engine_rounds.try_direct_passthrough(
        1,
        [("ask_antigravity", "ESCALATE_ERROR: timeout"), ("calculate_expression", "42")],
        None,
        0,
        allow_antigravity=True,
        presenter=presenter.TerminalEnginePresenter(),
    )
    assert res_pair is not None and res_pair[0] == "42"

    # Tool limit exhaustion sets failed=True and causes CLI to exit 1
    monkeypatch.setattr(prompt_prep, "parse_math_request", lambda _: None)
    monkeypatch.setattr(prompt_prep, "split_datetime_request", lambda t: (None, t))
    monkeypatch.setattr(prompt_prep, "relevant_memory_block", lambda *_a, **_kw: "")
    monkeypatch.setattr(presenter, "render_assistant_header", lambda: None)
    monkeypatch.setattr(presenter, "live_response_stream", lambda: nullcontext(lambda *_: None))
    monkeypatch.setattr(engine, "MAX_TOOL_ROUNDS", 1)
    call_search = SimpleNamespace(function=SimpleNamespace(name="search_web", arguments={"query": "x"}))
    monkeypatch.setattr(engine_rounds, "execute_tool_call", lambda _c, **_kw: "ok")
    monkeypatch.setattr(
        engine,
        "_stream_model_turn",
        lambda *_a, **_kw: turn_stream.StreamResult(
            answer="",
            thinking="",
            tool_calls=[call_search],
            last_chunk=SimpleNamespace(done=True, done_reason="stop"),
            interrupted=False,
            retry_no_tools=False,
        ),
    )
    ans_lim, stats_lim, _ = engine.generate_answer("demo", [{"role": "user", "content": "q"}], False, presenter=presenter.TerminalEnginePresenter())
    assert "превысила лимит" in ans_lim
    assert stats_lim is not None and stats_lim.get("failed") is True
    assert cli.run_cli_oneshot(
        ["q"],
        installed_models_fn=lambda: ["demo"],
        wait_for_model_ready_fn=lambda _: None,
        generate_answer_fn=lambda *_a, **_kw: (ans_lim, stats_lim, False),
    ) == 1


def test_phase4_core_stats_token_estimator_shortcuts_and_turn_planner():
    from w1x.core import hardware, session, shortcuts, stats, token_estimator, turn_planner

    # stats: bool duration and negative eval_duration
    assert stats.format_duration(False) == "—"
    assert stats.collect_stats(SimpleNamespace(prompt_eval_count="bad", eval_count=10, eval_duration=-5))["speed"] == 0.0  # type: ignore[index]

    # hardware: explicit None and non-ASCII digits
    assert hardware.classify_model_fit(2.0, 2.0, {"gpu_name": None, "vram_gb": None, "ram_gb": None}) in {"green", "orange", "red"}  # type: ignore[typeddict-item]

    # shortcuts: English thousands comma not rewritten to decimal point
    assert "1.000" not in shortcuts.precompute_math_block("1,000 + 2")

    # token_estimator: string annotations under from __future__ import annotations
    def sample_tool(flag: bool, count: int, ratio: float, label: str = "") -> str:
        return label

    schema = token_estimator.build_tool_schema_for_estimate(sample_tool)
    props = schema["function"]["parameters"]["properties"]
    assert props["flag"]["type"] == "boolean"
    assert props["count"]["type"] == "integer"
    assert props["ratio"]["type"] == "number"

    # turn_planner: plain notices (no BBCode injection) and persist=False on failure
    st = session.SessionState("demo", "sys", [{"role": "system", "content": "sys"}])
    plan = turn_planner.plan_chat_turn("hi", retrying=False, state=st)
    assert plan is not None
    eff = turn_planner.apply_turn_failure(plan, st, reason="error", error_text="[red]inject[/red]")
    assert eff.persist is False
    assert all("[bold red]" not in n and "[yellow]" not in n for n in eff.notices)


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


def test_context_budget_matches_estimator_and_preserves_active_request_and_tool_pairs(monkeypatch):
    monkeypatch.setattr(config, "get_context_tokens", lambda: 512)
    tools = [calculate_expression]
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
    monkeypatch.setattr(presenter, "render_assistant_header", lambda: None)
    monkeypatch.setattr(presenter, "live_response_stream", lambda: nullcontext(lambda *_: None))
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
        ans, _, _ = engine.generate_answer("demo", [{"role": "user", "content": "привет"}], False, presenter=presenter.TerminalEnginePresenter())
    assert ans == "Готово"
    assert any(
        "Token estimate calibration:" in rec.message and "actual=123" in rec.message
        for rec in caplog.records
    )


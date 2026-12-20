"""Изолированные тесты shortcut-стратегий и укладки контекста под бюджет."""
from w1x.core import context_budget, shortcuts


def test_resolve_turn_shortcut_covers_clarification_math_and_datetime():
    clarify = shortcuts.resolve_turn_shortcut(
        [{"role": "user", "content": "повтори это"}],
        "повтори это",
        request_started_ns=1,
    )
    assert clarify.reply is not None
    assert "Уточни" in clarify.reply.answer

    math_out = shortcuts.resolve_turn_shortcut(
        [{"role": "user", "content": "2 + 3 * 4"}],
        "2 + 3 * 4",
        request_started_ns=1,
    )
    assert math_out.reply is not None
    assert math_out.reply.answer == "14"
    assert math_out.reply.tool_label == "Считаю: 2 + 3 * 4"

    recheck = shortcuts.resolve_turn_shortcut(
        [
            {"role": "user", "content": "посчитай 7 * 8"},
            {"role": "assistant", "content": "55"},
            {"role": "user", "content": "проверь калькулятором"},
        ],
        "проверь калькулятором",
        request_started_ns=1,
    )
    assert recheck.reply is not None
    assert recheck.reply.answer == "56"

    dt_pure = shortcuts.resolve_turn_shortcut(
        [{"role": "user", "content": "через 2 часа"}],
        "через 2 часа",
        request_started_ns=1,
        datetime_answer_fn=lambda args: f"OFFSET={args['hours']}",
    )
    assert dt_pure.reply is not None
    assert dt_pure.reply.answer == "OFFSET=2"

    dt_combined = shortcuts.resolve_turn_shortcut(
        [{"role": "user", "content": "Сколько сейчас времени? И объясни GIL"}],
        "Сколько сейчас времени? И объясни GIL",
        request_started_ns=1,
        datetime_answer_fn=lambda _args: "NOW_STR",
    )
    assert dt_combined.reply is None
    assert dt_combined.precomputed_datetime == "NOW_STR"
    assert dt_combined.remaining_request == "И объясни GIL"

    plain = shortcuts.resolve_turn_shortcut(
        [{"role": "user", "content": "Объясни разницу между процессом и потоком"}],
        "Объясни разницу между процессом и потоком",
        request_started_ns=1,
    )
    assert plain == shortcuts.ShortcutOutcome()


def test_fit_messages_to_budget_compresses_tool_output_and_keeps_latest_round():
    long_tool_output = "X" * 3000
    messages = [
        {"role": "system", "content": "Краткая системная инструкция"},
        {"role": "user", "content": "Первый старый вопрос"},
        {"role": "assistant", "content": "Первый старый ответ"},
        {"role": "user", "content": "Активный запрос"},
        {
            "role": "assistant",
            "content": "",
            "thinking": "Длинные размышления " * 40,
            "tool_calls": [{"function": {"name": "search_web", "arguments": {"q": "old"}}}],
        },
        {"role": "tool", "tool_name": "search_web", "content": "старый вывод"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": "search_web", "arguments": {"q": "new"}}}],
        },
        {"role": "tool", "tool_name": "search_web", "content": long_tool_output},
    ]

    fitted, notices = context_budget.fit_messages_to_budget(messages, tools=[], num_ctx=512)
    budget = context_budget.ContextBudget.for_context([], num_ctx=512)
    assert budget.fits(fitted)
    assert any(m.get("content") == "Активный запрос" for m in fitted)
    assert any(m.get("role") == "tool" for m in fitted)
    assert notices

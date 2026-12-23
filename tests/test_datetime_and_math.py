import json
from datetime import datetime

import pytest

from w1x.core.prompt_prep import prepare_turn_or_shortcut
from w1x.tools import datetime_parser as w1x_datetime_parser
from w1x.tools import datetime_tool as w1x_datetime
from w1x.tools import math_tool as w1x_math
from w1x.tools.datetime_tool import (
    calculate_datetime,
    parse_datetime_request,
)
from w1x.tools.math_tool import calculate_expression


def test_calculate_datetime_mixed_offsets():
    # days=1, hours=-2 -> net offset should be +22 hours forward, NOT "1 день 2 часа вперёд"
    res_raw = calculate_datetime(days=1, hours=-2, base_datetime="2026-01-01T12:00:00")
    data = json.loads(res_raw)
    answer = data["answer"]
    assert "22 часа вперёд" in answer
    assert "2026-01-02T10:00:00" in data["result"]


def test_calculate_datetime_negative_offset():
    # days=-1, hours=-2 -> net offset should be 1 day 2 hours backward
    res_raw = calculate_datetime(days=-1, hours=-2, base_datetime="2026-01-05T12:00:00")
    data = json.loads(res_raw)
    answer = data["answer"]
    assert "1 день 2 часа назад" in answer
    assert "2026-01-04T10:00:00" in data["result"]


def test_calculate_expression_exact_float_precision():
    # 0.1 + 0.2 must be strictly "0.3" without IEEE 754 float drift
    res = calculate_expression("0.1 + 0.2")
    assert res == "0.3"

    res = calculate_expression("100 - 0.01")
    assert res == "99.99"

    res = calculate_expression("0.1 * 3")
    assert res == "0.3"


def test_calculate_expression_integer_and_power():
    assert calculate_expression("10 / 2") == "5"
    assert calculate_expression("2 ** 10") == "1024"
    assert calculate_expression("10 // 3") == "3"
    assert calculate_expression("10 % 3") == "1"



def test_datetime_normalizes_string_and_none_offsets():
    """Fractional strings follow the integer offset contract; None becomes zero."""
    res_str = calculate_datetime(
        days="1.5", hours=None, minutes="0", seconds=10,
        base_datetime="2026-01-01T12:00:00+03:00",
    )
    data = json.loads(res_str)
    assert "error" not in data
    assert data["current"] == "2026-01-01T12:00:00+03:00"
    assert data["result"] == "2026-01-02T12:00:10+03:00"
    assert data["offset"] == {"days": 1, "hours": 0, "minutes": 0, "seconds": 10}
    assert data["answer"]


def test_datetime_rejects_invalid_offset():
    res_err = calculate_datetime(days="invalid_days")
    data_err = json.loads(res_err)
    assert "error" in data_err


def test_calculate_datetime_overflow_safety():
    res = json.loads(calculate_datetime(days="999999999999"))
    assert "error" in res


def test_floor_division_and_modulo_preserve_python_operator_semantics():
    observed = (calculate_expression("-5 // 2"), calculate_expression("-5 % 2"))
    assert observed == ("-3", "1")


def test_decimal_literal_is_not_rounded_through_binary_float():
    assert calculate_expression("9007199254740993.0 - 9007199254740992.0") == "1"


def test_numeric_base_date_is_used_instead_of_today():
    arguments = parse_datetime_request("если сейчас 01.01.2025 10:00, через 2 часа")
    assert arguments is not None
    result = datetime.fromisoformat(json.loads(calculate_datetime(**arguments))["result"])
    assert result.replace(tzinfo=None) == datetime(2025, 1, 1, 12)


def test_time_components_keep_their_individual_directions():
    arguments = parse_datetime_request(
        "если сейчас 1 января 2025 12:00 прибавь 1 час и вычти 30 минут"
    )
    assert arguments is not None
    result = datetime.fromisoformat(json.loads(calculate_datetime(**arguments))["result"])
    assert result.replace(tzinfo=None) == datetime(2025, 1, 1, 12, 30)


def test_math_precision_filters_and_datetime_guards():
    assert calculate_expression("2 ** 100") == str(2 ** 100)
    assert calculate_expression("-0") == "0"
    assert w1x_math.parse_math_request("посчитай 2026-11-08") is None
    assert w1x_math.parse_math_request("1,000 + 2,000") is None
    assert w1x_datetime.parse_datetime_request("12:30 ч", require_pure=False) is None
    invalid = w1x_datetime.parse_datetime_request("31.02.2025 через 1 день", require_pure=False)
    assert isinstance(invalid, dict) and "error" in invalid
    assert w1x_datetime.split_datetime_request("сколько сейчас времени в Токио?") == (None, "сколько сейчас времени в Токио?")


def test_parse_math_request_syntax_validation():
    assert w1x_math.parse_math_request("посчитай 100 - 20%") is None
    assert w1x_math.parse_math_request("посчитай 1 000 + 2 000") is None
    assert w1x_math.parse_math_request("посчитай 100 - 20") == "100 - 20"
    assert w1x_math.parse_math_request("сколько будет 25 * 4") == "25 * 4"


def test_datetime_tool_utc_z_suffix_python310():
    res = json.loads(calculate_datetime(base_datetime="2026-11-15T12:00:00Z", hours=1))
    assert "error" not in res
    assert "2026-11-15" in res["result"]


def test_datetime_mixed_direction_postfix_phrasing():
    req = parse_datetime_request("1 час назад и 30 минут вперед")
    assert req is not None
    assert req["hours"] == -1
    assert req["minutes"] == 30

    req_rev = parse_datetime_request("через 1 час и 30 минут назад")
    assert req_rev is not None
    assert req_rev["hours"] == 1
    assert req_rev["minutes"] == -30


def test_math_tool_hex_and_octal_literals():
    assert calculate_expression("0x10 + 0b101") == "21"
    assert calculate_expression("0o77") == "63"


def test_datetime_historical_year_and_explicit_time():
    iso_1995 = w1x_datetime_parser.extract_base_datetime("15 мая 1995 года", w1x_datetime._get_configured_zone)
    assert "1995-05-15" in iso_1995

    iso_time = w1x_datetime_parser.extract_base_datetime("через 2 часа от 14:00", w1x_datetime._get_configured_zone)
    assert "14:00:00" in iso_time


def test_split_datetime_request_handles_kakoe_seychas_vremya():
    args, remaining = w1x_datetime.split_datetime_request("Какое сейчас время? И напиши стих")
    assert args == {"days": 0, "hours": 0, "minutes": 0, "seconds": 0}
    assert remaining == "И напиши стих"


def test_math_tool_leading_dot_fraction_precision_and_partial_rejection():
    assert w1x_math.parse_math_request(".5+1") == ".5+1"
    assert calculate_expression(".5 + .5") == "1"
    assert calculate_expression("(10**100 + 1) - 10**100") == "1"
    assert calculate_expression("(1/3 * 3) // 1") == "1"
    assert w1x_math.parse_math_request("√(4)+2") is None
    assert w1x_math.parse_math_request("2^3+1") is None
    assert w1x_math.parse_math_request("2+2; 3+3") is None


def test_datetime_fractional_hours_mixed_sign_weeks_and_dst(monkeypatch):
    req_frac = parse_datetime_request("через 1,5 часа")
    assert req_frac == {"days": 0, "hours": 1, "minutes": 30, "seconds": 0}

    req_sign = parse_datetime_request("Добавь 1 час 30 минут и вычти 15 минут")
    assert req_sign is not None
    assert req_sign["hours"] == 1
    assert req_sign["minutes"] == 15

    req_weeks = parse_datetime_request("через 2 недели 1 день")
    assert req_weeks is not None and req_weeks["days"] == 15
    assert parse_datetime_request("через 1 месяц и 2 дня") is None
    assert parse_datetime_request("через 1 день? а через 2 дня?") is None

    invalid_time = parse_datetime_request("1 января 2025 25:00 +1ч", require_pure=False)
    assert isinstance(invalid_time, dict) and "error" in invalid_time

    monkeypatch.setenv("TZ", "Europe/Helsinki")
    summer_res = json.loads(calculate_datetime(base_datetime="2026-07-01T12:00:00", hours=1))
    assert "+03:00" in summer_res["result"]
    dst_res = json.loads(calculate_datetime(base_datetime="2026-03-29T02:30:00", hours=1))
    assert dst_res["result"].startswith("2026-03-29T04:30:00+03:00")


def test_natural_language_datetime_uses_iana_dst_rules(monkeypatch):
    monkeypatch.setenv("TZ", "America/New_York")
    req = parse_datetime_request("8 марта 2026 01:30 плюс 2 часа")
    assert req is not None
    result = json.loads(calculate_datetime(**req))
    assert result["current"] == "2026-03-08T01:30:00-05:00"
    assert result["result"] == "2026-03-08T04:30:00-04:00"


def test_explicit_offset_is_not_reinterpreted_as_local_iana_timezone(monkeypatch):
    monkeypatch.setenv("TZ", "America/New_York")
    result = json.loads(calculate_datetime(base_datetime="2026-03-08T01:30:00-05:00", hours=2))
    assert result["result"] == "2026-03-08T03:30:00-05:00"


def test_math_tool_marks_approximations_and_preserves_exact_rationals():
    assert calculate_expression("1/2**400").startswith("≈ ")
    assert calculate_expression("(2**0.5)**2 - 2").startswith("≈ ")
    assert calculate_expression("2**0.5").startswith("≈ 1.41421356")
    assert calculate_expression("1/3").startswith("1/3 (≈ 0.333333")
    assert calculate_expression("1/2**10") == "0.0009765625"
    assert calculate_expression("4**0.5") == "2"


@pytest.mark.parametrize(
    "text",
    [
        "через 2 часа? через 3 часа?",
        "через 2 часа; через 3 часа",
        "через 2 часа. через 3 часа.",
        "Сколько сейчас времени? А через 2 часа?",
        "через 2 часа? через 3 часа? И напиши стих",
    ],
)
def test_multiple_time_questions_are_not_merged(text):
    assert parse_datetime_request(text) is None
    assert w1x_datetime.split_datetime_request(text) == (None, text)


def test_multiple_time_questions_bypass_shortcut_reply():
    shortcut, _working = prepare_turn_or_shortcut(
        "qwen3",
        [{"role": "user", "content": "через 2 часа? через 3 часа?"}],
        "через 2 часа? через 3 часа?",
        request_started_ns=1,
    )
    assert shortcut is None


@pytest.mark.parametrize(
    ("text", "expected_hours", "expected_remaining"),
    [
        ("через 2 часа?", 2, ""),
        ("Через 2 часа сколько будет? И объясни ООП", 2, "И объясни ООП"),
        ("Какая сегодня дата, расскажи про Python", 0, "расскажи про Python"),
    ],
)
def test_single_and_combined_time_requests_still_split_cleanly(
    text, expected_hours, expected_remaining,
):
    args, remaining = w1x_datetime.split_datetime_request(text)
    assert args is not None
    assert args["hours"] == expected_hours
    assert remaining == expected_remaining


@pytest.mark.parametrize(
    "text",
    [
        "через 1 час от 31.02.2026",
        "через 1 час от 45.12.2026",
        "через 1 час от 17.22.2026",
        "через 1 час от 2026-22-17",
        "через 1 час от 45 января 2026",
        "через 1 час от 00.01.2026",
    ],
)
def test_invalid_calendar_dates_return_error_instead_of_fallback(text):
    assert w1x_datetime_parser.extract_base_datetime(text, w1x_datetime._get_configured_zone) == w1x_datetime_parser._INVALID_BASE_DATETIME
    parsed = parse_datetime_request(text)
    assert isinstance(parsed, dict) and "error" in parsed


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("через 1 неделю", {"days": 7, "hours": 0, "minutes": 0, "seconds": 0}),
        ("через 2 недели", {"days": 14, "hours": 0, "minutes": 0, "seconds": 0}),
        ("через 5 недель", {"days": 35, "hours": 0, "minutes": 0, "seconds": 0}),
        ("через 1 нед", {"days": 7, "hours": 0, "minutes": 0, "seconds": 0}),
        ("через 1 день", {"days": 1, "hours": 0, "minutes": 0, "seconds": 0}),
        ("через 2 дня", {"days": 2, "hours": 0, "minutes": 0, "seconds": 0}),
        ("через 5 дней", {"days": 5, "hours": 0, "minutes": 0, "seconds": 0}),
        ("через 3 дн", {"days": 3, "hours": 0, "minutes": 0, "seconds": 0}),
        ("через 1 час", {"days": 0, "hours": 1, "minutes": 0, "seconds": 0}),
        ("через 2 часа", {"days": 0, "hours": 2, "minutes": 0, "seconds": 0}),
        ("через 5 часов", {"days": 0, "hours": 5, "minutes": 0, "seconds": 0}),
        ("через 2 ч", {"days": 0, "hours": 2, "minutes": 0, "seconds": 0}),
        ("через 1 минуту", {"days": 0, "hours": 0, "minutes": 1, "seconds": 0}),
        ("через 2 минуты", {"days": 0, "hours": 0, "minutes": 2, "seconds": 0}),
        ("через 5 минут", {"days": 0, "hours": 0, "minutes": 5, "seconds": 0}),
        ("через 10 мин", {"days": 0, "hours": 0, "minutes": 10, "seconds": 0}),
        ("через 10 м", {"days": 0, "hours": 0, "minutes": 10, "seconds": 0}),
        ("через 1 секунду", {"days": 0, "hours": 0, "minutes": 0, "seconds": 1}),
        ("через 2 секунды", {"days": 0, "hours": 0, "minutes": 0, "seconds": 2}),
        ("через 5 секунд", {"days": 0, "hours": 0, "minutes": 0, "seconds": 5}),
        ("через 10 сек", {"days": 0, "hours": 0, "minutes": 0, "seconds": 10}),
    ],
)
def test_datetime_unit_declensions_and_abbreviations(text, expected):
    assert parse_datetime_request(text) == expected


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        ("(-8)**(1/3)", "-2"),
        ("(-8)**(2/3)", "4"),
        ("(-32)**0.2", "-2"),
        ("(-32)**0.4", "4"),
        ("(-1/8)**(1/3)", "-0.5"),
        ("0**(1/3)", "0"),
    ],
)
def test_exact_rational_powers_with_negative_and_zero_base(expr, expected):
    assert calculate_expression(expr) == expected


@pytest.mark.parametrize(
    ("expr", "prefix"),
    [
        ("(-2)**(1/3)", "≈ -1.25992104"),
        ("(-2)**(2/3)", "≈ 1.58740105"),
        ("(-2)**(-1/3)", "≈ -0.79370052"),
        ("(-2)**(-2/3)", "≈ 0.62996052"),
        ("2**(1/3)", "≈ 1.25992104"),
    ],
)
def test_irrational_odd_roots_with_negative_and_positive_base(expr, prefix):
    assert calculate_expression(expr).startswith(prefix)


@pytest.mark.parametrize(
    ("expr", "err_prefix"),
    [
        ("(-2)**(1/2)", "Ошибка вычисления: ValueError:"),
        ("(-4)**0.5", "Ошибка вычисления: ValueError:"),
        ("(-2)**(3/4)", "Ошибка вычисления: ValueError:"),
        ("(-2)**(2**0.5)", "Ошибка вычисления: ValueError:"),
        ("0**(-1/3)", "Ошибка вычисления: ZeroDivisionError:"),
    ],
)
def test_invalid_rational_or_real_power_domains(expr, err_prefix):
    assert calculate_expression(expr).startswith(err_prefix)


def test_parse_math_request_accepts_negative_odd_root():
    assert w1x_math.parse_math_request("(-2)**(1/3)") == "(-2)**(1/3)"


def test_math_validation_and_magnitude_limits():
    assert calculate_expression("").startswith("Ошибка: выражение пустое")
    assert calculate_expression("1" * 301).startswith("Ошибка: выражение пустое")
    assert calculate_expression("2**1001").startswith("Ошибка вычисления: ValueError:")
    assert calculate_expression("1000**900").startswith("Ошибка вычисления: ValueError:")
    assert calculate_expression("2**(2001/2)").startswith("Ошибка вычисления: ValueError:")
    assert calculate_expression("8**(2000/3)").startswith("Ошибка вычисления: ValueError:")
    assert calculate_expression("2**(1/101)").startswith("≈ 1.006886")
    assert calculate_expression("0**2") == "0"
    assert calculate_expression("0.0") == "0"
    assert calculate_expression("10**(1/3)").startswith("≈ 2.154434")
    assert calculate_expression("27**(1/3)") == "3"
    assert calculate_expression("a + 1").startswith("Ошибка вычисления: ValueError:")


def test_math_decimal_arithmetic_and_formatting_edges():
    import ast
    from decimal import Decimal

    assert calculate_expression("+(2**0.5)").startswith("≈ 1.414213")
    assert calculate_expression("-(2**0.5)").startswith("≈ -1.414213")
    assert calculate_expression("(2**0.5) + 1").startswith("≈ 2.414213")
    assert calculate_expression("(2**0.5) * 3").startswith("≈ 4.242640")
    assert calculate_expression("(2**0.5) / 2").startswith("≈ 0.707106")
    assert calculate_expression("(-(2**0.5)) // 1") == "≈ -2"
    assert calculate_expression("(-(2**0.5)) % 1").startswith("≈ 0.585786")
    assert calculate_expression("(2**0.5) ** 1.5").startswith("≈ 1.681792")
    assert calculate_expression("(2**0.5) ** 1001.5").startswith("Ошибка вычисления: ValueError:")

    with pytest.raises(ValueError, match="Неподдерживаемая операция"):
        w1x_math._eval_decimal_binop(ast.BitXor(), Decimal("1"), True, Decimal("2"), True)
    with pytest.raises(ValueError, match="Слишком большой порядок"):
        w1x_math._check_decimal_magnitude(Decimal("1e1001"))

    assert w1x_math._exact_decimal_places(0) is None
    assert w1x_math._exact_int_root(-1, 2) is None
    assert w1x_math._format_decimal_value(Decimal("Infinity")) == "Infinity"
    assert w1x_math._format_decimal_value(Decimal("0E-5")) == "0"
    assert w1x_math._format_decimal_value(Decimal("1E+1200")) == "1E+1200"
    assert w1x_math._format_decimal_value(Decimal("1E+20")) == str(10**20)
    assert w1x_math._format_math_result("raw") == "raw"

    const_node = ast.parse("1.5", mode="eval").body
    assert isinstance(const_node, ast.Constant)
    assert w1x_math._eval_numeric_constant(const_node, "") == (w1x_math.Fraction(3, 2), True)


def test_parse_math_request_rejects_dates_phones_and_extra_words():
    assert w1x_math.is_non_math_literal("12.05.2026") is True
    assert w1x_math.is_non_math_literal("+7 999 123-45-67") is True
    assert w1x_math.parse_math_request("не используй калькулятор 2+2") is None
    assert w1x_math.parse_math_request("2+2 яблоки") is None
    assert w1x_math.parse_math_request("сколько будет ...2+2") == "2+2"

    history = [
        {"role": "user", "content": "10 + 20"},
        {"role": "assistant", "content": "30"},
        {"role": "user", "content": "привет"},
    ]
    assert w1x_math.previous_math_expression(history) == "10 + 20"
    assert w1x_math.previous_math_expression([{"role": "assistant", "content": "2+2"}]) is None
    assert w1x_math.previous_math_expression([{"role": "user", "content": None}]) is None  # type: ignore[list-item]


@pytest.mark.parametrize("expr", ["1e999999", "1e-999999", "1e2501", "1e99999999"])
def test_math_rejects_huge_decimal_exponents_before_fraction_materialization(expr):
    res = calculate_expression(expr)
    assert res.startswith("Ошибка вычисления: ValueError: Слишком большой порядок")


def test_math_zero_power_zero_decimal_and_rational_power_exactness():
    assert calculate_expression("(2**0.5 - 2**0.5) ** 0") == "≈ 1"
    assert calculate_expression("0 ** 0") == "1"

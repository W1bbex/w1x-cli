"""Безопасный AST-вычислитель и распознавание математических запросов."""
import ast
import decimal
import math
import operator
import re
from collections.abc import Callable, Sequence
from decimal import Decimal
from fractions import Fraction

from ..types import ChatMessage


def _frac_floordiv(a: Fraction, b: Fraction) -> Fraction:
    return Fraction(a // b)


def _frac_mod(a: Fraction, b: Fraction) -> Fraction:
    return a % b


_BINARY_OPERATORS: dict[type[ast.operator], Callable[[Fraction, Fraction], Fraction]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: _frac_floordiv,
    ast.Mod: _frac_mod,
    ast.Pow: operator.pow,
}
_UNARY_OPERATORS: dict[type[ast.unaryop], Callable[[Fraction], Fraction]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


_MAX_DECIMAL_EXPONENT = 1000
_MAX_FRACTION_DIGITS = 2500
_MAX_EXACT_DECIMAL_DIGITS = 100
_MAX_EXACT_FRACTION_CHARS = 60


def _exact_decimal_places(denominator: int) -> int | None:
    if denominator <= 0:
        return None
    pow2 = 0
    while denominator % 2 == 0:
        denominator //= 2
        pow2 += 1
    pow5 = 0
    while denominator % 5 == 0:
        denominator //= 5
        pow5 += 1
    if denominator != 1:
        return None
    return max(pow2, pow5)


def _exact_int_root(value: int, degree: int) -> int | None:
    if value < 0 or degree <= 0:
        return None
    if value in (0, 1) or degree == 1:
        return value
    if degree == 2:
        root = math.isqrt(value)
        return root if root * root == value else None
    if value.bit_length() < degree:
        return None
    lo, hi = 1, 1 << ((value.bit_length() + degree - 1) // degree)
    while lo <= hi:
        mid = (lo + hi) // 2
        power = mid ** degree
        if power == value:
            return mid
        if power < value:
            lo = mid + 1
        else:
            hi = mid - 1
    return None


def _check_fraction_magnitude(val: Fraction) -> None:
    if len(str(abs(val.numerator))) > _MAX_FRACTION_DIGITS or len(str(val.denominator)) > _MAX_FRACTION_DIGITS:
        raise ValueError("Слишком большой порядок результата")


def _to_decimal(value: Fraction | Decimal) -> Decimal:
    if isinstance(value, Decimal):
        return value
    return Decimal(value.numerator) / Decimal(value.denominator)


def _check_decimal_magnitude(val: Decimal, *, factor: int = 1) -> None:
    if val.is_finite() and val != 0 and abs(val.adjusted()) > _MAX_DECIMAL_EXPONENT * factor:
        raise ValueError("Слишком большой порядок результата")


def _eval_power(
    left: Fraction | Decimal,
    left_exact: bool,
    right: Fraction | Decimal,
    right_exact: bool,
) -> tuple[Fraction | Decimal, bool]:
    """Вычислить степень с единым контрактом области определения и точности в R."""
    is_integer_exp = (isinstance(right, Fraction) and right.denominator == 1) or (
        isinstance(right, Decimal)
        and right_exact
        and right.is_finite()
        and right == right.to_integral_value()
    )
    ctx = decimal.getcontext()

    if is_integer_exp:
        exp_int = int(right.numerator) if isinstance(right, Fraction) else int(right)
        if abs(exp_int) > _MAX_DECIMAL_EXPONENT:
            raise ValueError("Слишком большая степень")
        if isinstance(left, Fraction):
            if left != 0 and (abs(left.numerator) > 1 or left.denominator > 1) and abs(exp_int) > 10:
                est_log = max(len(str(abs(left.numerator))), len(str(left.denominator))) * abs(exp_int)
                if est_log > _MAX_FRACTION_DIGITS:
                    raise ValueError("Слишком большой порядок результата")
            res_frac: Fraction = left ** exp_int
            _check_fraction_magnitude(res_frac)
            return res_frac, left_exact and right_exact
        ctx.flags[decimal.Inexact] = False
        ctx.flags[decimal.Rounded] = False
        result_dec = left ** exp_int
        _check_decimal_magnitude(result_dec)
        res_exact = (
            left_exact
            and right_exact
            and not ctx.flags[decimal.Inexact]
            and not ctx.flags[decimal.Rounded]
        )
        return result_dec, res_exact

    if isinstance(right, Fraction):
        if abs(right) > _MAX_DECIMAL_EXPONENT:
            raise ValueError("Слишком большая степень")
        if left == 0:
            if right < 0:
                raise ZeroDivisionError("Деление на ноль при возведении нуля в отрицательную степень")
            return Fraction(0), left_exact and right_exact

        result_sign = 1
        if left < 0:
            if right.denominator % 2 == 0:
                raise ValueError("Корень чётной степени из отрицательного числа не определён в вещественных числах")
            if right.numerator % 2 != 0:
                result_sign = -1

        if isinstance(left, Fraction) and right.denominator <= 100:
            exp_den = int(right.denominator)
            num_root = _exact_int_root(abs(left.numerator), exp_den)
            den_root = _exact_int_root(left.denominator, exp_den)
            if num_root is not None and den_root is not None:
                exp_num = int(right.numerator)
                if abs(exp_num) > _MAX_DECIMAL_EXPONENT:
                    raise ValueError("Слишком большая степень")
                if (num_root > 1 or den_root > 1) and abs(exp_num) > 10:
                    est_log = max(len(str(num_root)), len(str(den_root))) * abs(exp_num)
                    if est_log > _MAX_FRACTION_DIGITS:
                        raise ValueError("Слишком большой порядок результата")
                abs_res = Fraction(num_root, den_root) ** exp_num
                _check_fraction_magnitude(abs_res)
                return (-abs_res if result_sign < 0 else abs_res), left_exact and right_exact

        ctx.flags[decimal.Inexact] = False
        ctx.flags[decimal.Rounded] = False
        mag_dec = abs(_to_decimal(left)) ** _to_decimal(right)
        result_dec = -mag_dec if result_sign < 0 else mag_dec
        _check_decimal_magnitude(result_dec)
        res_exact = (
            left_exact
            and right_exact
            and not ctx.flags[decimal.Inexact]
            and not ctx.flags[decimal.Rounded]
        )
        return result_dec, res_exact

    # Приближённая/нецелая Decimal-степень
    if left < 0:
        raise ValueError("Отрицательное основание нельзя возводить в нецелую или приближённую степень в вещественных числах")
    if abs(right) > _MAX_DECIMAL_EXPONENT:
        raise ValueError("Слишком большая степень")
    ctx.flags[decimal.Inexact] = False
    ctx.flags[decimal.Rounded] = False
    result_dec = _to_decimal(left) ** right
    _check_decimal_magnitude(result_dec)
    res_exact = (
        left_exact
        and right_exact
        and not ctx.flags[decimal.Inexact]
        and not ctx.flags[decimal.Rounded]
    )
    return result_dec, res_exact


def _eval_decimal_binop(
    op: ast.operator,
    left: Fraction | Decimal,
    left_exact: bool,
    right: Fraction | Decimal,
    right_exact: bool,
) -> tuple[Decimal, bool]:
    ctx = decimal.getcontext()
    ctx.flags[decimal.Inexact] = False
    ctx.flags[decimal.Rounded] = False
    l_dec = _to_decimal(left)
    r_dec = _to_decimal(right)
    if isinstance(op, ast.Add):
        res_dec = l_dec + r_dec
    elif isinstance(op, ast.Sub):
        res_dec = l_dec - r_dec
    elif isinstance(op, ast.Mult):
        res_dec = l_dec * r_dec
    elif isinstance(op, ast.Div):
        res_dec = l_dec / r_dec
    elif isinstance(op, ast.FloorDiv):
        q = l_dec // r_dec
        if (l_dec % r_dec) != 0 and ((l_dec < 0) != (r_dec < 0)):
            q -= 1
        res_dec = q
    elif isinstance(op, ast.Mod):
        rem = l_dec % r_dec
        if rem != 0 and ((l_dec < 0) != (r_dec < 0)):
            rem += r_dec
        res_dec = rem
    else:
        raise ValueError("Неподдерживаемая операция")
    _check_decimal_magnitude(res_dec, factor=2)
    res_exact = (
        left_exact
        and right_exact
        and not ctx.flags[decimal.Inexact]
        and not ctx.flags[decimal.Rounded]
    )
    return res_dec, res_exact


def _evaluate_math_node(node: ast.AST, source: str = "") -> tuple[Fraction | Decimal, bool]:
    if isinstance(node, ast.Expression):
        return _evaluate_math_node(node.body, source)
    if isinstance(node, ast.Constant) and type(node.value) in {int, float}:
        if isinstance(node.value, int):
            return Fraction(node.value), True
        if source:
            segment = ast.get_source_segment(source, node)
            if segment:
                return Fraction(Decimal(segment.strip().replace("_", ""))), True
        return Fraction(Decimal(str(node.value))), True
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        operand, exact = _evaluate_math_node(node.operand, source)
        if isinstance(operand, Decimal):
            return (+operand if isinstance(node.op, ast.UAdd) else -operand), exact
        return _UNARY_OPERATORS[type(node.op)](operand), exact
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        left, left_exact = _evaluate_math_node(node.left, source)
        right, right_exact = _evaluate_math_node(node.right, source)
        if isinstance(node.op, ast.Pow):
            return _eval_power(left, left_exact, right, right_exact)
        if isinstance(left, Decimal) or isinstance(right, Decimal):
            return _eval_decimal_binop(node.op, left, left_exact, right, right_exact)
        result_frac = _BINARY_OPERATORS[type(node.op)](left, right)
        _check_fraction_magnitude(result_frac)
        return result_frac, left_exact and right_exact
    raise ValueError("Разрешены только числа, скобки и операции + - * / // % **")


def _format_decimal_value(val: Decimal) -> str:
    if not val.is_finite():
        return str(val)
    if val == 0:
        return "0"
    val_norm = val.normalize()
    if val_norm == 0:
        return "0"
    if abs(val_norm.adjusted()) > _MAX_DECIMAL_EXPONENT:
        return str(val_norm)
    _sign, _digits, exponent = val_norm.as_tuple()
    if isinstance(exponent, int) and exponent > 0:
        return str(int(val_norm))
    formatted = f"{val_norm:f}"
    if "." in formatted:
        formatted = formatted.rstrip("0").rstrip(".")
    return "0" if formatted in {"", "-0"} else formatted


def _format_math_result(val: Fraction | Decimal | object, *, exact: bool = True) -> str:
    if isinstance(val, Fraction):
        if val.denominator == 1:
            return str(val.numerator) if exact else f"≈ {val.numerator}"
        places = _exact_decimal_places(val.denominator)
        if exact and places is not None and places <= _MAX_EXACT_DECIMAL_DIGITS:
            with decimal.localcontext() as ctx:
                ctx.prec = max(100, len(str(abs(val.numerator))) + places + 10)
                ctx.flags[decimal.Inexact] = False
                ctx.flags[decimal.Rounded] = False
                dec_val = Decimal(val.numerator) / Decimal(val.denominator)
                if not ctx.flags[decimal.Inexact] and not ctx.flags[decimal.Rounded]:
                    return _format_decimal_value(dec_val)
        approx_dec = Decimal(val.numerator) / Decimal(val.denominator)
        approx_str = _format_decimal_value(approx_dec)
        if exact and len(str(abs(val.numerator))) + len(str(val.denominator)) <= _MAX_EXACT_FRACTION_CHARS:
            return f"{val.numerator}/{val.denominator} (≈ {approx_str})"
        return f"≈ {approx_str}"
    if isinstance(val, Decimal):
        formatted = _format_decimal_value(val)
        return formatted if exact else f"≈ {formatted}"
    return str(val)


def calculate_expression(expression: str) -> str:
    """Точно вычислить арифметическое выражение без приблизительного счёта.

    Args:
        expression: Выражение с числами, скобками и операциями + - * / // % **.

    Returns:
        Точный результат вычисления или описание ошибки.
    """
    expression = str("" if expression is None else expression).strip()
    if not expression or len(expression) > 300:
        return "Ошибка: выражение пустое или слишком длинное."
    try:
        tree = ast.parse(expression, mode="eval")
        with decimal.localcontext() as ctx:
            ctx.prec = max(ctx.prec, 100)
            result, exact = _evaluate_math_node(tree, expression)
            return _format_math_result(result, exact=exact)
    except Exception as error:
        return f"Ошибка вычисления: {type(error).__name__}: {error}"


_MATH_ALLOWED_WORDS = {
    "а", "будет", "вычисли", "вычислить", "калькулятором", "математикой",
    "пожалуйста", "посчитай", "проверь", "результат", "сколько", "точно",
    "чему", "равно", "равен", "теперь",
}


def _is_non_math_literal(candidate: str) -> bool:
    if re.search(r"\b\d{4}-\d{1,2}-\d{1,2}\b", candidate):
        return True
    if re.search(r"\b\d{1,2}[./]\d{1,2}[./]\d{2,4}\b", candidate):
        return True
    if re.search(r"\b\d{1,3}(?:,\d{3})+\b", candidate):
        return True
    if re.search(r"^\+?\d[\d\s()-]{6,}\d$", candidate) and not re.search(r"[+*/%]|(?:\s-\s)", candidate.lstrip("+")):
        return True
    return False


def parse_math_request(text: str) -> str | None:
    """Извлечь чистое арифметическое выражение из текста пользователя."""
    normalized = text.lower().replace("×", "*").replace("÷", "/")
    if re.search(r"не\s+(?:используй|вызывай).*калькулятор", normalized):
        return None
    if re.search(r"[√^]", normalized):
        return None
    candidates = re.findall(r"(?<![\w.])[\d\s().,+\-*/%]{3,}(?![\w.])", normalized)
    cleaned_candidates: list[str] = []
    for candidate in candidates:
        cand_clean = candidate.rstrip(" ,.").lstrip(" ,")
        if cand_clean.startswith(".") and not re.match(r"^\.\d", cand_clean):
            cand_clean = cand_clean.lstrip(".")
        if (
            re.search(r"[+\-*/%]", cand_clean)
            and re.search(r"\d", cand_clean)
            and not _is_non_math_literal(cand_clean)
        ):
            cleaned_candidates.append(cand_clean)
    if not cleaned_candidates:
        return None
    raw_best = str(max(cleaned_candidates, key=len))
    expression = raw_best.replace(",", ".").strip()
    remaining = normalized.replace(raw_best, " ", 1)
    # Отказываемся, если остались лишние числа/операторы/неизвестные слова или второй вопрос через ;/?
    remaining_clean = re.sub(r"[?!.,:;\s\"'«»—–()]+", " ", remaining).strip()
    if re.search(r"[\d+\-*/%=^√×÷]", remaining_clean):
        return None
    words = set(re.findall(r"[a-zа-яё]+", remaining_clean))
    if words and not words <= _MATH_ALLOWED_WORDS:
        return None
    try:
        tree = ast.parse(expression, mode="eval")
        with decimal.localcontext() as ctx:
            ctx.prec = max(ctx.prec, 100)
            _evaluate_math_node(tree, expression)
    except Exception:
        return None
    return expression


def previous_math_expression(messages: Sequence[ChatMessage]) -> str | None:
    """Найти последнее математическое выражение в истории сообщений пользователя."""
    for message in reversed(messages):
        if message.get("role") != "user":
            continue
        expression = parse_math_request(message.get("content", ""))
        if expression:
            return expression
    return None


def needs_clarification(text: str) -> bool:
    """Определить короткие неопределённые запросы, требующие уточнения."""
    normalized = " ".join(text.casefold().strip(" .!?,-").split())
    vague_patterns = [
        r"(?:сделай|повтори|реши|запусти|удали)(?:\s+(?:это|там|так))?(?:\s+как\s+(?:вчера|раньше))?",
        r"(?:я\s+же\s+)?(?:сказал|писал)\s+уже",
        r"сделай\s+как\s+(?:вчера|раньше)",
    ]
    return len(normalized) < 80 and any(
        re.fullmatch(pattern, normalized) for pattern in vague_patterns
    )

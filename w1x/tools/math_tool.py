"""Безопасный AST-вычислитель и распознавание математических запросов."""
import ast
import decimal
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


def _check_fraction_magnitude(val: Fraction) -> None:
    if len(str(abs(val.numerator))) > _MAX_FRACTION_DIGITS or len(str(val.denominator)) > _MAX_FRACTION_DIGITS:
        raise ValueError("Слишком большой порядок результата")


def _evaluate_math_node(node: ast.AST, source: str = "") -> Fraction | Decimal:
    if isinstance(node, ast.Expression):
        return _evaluate_math_node(node.body, source)
    if isinstance(node, ast.Constant) and type(node.value) in {int, float}:
        if isinstance(node.value, int):
            return Fraction(node.value)
        if source:
            segment = ast.get_source_segment(source, node)
            if segment:
                return Fraction(Decimal(segment.strip().replace("_", "")))
        return Fraction(Decimal(str(node.value)))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        operand = _evaluate_math_node(node.operand, source)
        if isinstance(operand, Decimal):
            return +operand if isinstance(node.op, ast.UAdd) else -operand
        return _UNARY_OPERATORS[type(node.op)](operand)
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        left = _evaluate_math_node(node.left, source)
        right = _evaluate_math_node(node.right, source)
        if isinstance(node.op, ast.Pow):
            right_dec = (
                right
                if isinstance(right, Decimal)
                else Decimal(right.numerator) / Decimal(right.denominator)
            )
            if abs(right_dec) > _MAX_DECIMAL_EXPONENT:
                raise ValueError("Слишком большая степень")
            if isinstance(left, Fraction) and isinstance(right, Fraction) and right.denominator == 1:
                exp_int = int(right.numerator)
                if left != 0 and abs(left) > 1 and abs(exp_int) > 10:
                    est_log = len(str(abs(left.numerator))) * abs(exp_int)
                    if est_log > _MAX_FRACTION_DIGITS:
                        raise ValueError("Слишком большой порядок результата")
                res_frac: Fraction = left ** exp_int
                _check_fraction_magnitude(res_frac)
                return res_frac
            left_dec = (
                left
                if isinstance(left, Decimal)
                else Decimal(left.numerator) / Decimal(left.denominator)
            )
            result_dec = left_dec ** right_dec
            if result_dec.is_finite() and result_dec != 0 and abs(result_dec.adjusted()) > _MAX_DECIMAL_EXPONENT:
                raise ValueError("Слишком большой порядок результата")
            return result_dec

        if isinstance(left, Decimal) or isinstance(right, Decimal):
            l_dec = left if isinstance(left, Decimal) else Decimal(left.numerator) / Decimal(left.denominator)
            r_dec = right if isinstance(right, Decimal) else Decimal(right.numerator) / Decimal(right.denominator)
            if isinstance(node.op, ast.Add):
                res_dec = l_dec + r_dec
            elif isinstance(node.op, ast.Sub):
                res_dec = l_dec - r_dec
            elif isinstance(node.op, ast.Mult):
                res_dec = l_dec * r_dec
            elif isinstance(node.op, ast.Div):
                res_dec = l_dec / r_dec
            elif isinstance(node.op, ast.FloorDiv):
                q = l_dec // r_dec
                if (l_dec % r_dec) != 0 and ((l_dec < 0) != (r_dec < 0)):
                    q -= 1
                res_dec = q
            elif isinstance(node.op, ast.Mod):
                rem = l_dec % r_dec
                if rem != 0 and ((l_dec < 0) != (r_dec < 0)):
                    rem += r_dec
                res_dec = rem
            else:
                raise ValueError("Неподдерживаемая операция")
            if res_dec.is_finite() and res_dec != 0 and abs(res_dec.adjusted()) > _MAX_DECIMAL_EXPONENT * 2:
                raise ValueError("Слишком большой порядок результата")
            return res_dec

        result_frac = _BINARY_OPERATORS[type(node.op)](left, right)
        _check_fraction_magnitude(result_frac)
        return result_frac
    raise ValueError("Разрешены только числа, скобки и операции + - * / // % **")


def _format_math_result(val: Fraction | Decimal | object) -> str:
    if isinstance(val, Fraction):
        if val.denominator == 1:
            return str(val.numerator)
        val = Decimal(val.numerator) / Decimal(val.denominator)
    if isinstance(val, Decimal):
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
            result = _evaluate_math_node(tree, expression)
            return _format_math_result(result)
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

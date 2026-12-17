"""Инструмент и парсер запросов даты и времени."""
import json
import os
import re
from datetime import date, datetime, timedelta, timezone, tzinfo
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

WEEKDAYS_RU = [
    "понедельник", "вторник", "среда", "четверг", "пятница", "суббота", "воскресенье",
]
MONTHS_RU = [
    "января", "февраля", "марта", "апреля", "мая", "июня",
    "июля", "августа", "сентября", "октября", "ноября", "декабря",
]


def _plural_ru(value: int, one: str, few: str, many: str) -> str:
    value = abs(int(value))
    if value % 10 == 1 and value % 100 != 11:
        return one
    if value % 10 in {2, 3, 4} and value % 100 not in {12, 13, 14}:
        return few
    return many


def _format_datetime_ru(value: datetime) -> str:
    return (
        f"{WEEKDAYS_RU[value.weekday()]}, {value.day} "
        f"{MONTHS_RU[value.month - 1]} {value.year} года, "
        f"{value:%H:%M:%S}"
    )


def _format_offset(
    delta: timedelta | None = None,
    days: int = 0,
    hours: int = 0,
    minutes: int = 0,
    seconds: int = 0,
) -> str:
    if delta is None:
        delta = timedelta(days=days, hours=hours, minutes=minutes, seconds=seconds)
    total_seconds = int(abs(delta.total_seconds()))
    d = total_seconds // 86400
    rem = total_seconds % 86400
    h = rem // 3600
    rem = rem % 3600
    m = rem // 60
    s = rem % 60
    parts = []
    if d:
        parts.append(f"{d} {_plural_ru(d, 'день', 'дня', 'дней')}")
    if h:
        parts.append(f"{h} {_plural_ru(h, 'час', 'часа', 'часов')}")
    if m:
        parts.append(f"{m} {_plural_ru(m, 'минута', 'минуты', 'минут')}")
    if s:
        parts.append(f"{s} {_plural_ru(s, 'секунда', 'секунды', 'секунд')}")
    return " ".join(parts) or "0 секунд"


def _resolve_target_tz(naive_dt: datetime) -> tzinfo | None:
    """Определить часовой пояс с учётом DST для целевой даты (ZoneInfo из TZ или локальная ОС)."""
    tz_name = os.environ.get("TZ", "").strip()
    if tz_name:
        try:
            return ZoneInfo(tz_name)
        except ZoneInfoNotFoundError:
            pass
    return naive_dt.astimezone().tzinfo


def calculate_datetime(
    days: int = 0,
    hours: int = 0,
    minutes: int = 0,
    seconds: int = 0,
    base_datetime: str = "",
) -> str:
    """Точно получить текущую дату/время или вычислить смещение.

    Args:
        days: Количество дней вперёд (+) или назад (-).
        hours: Количество часов вперёд (+) или назад (-).
        minutes: Количество минут вперёд (+) или назад (-).
        seconds: Количество секунд вперёд (+) или назад (-).
        base_datetime: Необязательная исходная дата ISO 8601. Если пусто — сейчас.

    Returns:
        JSON с готовым полем answer, которое нельзя пересчитывать или изменять.
    """
    try:
        days = int(float(days or 0))
        hours = int(float(hours or 0))
        minutes = int(float(minutes or 0))
        seconds = int(float(seconds or 0))
    except (ValueError, TypeError, OverflowError):
        return json.dumps(
            {"error": "Некорректные параметры смещения времени."},
            ensure_ascii=False,
        )
    if (
        abs(days) > 365000
        or abs(hours) > 1_000_000
        or abs(minutes) > 10_000_000
        or abs(seconds) > 600_000_000
    ):
        return json.dumps(
            {"error": "Слишком большое смещение даты или времени."},
            ensure_ascii=False,
        )

    tz_name = os.environ.get("TZ", "").strip()
    env_zone: tzinfo | None = None
    if tz_name:
        try:
            env_zone = ZoneInfo(tz_name)
        except ZoneInfoNotFoundError:
            env_zone = None

    system_now = (
        datetime.now(env_zone).replace(microsecond=0)
        if env_zone is not None
        else datetime.now().astimezone().replace(microsecond=0)
    )
    use_dynamic_local_tz = False
    if base_datetime:
        try:
            raw_iso = str(base_datetime).strip()
            if raw_iso.endswith(("Z", "z")):
                raw_iso = raw_iso[:-1] + "+00:00"
            if re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw_iso):
                parsed_date = date.fromisoformat(raw_iso)
                naive_base = datetime(parsed_date.year, parsed_date.month, parsed_date.day)
                use_dynamic_local_tz = True
                now = naive_base.replace(tzinfo=_resolve_target_tz(naive_base))
            else:
                parsed_dt = datetime.fromisoformat(raw_iso)
                if parsed_dt.tzinfo is None:
                    use_dynamic_local_tz = True
                    now = parsed_dt.replace(tzinfo=_resolve_target_tz(parsed_dt))
                else:
                    # An explicitly supplied ISO offset stays fixed.
                    now = parsed_dt
            now = now.replace(microsecond=0)
        except ValueError:
            return json.dumps(
                {"error": "Неправильная исходная дата. Используй ISO 8601."},
                ensure_ascii=False,
            )
    else:
        now = system_now
        use_dynamic_local_tz = True
    delta = timedelta(
        days=days,
        hours=hours,
        minutes=minutes,
        seconds=seconds,
    )
    try:
        if use_dynamic_local_tz and now.tzinfo is not None:
            result_utc = now.astimezone(timezone.utc) + delta
            if env_zone is not None:
                result = result_utc.astimezone(env_zone)
            else:
                result = result_utc.astimezone()
        else:
            result = now + delta
    except OverflowError:
        return json.dumps({"error": "Смещение даты слишком велико."}, ensure_ascii=False)
    offset = result.strftime("%z") if delta != timedelta(0) else now.strftime("%z")
    offset = f"{offset[:3]}:{offset[3:]}" if len(offset) == 5 else offset

    current_text = _format_datetime_ru(now)
    base_label = "Исходный момент" if base_datetime else "Сейчас"
    if delta == timedelta(0):
        answer = f"{base_label}: {current_text}."
    else:
        direction = "назад" if delta.total_seconds() < 0 else "вперёд"
        offset_text = _format_offset(delta)
        answer = (
            f"{base_label}: {current_text}.\n"
            f"{offset_text.capitalize()} {direction}: "
            f"{_format_datetime_ru(result)}."
        )

    return json.dumps(
        {
            "current": now.isoformat(),
            "offset": {
                "days": days,
                "hours": hours,
                "minutes": minutes,
                "seconds": seconds,
            },
            "result": result.isoformat(),
            "timezone": "локальный часовой пояс системы",
            "utc_offset": offset,
            "answer": answer,
            "instruction": "Вернуть поле answer дословно без пересчёта.",
        },
        ensure_ascii=False,
    )


_TIME_UNIT_SPECS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("week", ("неделя", "недели", "неделю", "недель", "нед")),
    ("day", ("день", "дня", "дней", "дн")),
    ("hour", ("час", "часа", "часов", "ч")),
    ("minute", ("минута", "минуты", "минуту", "минут", "мин", "м")),
    ("second", ("секунда", "секунды", "секунду", "секунд", "сек")),
)
_UNIT_KIND_BY_FORM: dict[str, str] = {
    form: kind
    for kind, forms in _TIME_UNIT_SPECS
    for form in forms
}
_TIME_UNIT_PATTERN = "|".join(
    re.escape(form) for form in sorted(_UNIT_KIND_BY_FORM, key=len, reverse=True)
)
_TIME_VALUE_RE = re.compile(
    rf"(?<![\d:\w.,])(?P<value>[+-]?\d+(?:[.,]\d+)?)\s*"
    rf"(?P<unit>{_TIME_UNIT_PATTERN})(?=\s|$|[,.!?;])",
    re.IGNORECASE,
)
_UNSUPPORTED_DURATION_UNIT_RE = re.compile(
    r"(?<![\d:\w.,])[+-]?\d+(?:[.,]\d+)?\s*(?:месяц\w*|мес|год\w*|лет)\b",
    re.IGNORECASE,
)
_MONTH_NUMBER_RU = {name: index + 1 for index, name in enumerate(MONTHS_RU)}
_MONTH_PATTERN = "|".join(_MONTH_NUMBER_RU)
_TIME_CLOCK_RE = re.compile(r"\b(\d{1,2}):(\d{2})(?::(\d{2}))?\b")
_TEXT_DATE_RE = re.compile(rf"\b(\d{{1,2}})\s+({_MONTH_PATTERN})(?:\s+(\d{{4}}))?\b")
_NUMERIC_DATE_RE = re.compile(r"\b(\d{1,2})[./](\d{1,2})[./](\d{4}|\d{2})\b")
_ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")
_FORWARD_RE = re.compile(r"\b(вперед|через|прибав\w*|добав\w*|плюс)\b")
_BACKWARD_RE = re.compile(r"\b(назад|отмот\w*|вычт\w*|минус)\b")
_CLAUSE_SEP_RE = re.compile(r"(?:[,;]|\b(?:и|а)\b)")
_INVALID_BASE_DATETIME = "__INVALID_BASE_DATETIME__"
_INVALID_BASE_DATETIME_ERROR = "Ошибка: указана несуществующая календарная дата или время."


def _extract_base_datetime(text: str) -> str:
    normalized = text.lower().replace("ё", "е")
    parsed_time: tuple[int, int, int] | None = None
    for time_match in _TIME_CLOCK_RE.finditer(normalized):
        h_val = int(time_match.group(1))
        m_val = int(time_match.group(2))
        s_val = int(time_match.group(3) or 0)
        if h_val > 23 or m_val > 59 or s_val > 59:
            return _INVALID_BASE_DATETIME
        if parsed_time is None:
            parsed_time = (h_val, m_val, s_val)

    date_match = _TEXT_DATE_RE.search(normalized)
    numeric_date_match = _NUMERIC_DATE_RE.search(normalized)
    iso_date_match = _ISO_DATE_RE.search(normalized)
    has_any_date = bool(date_match or numeric_date_match or iso_date_match)
    if parsed_time is None and not has_any_date:
        return ""

    tz_name = os.environ.get("TZ", "").strip()
    current = datetime.now().astimezone().replace(microsecond=0)
    if tz_name:
        try:
            current = datetime.now(ZoneInfo(tz_name)).replace(microsecond=0)
        except ZoneInfoNotFoundError:
            pass
    if date_match:
        day = int(date_match.group(1))
        month = _MONTH_NUMBER_RU[date_match.group(2)]
        year = int(date_match.group(3)) if date_match.group(3) else current.year
    elif numeric_date_match:
        day = int(numeric_date_match.group(1))
        month = int(numeric_date_match.group(2))
        raw_year = int(numeric_date_match.group(3))
        year = raw_year + 2000 if raw_year < 100 else raw_year
    elif iso_date_match:
        year = int(iso_date_match.group(1))
        month = int(iso_date_match.group(2))
        day = int(iso_date_match.group(3))
    else:
        day = current.day
        month = current.month
        year = current.year
    hour, minute, second = parsed_time if parsed_time is not None else (0, 0, 0)
    try:
        base = datetime(year, month, day, hour, minute, second)
    except ValueError:
        return _INVALID_BASE_DATETIME
    # Keep natural-language wall time local. Encoding it as an ISO offset here
    # would freeze the offset before calculate_datetime crosses a DST boundary.
    return base.isoformat()


_DIRECT_TIME_WORDS = {
    *_MONTH_NUMBER_RU.keys(),
    *_UNIT_KIND_BY_FORM.keys(),
    "а", "будет", "будут", "будущий", "бы", "был", "была", "было", "были",
    "в", "вперед", "времени", "время", "вычти", "дата", "дату", "добавь",
    "если", "и", "какая", "какой", "какое", "какие", "который", "год",
    "месяц", "минус", "на", "назад", "от", "отмотай", "отмотать", "плюс",
    "пожалуйста", "покажи", "посчитай", "прибавь", "привет", "скажи",
    "сколько", "сейчас", "сегодня", "тому", "теперь", "точно", "точное",
    "точный", "ровно", "ответь", "назови", "через", "число", "что",
}


def _is_pure_datetime_request(normalized: str) -> bool:
    words = re.findall(r"[a-zа-я]+", normalized)
    return bool(words) and all(word in _DIRECT_TIME_WORDS for word in words)


def _add_scaled_unit(
    values: dict[str, Any],
    unit: str,
    signed_amount: float,
) -> None:
    """Преобразовать целочисленную или дробную длительность в целые (days, hours, minutes, seconds)."""
    kind = _UNIT_KIND_BY_FORM[unit.lower()]
    if kind == "week":
        days_float = signed_amount * 7.0
        whole_days = int(days_float)
        rem_secs = round((days_float - whole_days) * 86400)
        values["days"] += whole_days
        values["seconds"] += rem_secs
        return
    if kind == "day":
        whole_days = int(signed_amount)
        rem_secs = round((signed_amount - whole_days) * 86400)
        values["days"] += whole_days
        values["seconds"] += rem_secs
        return
    if kind == "hour":
        whole_hours = int(signed_amount)
        rem_secs = round((signed_amount - whole_hours) * 3600)
        rem_mins = int(rem_secs // 60) if rem_secs >= 0 else -int((-rem_secs) // 60)
        rem_secs_left = rem_secs - rem_mins * 60
        values["hours"] += whole_hours
        values["minutes"] += rem_mins
        values["seconds"] += rem_secs_left
        return
    if kind == "minute":
        whole_mins = int(signed_amount)
        rem_secs = round((signed_amount - whole_mins) * 60)
        values["minutes"] += whole_mins
        values["seconds"] += rem_secs
        return
    values["seconds"] += int(round(signed_amount))


def _last_direction(text: str) -> int | None:
    fwd_matches = list(_FORWARD_RE.finditer(text))
    bwd_matches = list(_BACKWARD_RE.finditer(text))
    if not fwd_matches and not bwd_matches:
        return None
    last_fwd = fwd_matches[-1].end() if fwd_matches else -1
    last_bwd = bwd_matches[-1].end() if bwd_matches else -1
    return 1 if last_fwd > last_bwd else -1


def _first_direction(text: str) -> int | None:
    fwd_match = _FORWARD_RE.search(text)
    bwd_match = _BACKWARD_RE.search(text)
    if fwd_match and bwd_match:
        return 1 if fwd_match.start() < bwd_match.start() else -1
    if fwd_match:
        return 1
    if bwd_match:
        return -1
    return None


def _resolve_match_direction(
    normalized: str,
    match: re.Match[str],
    default_direction: int,
) -> int:
    prefix = normalized[:match.start()]
    last_sep_before = None
    for sep in _CLAUSE_SEP_RE.finditer(prefix):
        last_sep_before = sep.end()
    clause_prefix = prefix[last_sep_before:] if last_sep_before is not None else prefix
    dir_before = _last_direction(clause_prefix)
    if dir_before is not None:
        return dir_before

    suffix = normalized[match.end():]
    sep_after = _CLAUSE_SEP_RE.search(suffix)
    clause_suffix = suffix[:sep_after.start()] if sep_after is not None else suffix
    dir_after = _first_direction(clause_suffix)
    if dir_after is not None:
        return dir_after

    prior_dir = _last_direction(prefix)
    return prior_dir if prior_dir is not None else default_direction


def _has_timezone_or_city(normalized: str) -> bool:
    return bool(
        re.search(r"\b(?:времени|время|час|дата|день)\s+(?:в|во|по|для|на)\s+[a-zа-яё-]{2,}", normalized)
        or re.search(r"\bпо\s+(?:utc|gmt|мск|гринвич\w*)\b", normalized)
    )


def _split_sentences(text: str) -> list[str]:
    return [
        piece.strip()
        for piece in re.findall(r"(?:[^?!;.]|\.(?=\d))+[?!;.]*", text)
        if piece.strip()
    ]


def parse_datetime_request(text: str, require_pure: bool = True) -> dict[str, Any] | None:
    """Распознать запрос даты/времени или смещения из текста пользователя."""
    normalized = " ".join(text.lower().replace("ё", "е").split())
    if len(normalized) > 240:
        return None
    if require_pure and not _is_pure_datetime_request(normalized):
        return None
    if require_pure and (
        len([part for part in normalized.split(";") if part.strip()]) > 1
        or len(_split_sentences(normalized)) > 1
    ):
        return None
    if _UNSUPPORTED_DURATION_UNIT_RE.search(normalized):
        return None

    matches = list(_TIME_VALUE_RE.finditer(normalized))
    forward = bool(_FORWARD_RE.search(normalized))
    backward = bool(_BACKWARD_RE.search(normalized))

    if matches and (forward or backward or any(
        match.group("value").startswith(("+", "-")) for match in matches
    )):
        default_direction = 1 if forward else -1 if backward else 1
        values: dict[str, Any] = {"days": 0, "hours": 0, "minutes": 0, "seconds": 0}
        for match in matches:
            raw_str = match.group("value")
            raw_value = float(raw_str.replace(",", "."))
            if raw_str.startswith(("+", "-")):
                value = raw_value
            else:
                comp_dir = _resolve_match_direction(normalized, match, default_direction)
                value = abs(raw_value) * comp_dir
            _add_scaled_unit(values, match.group("unit"), value)
        base_datetime = _extract_base_datetime(text)
        if base_datetime == _INVALID_BASE_DATETIME:
            return {"error": _INVALID_BASE_DATETIME_ERROR}
        if base_datetime:
            values["base_datetime"] = base_datetime
        return values

    bare_offset = re.fullmatch(
        r"(?:а\s+)?(?:если\s+)?(\d+)\s*"
        r"(назад|вперед)[?!.]*",
        normalized,
    )
    if bare_offset:
        hours = int(bare_offset.group(1))
        if bare_offset.group(2) == "назад":
            hours = -hours
        result: dict[str, Any] = {"days": 0, "hours": hours, "minutes": 0, "seconds": 0}
        base_datetime = _extract_base_datetime(text)
        if base_datetime == _INVALID_BASE_DATETIME:
            return {"error": _INVALID_BASE_DATETIME_ERROR}
        if base_datetime:
            result["base_datetime"] = base_datetime
        return result

    current_time_patterns = [
        r"\bкоторый\s+час\b",
        r"\bсколько\s+(?:сейчас\s+)?времени\b",
        r"\bкакое\s+сейчас\s+время\b",
        r"\bсколько\s+сейчас\b",
        r"\bкакая\s+(?:сейчас|сегодня)\s+дата\b",
        r"\bкакой\s+сегодня\s+день\b",
        r"\bскажи\s+(?:сегодняшнюю\s+)?дату\b",
        r"\bсегодняшняя\s+дата\b",
    ]
    if not _has_timezone_or_city(normalized) and any(
        re.search(pattern, normalized) for pattern in current_time_patterns
    ):
        return {"days": 0, "hours": 0, "minutes": 0, "seconds": 0}
    return None


def split_datetime_request(text: str) -> tuple[dict[str, Any] | None, str]:
    """Отделить единственный временной подзапрос от основного вопроса в комбинированном промпте."""
    pure_arguments = parse_datetime_request(text, require_pure=True)
    if pure_arguments is not None:
        return pure_arguments, ""

    pieces = _split_sentences(text)
    if len(pieces) > 1:
        matched_args: list[dict[str, Any]] = []
        remaining: list[str] = []
        previous_was_time = False
        for piece in pieces:
            piece_arguments = parse_datetime_request(piece, require_pure=True)
            if piece_arguments is not None:
                matched_args.append(piece_arguments)
                previous_was_time = True
                continue
            normalized_piece = " ".join(piece.lower().replace("ё", "е").split())
            is_time_format_tail = (
                previous_was_time
                and _is_pure_datetime_request(normalized_piece)
                and not re.search(r"\d", normalized_piece)
                and not _FORWARD_RE.search(normalized_piece)
                and not _BACKWARD_RE.search(normalized_piece)
            )
            if is_time_format_tail:
                continue
            if parse_datetime_request(piece, require_pure=False) is not None:
                return None, text
            remaining.append(piece)
            previous_was_time = False

        if len(matched_args) != 1:
            return None, text
        return matched_args[0], " ".join(remaining).strip()

    normalized_text = " ".join(text.lower().replace("ё", "е").split())
    if _has_timezone_or_city(normalized_text):
        return None, text

    cleanup_patterns = [
        r"\bкакая\s+сегодня\s+дата\b",
        r"\bкакое\s+сейчас\s+время\b",
        r"\bсколько\s+сейчас\s+времени\b",
        r"\bскажи\s+(?:сегодняшнюю\s+)?дату\b",
    ]
    cleaned = text
    for pattern in cleanup_patterns:
        cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^\s*[,;:-]?\s*(?:и\s+)?", "", cleaned).strip()
    if cleaned != text.strip():
        if parse_datetime_request(cleaned, require_pure=False) is not None:
            return None, text
        return {"days": 0, "hours": 0, "minutes": 0, "seconds": 0}, cleaned
    return None, text


def datetime_answer(arguments: dict[str, Any]) -> str:
    """Преобразовать разобранные аргументы времени в готовый текстовый ответ."""
    if "error" in arguments:
        return str(arguments["error"])
    raw_result = calculate_datetime(**arguments)
    try:
        payload = json.loads(raw_result)
    except json.JSONDecodeError:
        return raw_result
    return str(payload.get("answer") or payload.get("error") or raw_result)

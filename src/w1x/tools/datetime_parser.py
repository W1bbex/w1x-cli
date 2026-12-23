"""Natural-language Russian datetime request parsing and prompt splitting."""
from __future__ import annotations

import re
from collections.abc import Callable
from datetime import datetime, tzinfo
from typing import Any

_MONTHS_RU = (
    "января", "февраля", "марта", "апреля", "мая", "июня",
    "июля", "августа", "сентября", "октября", "ноября", "декабря",
)
_TIME_UNIT_SPECS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("week", ("неделя", "недели", "неделю", "недель", "нед")),
    ("day", ("день", "дня", "дней", "дн")),
    ("hour", ("час", "часа", "часов", "ч")),
    ("minute", ("минута", "минуты", "минуту", "минут", "мин", "м")),
    ("second", ("секунда", "секунды", "секунду", "секунд", "сек")),
)
_UNIT_KIND_BY_FORM: dict[str, str] = {
    form: kind for kind, forms in _TIME_UNIT_SPECS for form in forms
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
_MONTH_NUMBER_RU = {name: index + 1 for index, name in enumerate(_MONTHS_RU)}
_MONTH_PATTERN = "|".join(_MONTH_NUMBER_RU)
_TIME_CLOCK_RE = re.compile(r"\b(\d{1,2}):(\d{2})(?::(\d{2}))?\b")
_TEXT_DATE_RE = re.compile(rf"\b(\d{{1,2}})\s+({_MONTH_PATTERN})(?:\s+(\d{{4}}))?\b")
_NUMERIC_DATE_RE = re.compile(r"\b(\d{1,2})[./](\d{1,2})[./](\d{4}|\d{2})\b")
_ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")
_FORWARD_RE = re.compile(r"\b(вперед|через|прибав\w*|добав\w*|плюс)\b")
_BACKWARD_RE = re.compile(r"\b(назад|отмот\w*|вычт\w*|минус)\b")
_CLAUSE_SEP_RE = re.compile(r"(?:[,;]|\b(?:и|а)\b)")
_BARE_OFFSET_RE = re.compile(r"(?:а\s+)?(?:если\s+)?(\d+)\s*(назад|вперед)[?!.]*")
_INVALID_BASE_DATETIME = "__INVALID_BASE_DATETIME__"
_INVALID_BASE_DATETIME_ERROR = "Ошибка: указана несуществующая календарная дата или время."
_CURRENT_TIME_PATTERNS = (
    r"\bкоторый\s+час\b",
    r"\bсколько\s+(?:сейчас\s+)?времени\b",
    r"\bкакое\s+сейчас\s+время\b",
    r"\bсколько\s+сейчас\b",
    r"\bкакая\s+(?:сейчас|сегодня)\s+дата\b",
    r"\bкакой\s+сегодня\s+день\b",
    r"\bскажи\s+(?:сегодняшнюю\s+)?дату\b",
    r"\bсегодняшняя\s+дата\b",
)
_CLEANUP_PATTERNS = (
    r"\bкакая\s+сегодня\s+дата\b",
    r"\bкакое\s+сейчас\s+время\b",
    r"\bсколько\s+сейчас\s+времени\b",
    r"\bскажи\s+(?:сегодняшнюю\s+)?дату\b",
)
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


def _parse_clock_time(normalized: str) -> tuple[int, int, int] | None | str:
    parsed_time: tuple[int, int, int] | None = None
    for match in _TIME_CLOCK_RE.finditer(normalized):
        h_val, m_val, s_val = int(match.group(1)), int(match.group(2)), int(match.group(3) or 0)
        if h_val > 23 or m_val > 59 or s_val > 59:
            return _INVALID_BASE_DATETIME
        if parsed_time is None:
            parsed_time = (h_val, m_val, s_val)
    return parsed_time


def _extract_date_triple(
    date_match: re.Match[str] | None,
    numeric_match: re.Match[str] | None,
    iso_match: re.Match[str] | None,
    current: datetime,
) -> tuple[int, int, int]:
    if date_match:
        year = int(date_match.group(3)) if date_match.group(3) else current.year
        return year, _MONTH_NUMBER_RU[date_match.group(2)], int(date_match.group(1))
    if numeric_match:
        raw_year = int(numeric_match.group(3))
        year = raw_year + 2000 if raw_year < 100 else raw_year
        return year, int(numeric_match.group(2)), int(numeric_match.group(1))
    if iso_match:
        return int(iso_match.group(1)), int(iso_match.group(2)), int(iso_match.group(3))
    return current.year, current.month, current.day


def extract_base_datetime(text: str, zone_fn: Callable[[], tzinfo | None]) -> str:
    """Extract a local ISO wall-time base date/time from Russian text."""
    normalized = text.lower().replace("ё", "е")
    parsed_time = _parse_clock_time(normalized)
    if parsed_time == _INVALID_BASE_DATETIME:
        return _INVALID_BASE_DATETIME
    date_match = _TEXT_DATE_RE.search(normalized)
    numeric_match = _NUMERIC_DATE_RE.search(normalized)
    iso_match = _ISO_DATE_RE.search(normalized)
    if parsed_time is None and not (date_match or numeric_match or iso_match):
        return ""
    env_zone = zone_fn()
    current = (
        datetime.now(env_zone).replace(microsecond=0)
        if env_zone is not None
        else datetime.now().astimezone().replace(microsecond=0)
    )
    year, month, day = _extract_date_triple(date_match, numeric_match, iso_match, current)
    hour, minute, second = parsed_time if isinstance(parsed_time, tuple) else (0, 0, 0)
    try:
        return datetime(year, month, day, hour, minute, second).isoformat()
    except ValueError:
        return _INVALID_BASE_DATETIME


def _is_pure_datetime_request(normalized: str) -> bool:
    words = re.findall(r"[a-zа-я]+", normalized)
    return bool(words) and all(word in _DIRECT_TIME_WORDS for word in words)


def _add_scaled_unit(values: dict[str, Any], unit: str, signed_amount: float) -> None:
    kind = _UNIT_KIND_BY_FORM[unit.lower()]
    if kind in ("week", "day"):
        scaled = signed_amount * (7.0 if kind == "week" else 1.0)
        whole = int(scaled)
        values["days"] += whole
        values["seconds"] += round((scaled - whole) * 86400)
        return
    if kind == "hour":
        whole = int(signed_amount)
        rem_secs = round((signed_amount - whole) * 3600)
        rem_mins = int(rem_secs // 60) if rem_secs >= 0 else -int((-rem_secs) // 60)
        values["hours"] += whole
        values["minutes"] += rem_mins
        values["seconds"] += rem_secs - rem_mins * 60
        return
    if kind == "minute":
        whole = int(signed_amount)
        values["minutes"] += whole
        values["seconds"] += round((signed_amount - whole) * 60)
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
    return 1 if fwd_match else (-1 if bwd_match else None)


def _resolve_match_direction(normalized: str, match: re.Match[str], default_direction: int) -> int:
    suffix = normalized[match.end() :]
    sep_after = _CLAUSE_SEP_RE.search(suffix)
    suffix_clause = suffix[: sep_after.start()] if sep_after is not None else suffix
    dir_after = _first_direction(suffix_clause)
    if dir_after is not None and re.match(r"^\s*(?:назад|впер[её]д|позже|раньше)\b", suffix_clause):
        return dir_after
    prefix = normalized[: match.start()]
    last_sep = None
    for sep in _CLAUSE_SEP_RE.finditer(prefix):
        last_sep = sep.end()
    dir_before = _last_direction(prefix[last_sep:] if last_sep is not None else prefix)
    if dir_before is not None:
        return dir_before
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
    return [p.strip() for p in re.findall(r"(?:[^?!;.]|\.(?=\d))+[?!;.]*", text) if p.strip()]


def _attach_base_datetime(values: dict[str, Any], text: str, zone_fn: Callable[[], tzinfo | None]) -> dict[str, Any]:
    base_datetime = extract_base_datetime(text, zone_fn)
    if base_datetime == _INVALID_BASE_DATETIME:
        return {"error": _INVALID_BASE_DATETIME_ERROR}
    if base_datetime:
        values["base_datetime"] = base_datetime
    return values


def _parse_offset_matches(
    matches: list[re.Match[str]],
    normalized: str,
    text: str,
    default_direction: int,
    zone_fn: Callable[[], tzinfo | None],
) -> dict[str, Any]:
    values: dict[str, Any] = {"days": 0, "hours": 0, "minutes": 0, "seconds": 0}
    for match in matches:
        raw_str = match.group("value")
        raw_value = float(raw_str.replace(",", "."))
        value = raw_value if raw_str.startswith(("+", "-")) else abs(raw_value) * _resolve_match_direction(
            normalized, match, default_direction
        )
        _add_scaled_unit(values, match.group("unit"), value)
    return _attach_base_datetime(values, text, zone_fn)


def parse_datetime_request(
    text: str,
    *,
    zone_fn: Callable[[], tzinfo | None],
    require_pure: bool = True,
) -> dict[str, Any] | None:
    """Parse a Russian date/time or duration-offset query into calculator arguments."""
    normalized = " ".join(text.lower().replace("ё", "е").split())
    if len(normalized) > 240 or _UNSUPPORTED_DURATION_UNIT_RE.search(normalized):
        return None
    if require_pure and (
        not _is_pure_datetime_request(normalized)
        or len([part for part in normalized.split(";") if part.strip()]) > 1
        or len(_split_sentences(normalized)) > 1
    ):
        return None

    matches = list(_TIME_VALUE_RE.finditer(normalized))
    forward = bool(_FORWARD_RE.search(normalized))
    backward = bool(_BACKWARD_RE.search(normalized))
    if matches and (forward or backward or any(m.group("value").startswith(("+", "-")) for m in matches)):
        default_dir = 1 if forward else (-1 if backward else 1)
        return _parse_offset_matches(matches, normalized, text, default_dir, zone_fn)

    bare_offset = _BARE_OFFSET_RE.fullmatch(normalized)
    if bare_offset:
        hours = int(bare_offset.group(1)) * (-1 if bare_offset.group(2) == "назад" else 1)
        return _attach_base_datetime({"days": 0, "hours": hours, "minutes": 0, "seconds": 0}, text, zone_fn)

    if not _has_timezone_or_city(normalized) and any(re.search(p, normalized) for p in _CURRENT_TIME_PATTERNS):
        return {"days": 0, "hours": 0, "minutes": 0, "seconds": 0}
    return None


def _is_time_format_tail(piece: str) -> bool:
    normalized = " ".join(piece.lower().replace("ё", "е").split())
    return (
        _is_pure_datetime_request(normalized)
        and not re.search(r"\d", normalized)
        and not _FORWARD_RE.search(normalized)
        and not _BACKWARD_RE.search(normalized)
    )


def _split_multi_sentence(
    pieces: list[str],
    text: str,
    zone_fn: Callable[[], tzinfo | None],
) -> tuple[dict[str, Any] | None, str]:
    matched_args: list[dict[str, Any]] = []
    remaining: list[str] = []
    previous_was_time = False
    for piece in pieces:
        piece_args = parse_datetime_request(piece, zone_fn=zone_fn, require_pure=True)
        if piece_args is not None:
            matched_args.append(piece_args)
            previous_was_time = True
            continue
        if previous_was_time and _is_time_format_tail(piece):
            continue
        if parse_datetime_request(piece, zone_fn=zone_fn, require_pure=False) is not None:
            return None, text
        remaining.append(piece)
        previous_was_time = False
    if len(matched_args) != 1:
        return None, text
    return matched_args[0], " ".join(remaining).strip()


def split_datetime_request(
    text: str,
    *,
    zone_fn: Callable[[], tzinfo | None],
) -> tuple[dict[str, Any] | None, str]:
    """Separate a single embedded datetime sub-request from a combined prompt."""
    pure_args = parse_datetime_request(text, zone_fn=zone_fn, require_pure=True)
    if pure_args is not None:
        return pure_args, ""
    pieces = _split_sentences(text)
    if len(pieces) > 1:
        return _split_multi_sentence(pieces, text, zone_fn)
    normalized = " ".join(text.lower().replace("ё", "е").split())
    if _has_timezone_or_city(normalized):
        return None, text
    cleaned = text
    for pattern in _CLEANUP_PATTERNS:
        cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^\s*[,;:-]?\s*(?:и\s+)?", "", cleaned).strip()
    if cleaned != text.strip():
        if parse_datetime_request(cleaned, zone_fn=zone_fn, require_pure=False) is not None:
            return None, text
        return {"days": 0, "hours": 0, "minutes": 0, "seconds": 0}, cleaned
    return None, text

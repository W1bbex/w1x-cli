"""DST-aware date, time, and offset calculation tool."""
from __future__ import annotations

import json
import re
from datetime import date, datetime, timedelta, timezone, tzinfo
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .. import config
from .datetime_parser import (
    parse_datetime_request as _parse_datetime_request,
)
from .datetime_parser import (
    split_datetime_request as _split_datetime_request,
)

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


def _format_datetime_ru(dt: datetime) -> str:
    return (
        f"{WEEKDAYS_RU[dt.weekday()]}, {dt.day} {MONTHS_RU[dt.month - 1]} "
        f"{dt.year} года, {dt.strftime('%H:%M:%S')}"
    )


def _format_offset(delta: timedelta) -> str:
    total_seconds = abs(int(delta.total_seconds()))
    days, remainder = divmod(total_seconds, 86400)
    hours, remainder = divmod(remainder, 3600)
    minutes, seconds = divmod(remainder, 60)
    parts = []
    if days:
        parts.append(f"{days} {_plural_ru(days, 'день', 'дня', 'дней')}")
    if hours:
        parts.append(f"{hours} {_plural_ru(hours, 'час', 'часа', 'часов')}")
    if minutes:
        parts.append(f"{minutes} {_plural_ru(minutes, 'минута', 'минуты', 'минут')}")
    if seconds:
        parts.append(f"{seconds} {_plural_ru(seconds, 'секунда', 'секунды', 'секунд')}")
    return " ".join(parts) or "0 секунд"


def _get_configured_zone() -> tzinfo | None:
    tz_name = config.get_configured_timezone()
    if not tz_name:
        return None
    try:
        return ZoneInfo(tz_name)
    except ZoneInfoNotFoundError:
        return None


def _resolve_target_tz(naive_dt: datetime) -> tzinfo | None:
    env_zone = _get_configured_zone()
    return env_zone if env_zone is not None else naive_dt.astimezone().tzinfo


def _parse_offsets(
    days: int,
    hours: int,
    minutes: int,
    seconds: int,
) -> tuple[int, int, int, int] | str:
    raw_items = (days, hours, minutes, seconds)
    if any(isinstance(v, bool) for v in raw_items):
        return "Некорректные параметры смещения времени."
    try:
        d_val, h_val = int(float(days or 0)), int(float(hours or 0))
        m_val, s_val = int(float(minutes or 0)), int(float(seconds or 0))
    except (ValueError, TypeError, OverflowError):
        return "Некорректные параметры смещения времени."
    if abs(d_val) > 365000 or abs(h_val) > 1_000_000 or abs(m_val) > 10_000_000 or abs(s_val) > 600_000_000:
        return "Слишком большое смещение даты или времени."
    return d_val, h_val, m_val, s_val


def _parse_base_moment(base_datetime: str, env_zone: tzinfo | None) -> tuple[datetime, bool] | str:
    if not base_datetime:
        now = (
            datetime.now(env_zone).replace(microsecond=0)
            if env_zone is not None
            else datetime.now().astimezone().replace(microsecond=0)
        )
        return now, True
    try:
        raw_iso = str(base_datetime).strip()
        if raw_iso.endswith(("Z", "z")):
            raw_iso = raw_iso[:-1] + "+00:00"
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw_iso):
            parsed_date = date.fromisoformat(raw_iso)
            naive_base = datetime(parsed_date.year, parsed_date.month, parsed_date.day)
            return naive_base.replace(tzinfo=_resolve_target_tz(naive_base), microsecond=0), True
        parsed_dt = datetime.fromisoformat(raw_iso)
        if parsed_dt.tzinfo is None:
            return parsed_dt.replace(tzinfo=_resolve_target_tz(parsed_dt), microsecond=0), True
        # An explicitly supplied ISO offset stays fixed across arithmetic.
        return parsed_dt.replace(microsecond=0), False
    except (ValueError, OSError):
        return "Неправильная исходная дата. Используй ISO 8601."


def calculate_datetime(
    days: int = 0,
    hours: int = 0,
    minutes: int = 0,
    seconds: int = 0,
    base_datetime: str = "",
) -> str:
    """Compute exact current date/time or apply a time offset."""
    offsets = _parse_offsets(days, hours, minutes, seconds)
    if isinstance(offsets, str):
        return json.dumps({"error": offsets}, ensure_ascii=False)
    d_val, h_val, m_val, s_val = offsets
    env_zone = _get_configured_zone()
    base = _parse_base_moment(base_datetime, env_zone)
    if isinstance(base, str):
        return json.dumps({"error": base}, ensure_ascii=False)
    now, use_dynamic_tz = base
    delta = timedelta(days=d_val, hours=h_val, minutes=m_val, seconds=s_val)
    try:
        if use_dynamic_tz and now.tzinfo is not None:
            result_utc = now.astimezone(timezone.utc) + delta
            result = result_utc.astimezone(env_zone) if env_zone is not None else result_utc.astimezone()
        else:
            result = now + delta
    except (OverflowError, OSError):
        return json.dumps({"error": "Смещение даты слишком велико или не поддерживается ОС."}, ensure_ascii=False)

    offset = result.strftime("%z") if delta != timedelta(0) else now.strftime("%z")
    offset = f"{offset[:3]}:{offset[3:]}" if len(offset) == 5 else offset
    tz_label = config.get_configured_timezone() if env_zone is not None else "локальный часовой пояс системы"
    current_text = _format_datetime_ru(now)
    base_label = "Исходный момент" if base_datetime else "Сейчас"
    if delta == timedelta(0):
        answer = f"{base_label}: {current_text}."
    else:
        direction = "назад" if delta.total_seconds() < 0 else "вперёд"
        answer = f"{base_label}: {current_text}.\n{_format_offset(delta).capitalize()} {direction}: {_format_datetime_ru(result)}."
    return json.dumps(
        {
            "current": now.isoformat(),
            "offset": {"days": d_val, "hours": h_val, "minutes": m_val, "seconds": s_val},
            "result": result.isoformat(),
            "timezone": tz_label,
            "utc_offset": offset,
            "answer": answer,
            "instruction": "Вернуть поле answer дословно без пересчёта.",
        },
        ensure_ascii=False,
    )


def parse_datetime_request(text: str, require_pure: bool = True) -> dict[str, Any] | None:
    """Parse a date/time or offset request from user text."""
    return _parse_datetime_request(text, zone_fn=_get_configured_zone, require_pure=require_pure)


def split_datetime_request(text: str) -> tuple[dict[str, Any] | None, str]:
    """Split a single datetime subquery from a combined prompt."""
    return _split_datetime_request(text, zone_fn=_get_configured_zone)


def datetime_answer(arguments: dict[str, Any]) -> str:
    """Format parsed datetime arguments into a user-facing reply."""
    if "error" in arguments:
        return str(arguments["error"])
    raw_result = calculate_datetime(**arguments)
    try:
        payload = json.loads(raw_result)
    except json.JSONDecodeError:
        return raw_result
    return str(payload.get("answer") or payload.get("error") or raw_result)

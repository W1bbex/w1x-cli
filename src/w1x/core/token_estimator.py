"""Pure token estimation, tool-schema budgeting, and deterministic text truncation."""
from __future__ import annotations

import inspect
import json
import math
import threading
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from typing import Any

from .. import config

TRUNCATION_MARKER = "\n... [сокращено из-за лимита контекста] ...\n"
TOOL_TRUNCATION_MARKER = "\n... [вывод инструмента сокращён из-за лимита контекста] ...\n"
MEMORY_TRUNCATION_MARKER = "... (часть фактов памяти опущена из-за лимита контекста)"

_TOOL_SCHEMA_CACHE_MAX = 128
_TOOL_SCHEMA_CACHE_LOCK = threading.Lock()
_TOOL_SCHEMA_TOKENS_CACHE: OrderedDict[tuple[str, str | None, str], int] = OrderedDict()


def estimate_tokens(text: str) -> int:
    """Estimate token count accounting for Cyrillic and symbol density."""
    if not text:
        return 0
    units = 0.0
    for ch in text:
        if ord(ch) > 127:
            units += 0.65
        elif ch.isalpha() or ch.isspace():
            units += 0.28
        else:
            units += 0.45
    return max(1, math.ceil(units))


def estimate_message_tokens(message: Mapping[str, Any]) -> int:
    """Estimate tokens for one chat message including thinking and tool calls."""
    tokens = 4
    content = message.get("content")
    if isinstance(content, str) and content:
        tokens += estimate_tokens(content)
    thinking = message.get("thinking")
    if isinstance(thinking, str) and thinking:
        tokens += estimate_tokens(thinking)
    tool_calls = message.get("tool_calls")
    if tool_calls:
        tokens += estimate_tokens(json.dumps(tool_calls, ensure_ascii=False, default=str))
    tool_name = message.get("tool_name")
    if isinstance(tool_name, str) and tool_name:
        tokens += estimate_tokens(tool_name)
    return tokens


def _annotation_to_json_type(annotation: Any) -> str:
    if annotation is bool or annotation == "bool":
        return "boolean"
    if annotation is int or annotation == "int":
        return "integer"
    if annotation is float or annotation == "float":
        return "number"
    return "string"


def build_tool_schema_for_estimate(tool_fn: Any) -> dict[str, Any]:
    """Build a lightweight JSON schema for token-budget estimation."""
    doc = inspect.getdoc(tool_fn) or ""
    properties: dict[str, dict[str, str]] = {}
    required: list[str] = []
    if callable(tool_fn):
        try:
            sig = inspect.signature(tool_fn)
            for param_name, param in sig.parameters.items():
                properties[param_name] = {
                    "type": _annotation_to_json_type(param.annotation),
                    "description": "",
                }
                if param.default is inspect.Parameter.empty:
                    required.append(param_name)
        except (TypeError, ValueError) as err:
            config.logger.debug("Could not inspect signature for %r: %s", tool_fn, err)
    return {
        "type": "function",
        "function": {
            "name": getattr(tool_fn, "__name__", str(tool_fn)),
            "description": doc,
            "parameters": {
                "type": "object",
                "required": required,
                "properties": properties,
            },
        },
    }


def tool_schema_tokens(tool_fn: Any) -> int:
    """Return cached token estimate for one tool schema."""
    doc = getattr(tool_fn, "__doc__", None)
    fn_id = getattr(tool_fn, "__qualname__", None) or getattr(tool_fn, "__name__", None) or repr(tool_fn)
    mod_name = getattr(tool_fn, "__module__", "")
    sig_key = ""
    if callable(tool_fn):
        try:
            sig_key = str(inspect.signature(tool_fn))
        except (TypeError, ValueError):
            sig_key = ""
    cache_key = (f"{mod_name}.{fn_id}", doc if isinstance(doc, str) else None, sig_key)
    with _TOOL_SCHEMA_CACHE_LOCK:
        cached = _TOOL_SCHEMA_TOKENS_CACHE.get(cache_key)
        if cached is not None:
            _TOOL_SCHEMA_TOKENS_CACHE.move_to_end(cache_key)
            return cached

    schema_obj = build_tool_schema_for_estimate(tool_fn)
    tokens = estimate_tokens(json.dumps(schema_obj, ensure_ascii=False, default=str))
    with _TOOL_SCHEMA_CACHE_LOCK:
        _TOOL_SCHEMA_TOKENS_CACHE[cache_key] = tokens
        _TOOL_SCHEMA_TOKENS_CACHE.move_to_end(cache_key)
        while len(_TOOL_SCHEMA_TOKENS_CACHE) > _TOOL_SCHEMA_CACHE_MAX:
            _TOOL_SCHEMA_TOKENS_CACHE.popitem(last=False)
    return tokens


def estimate_tools_tokens(tools: Sequence[Any] | None = None) -> int:
    """Estimate combined token budget for tool JSON schemas."""
    if not tools:
        return 0
    return sum(tool_schema_tokens(tool_fn) for tool_fn in tools)


def clear_tool_schema_cache() -> None:
    """Clear the cached tool-schema token counts."""
    with _TOOL_SCHEMA_CACHE_LOCK:
        _TOOL_SCHEMA_TOKENS_CACHE.clear()


def truncate_text_to_token_budget(
    text: str,
    max_tokens: int,
    *,
    marker: str = TRUNCATION_MARKER,
) -> tuple[str, bool]:
    """Deterministically truncate text (head + marker + tail) to fit max_tokens."""
    if not text:
        return "", False
    if max_tokens <= 0:
        return "", True
    if estimate_tokens(text) <= max_tokens:
        return text, False

    marker_tokens = estimate_tokens(marker)
    if max_tokens <= marker_tokens + 4:
        return _truncate_short_to_tokens(text, max_tokens), True

    lo, hi = 0, len(text)
    best = marker.strip()
    while lo <= hi:
        mid = (lo + hi) // 2
        head_len = int(mid * 0.65)
        tail_len = mid - head_len
        head = text[:head_len]
        tail = text[-tail_len:] if tail_len > 0 else ""
        candidate = f"{head}{marker}{tail}"
        if estimate_tokens(candidate) <= max_tokens:
            best = candidate
            lo = mid + 1
        else:
            hi = mid - 1
    return best, True


def _truncate_short_to_tokens(text: str, max_tokens: int) -> str:
    lo, hi = 0, len(text)
    best = ""
    ellipsis = "..."
    use_ellipsis = estimate_tokens(ellipsis) < max_tokens
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = (text[:mid] + ellipsis) if use_ellipsis else text[:mid]
        if estimate_tokens(candidate) <= max_tokens:
            best = candidate
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def truncate_text_to_char_budget(
    text: str,
    max_chars: int,
    *,
    marker: str = TRUNCATION_MARKER,
) -> tuple[str, bool]:
    """Truncate text under a hard character limit while keeping head and tail."""
    if max_chars <= 0:
        return "", bool(text)
    if len(text) <= max_chars:
        return text, False
    if max_chars <= len(marker) + 8:
        if max_chars <= 3:
            return text[:max_chars], True
        return text[: max_chars - 3] + "...", True
    avail = max_chars - len(marker)
    head_len = int(avail * 0.65)
    tail_len = avail - head_len
    tail = text[-tail_len:] if tail_len > 0 else ""
    return f"{text[:head_len]}{marker}{tail}", True

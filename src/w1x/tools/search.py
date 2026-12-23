"""DuckDuckGo web search tool without UI dependencies."""
from __future__ import annotations

import re
import warnings
from collections.abc import Callable, Mapping, Sequence
from urllib.parse import urlparse

from ddgs import DDGS

from .antigravity import redact_secrets

_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")


def _sanitize_search_field(value: object, max_len: int) -> str:
    cleaned = _CTRL_RE.sub(" ", str(value or ""))
    return " ".join(cleaned.split())[:max_len]


def _sanitize_search_url(value: object) -> str:
    raw = _sanitize_search_field(value, 500)
    if not raw:
        return ""
    scheme = urlparse(raw).scheme.lower()
    if scheme not in {"http", "https"}:
        return ""
    return raw


def _collect_search_results(query: str, regions: list[str]) -> tuple[list[Mapping[str, object]], Exception | None]:
    results: list[Mapping[str, object]] = []
    seen_urls: set[str] = set()
    last_error: Exception | None = None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            warnings.simplefilter("ignore", UserWarning)
            with DDGS(timeout=12) as search:
                for region in regions:
                    try:
                        region_results = list(
                            search.text(query, region=region, safesearch="off", max_results=5)
                        )
                    except Exception as exc:
                        last_error = exc
                        continue
                    for item in region_results:
                        if not isinstance(item, Mapping):
                            continue
                        url = _sanitize_search_url(item.get("href") or item.get("url"))
                        if url and url not in seen_urls:
                            seen_urls.add(url)
                            results.append(item)
                        if len(results) >= 3:
                            return results, last_error
    except Exception as exc:
        last_error = exc
    return results, last_error


def perform_web_search(
    query: str,
    *,
    on_results: Callable[[str, Sequence[Mapping[str, object]]], None] | None = None,
) -> str:
    """Search the web via DuckDuckGo and optionally notify a UI renderer."""
    query = str("" if query is None else query).strip()
    if not query:
        return "Ошибка: пустой поисковый запрос."
    has_cyrillic = any("а" <= char.lower() <= "я" or char.lower() == "ё" for char in query)
    regions = ["ru-ru", "us-en"] if has_cyrillic else ["us-en", "ru-ru"]
    results, last_error = _collect_search_results(query, regions)
    if not results:
        if last_error is not None:
            safe_err = redact_secrets(f"{type(last_error).__name__}: {last_error}")
            return f"Ошибка поиска: {safe_err}"
        return "Поиск не вернул результатов."
    if on_results is not None:
        on_results(query, results)
    lines = []
    for index, item in enumerate(results, 1):
        title = _sanitize_search_field(item.get("title") or "Без названия", 200)
        url = _sanitize_search_url(item.get("href") or item.get("url"))
        snippet = _sanitize_search_field(item.get("body"), 300)
        lines.append(f"{index}. {title}\nURL: {url}\n{snippet}")
    return "\n\n".join(lines)


def search_web(query: str) -> str:
    """Search the web for recent information via DuckDuckGo."""
    return perform_web_search(query)

"""DuckDuckGo web search tool without UI dependencies."""
from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping, Sequence

from duckduckgo_search import DDGS


def _collect_search_results(query: str, regions: list[str]) -> tuple[list[Mapping[str, object]], Exception | None]:
    results: list[Mapping[str, object]] = []
    seen_urls: set[str] = set()
    last_error: Exception | None = None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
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
                        url = str(item.get("href") or item.get("url") or "").strip()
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
            return f"Ошибка поиска: {type(last_error).__name__}: {last_error}"
        return "Поиск не вернул результатов."
    if on_results is not None:
        on_results(query, results)
    lines = []
    for index, item in enumerate(results, 1):
        title = str(item.get("title") or "Без названия").strip()
        url = str(item.get("href") or item.get("url") or "").strip()
        snippet = " ".join(str(item.get("body") or "").split())[:300]
        lines.append(f"{index}. {title}\nURL: {url}\n{snippet}")
    return "\n\n".join(lines)


def search_web(query: str) -> str:
    """Search the web for recent information via DuckDuckGo."""
    return perform_web_search(query)

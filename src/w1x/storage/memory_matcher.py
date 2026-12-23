"""Pure Russian stemming, memory query matching, and relevance ranking helpers."""
from __future__ import annotations

import re
from collections.abc import Sequence

from ..types import MemoryFact

_MEMORY_STOPWORDS = {
    "а", "в", "вы", "где", "для", "его", "ее", "и", "как", "какая",
    "какой", "кто", "мне", "мой", "моя", "мое", "моё", "на", "называется",
    "о", "он", "она", "по", "про", "с", "скажи", "ты", "у", "что", "это", "я",
    "ли", "же", "бы", "хоть", "был", "была", "было", "звали", "зовут",
    "пожалуйста", "пж", "плиз", "удали", "забудь", "стереть",
}
_GENERAL_MEMORY_PATTERNS = (
    r"^(?:расскажи\s+|скажи\s+|что\s+(?:ты\s+)?(?:знаешь|помнишь)\s+)?обо?\s+мне[?!.\s]*$",
    r"^(?:что\s+(?:ты\s+)?(?:знаешь|помнишь))\s*(?:обо?\s+мне|про\s+меня|все|всё)?[?!.\s]*$",
    r"^(?:покажи\s+)?(?:всю\s+)?память[?!.\s]*$",
    r"^(?:покажи\s+|выведи\s+|дай\s+)?все\s+(?:мои\s+)?факты(?:\s+обо?\s+мне)?[?!.\s]*$",
    r"^(?:покажи\s+|выведи\s+)?список\s+фактов[?!.\s]*$",
    r"^что\s+в\s+памяти[?!.\s]*$",
)


def stem_word(word: str) -> str:
    """Strip common Russian inflectional endings for recall matching."""
    w = word.casefold()
    if len(w) <= 3:
        return w
    for suffix in (
        "ами", "ями", "ого", "его", "ому", "ему", "ыми", "ими", "ах", "ях",
        "ов", "ев", "ей", "ом", "ем", "ам", "ям", "ой", "ий", "ый",
        "ая", "яя", "ое", "ее", "ые", "ие", "ут", "ют", "ат", "ят", "ил",
        "ила", "или", "ит", "ет", "у", "ю", "а", "я", "е", "ы", "и", "о",
    ):
        if w.endswith(suffix) and len(w) - len(suffix) >= 3:
            return w[: -len(suffix)]
    return w


def memory_words(text: str) -> set[str]:
    """Tokenize and stem a text fragment while removing stopwords."""
    words: set[str] = set()
    normalized = ("" if text is None else str(text)).replace("-", " ")
    for raw in re.findall(r"[a-zа-яё_]{2,}|\d+", normalized.casefold()):
        if raw not in _MEMORY_STOPWORDS:
            stem = stem_word(raw)
            if stem:
                words.add(stem)
    return words


def is_general_query(query: str) -> bool:
    """Return True if the query asks for all/recent memory facts."""
    q = ("" if query is None else str(query)).casefold().strip()
    if not q:
        return True
    return any(re.search(pat, q) for pat in _GENERAL_MEMORY_PATTERNS)


def word_matches_fact(qw: str, fact_words: set[str]) -> bool:
    """Check exact or prefix match between a query stem and fact stems."""
    if qw in fact_words:
        return True
    if len(qw) < 4:
        return False
    return any(fw.startswith(qw) or (len(fw) >= 4 and qw.startswith(fw)) for fw in fact_words)


def rank_facts(
    facts: Sequence[MemoryFact],
    safe_query: str,
    *,
    general_limit: int,
    ranked_limit: int,
) -> list[str]:
    """Rank stored memory facts by relevance to safe_query."""
    if not facts:
        return []
    if is_general_query(safe_query):
        return [item["fact"] for item in facts[-general_limit:]]
    query_words = memory_words(safe_query)
    ranked = []
    for index, item in enumerate(facts):
        fact_words = memory_words(item["fact"])
        overlap = sum(1 for qw in query_words if word_matches_fact(qw, fact_words))
        if overlap:
            ranked.append((overlap, index, item["fact"]))
    if not ranked:
        return []
    ranked.sort(reverse=True)
    return [fact for _, _, fact in ranked[:ranked_limit]]


def forget_match_kind(
    query_words: set[str],
    item: MemoryFact,
    raw_query_id: str,
) -> tuple[bool, bool]:
    """Return (matched, matched_by_id) for a fact candidate."""
    item_id = str(item.get("id") or "").strip().casefold()
    if raw_query_id and item_id and raw_query_id == item_id:
        return True, True
    if not query_words:
        return False, False
    return query_words.issubset(memory_words(item["fact"])), False


def forget_matches_fact(
    query_words: set[str],
    item: MemoryFact,
    raw_query_id: str,
) -> bool:
    """Return True when a fact matches an explicit ID or contains all query stems."""
    matched, _ = forget_match_kind(query_words, item, raw_query_id)
    return matched

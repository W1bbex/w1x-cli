"""Долговременная память фактов W1x."""
import json
import logging
import re
import secrets
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from . import config
from .context_budget import _trim_memory_block
from .types import ChatMessage, MemoryFact


@dataclass(frozen=True)
class MemoryLimits:
    """Централизованные лимиты хранения и включения постоянной памяти в контекст."""

    max_stored_facts: int = 200
    max_fact_chars: int = 500
    prompt_max_facts: int = 30
    recall_general_limit: int = 20
    recall_ranked_limit: int = 8
    default_prompt_token_budget: int = 1200


DEFAULT_MEMORY_LIMITS = MemoryLimits()

_MEMORY_LOCK = threading.Lock()
_FACTS_LOCK_DEPTH = threading.local()
logger = logging.getLogger("w1x")
_acquire_with_deadline = config._acquire_with_deadline


@contextmanager
def _facts_file_lock(facts_path: Path | None, timeout_seconds: float = 5.0) -> Iterator[None]:
    """Взять межпроцессную блокировку на lock-файле рядом с memory-facts.json (с поддержкой реентерабельности)."""
    depth = getattr(_FACTS_LOCK_DEPTH, "depth", 0)
    if depth > 0:
        yield
        return
    with config.file_lock(facts_path, timeout_seconds, acquire_fn=_acquire_with_deadline):
        _FACTS_LOCK_DEPTH.depth = 1
        try:
            yield
        finally:
            _FACTS_LOCK_DEPTH.depth = 0


def _get_facts_path() -> Path | None:
    return getattr(config, "FACTS_PATH", None)


_MEMORY_STOPWORDS = {
    "а", "в", "вы", "где", "для", "его", "ее", "и", "как", "какая",
    "какой", "кто", "мне", "мой", "моя", "мое", "моё", "на", "называется",
    "о", "он", "она", "по", "про", "с", "скажи", "ты", "у", "что", "это", "я",
    "ли", "же", "бы", "хоть", "был", "была", "было", "звали", "зовут",
    "пожалуйста", "пж", "плиз", "удали", "забудь", "стереть",
}

_GENERAL_MEMORY_PATTERNS = (
    r"обо?\s+мне",
    r"(?:что\s+(?:ты\s+)?(?:знаешь|помнишь))\s*(?:обо?\s+мне|все|всё)?[?!.]*$",
    r"покажи\s+память",
    r"все\s+факты",
    r"список\s+фактов",
    r"что\s+в\s+памяти",
)


def _read_facts_raw(facts_p: Path) -> tuple[list[MemoryFact] | None, bool, bool]:
    """Прочитать facts.json: вернуть (facts_or_None, is_corrupted_json_or_schema, is_oserror)."""
    if not facts_p.exists():
        return [], False, False
    payload = json.loads(facts_p.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        return None, True, False
    valid_items: list[MemoryFact] = []
    for item in payload:
        if (
            isinstance(item, dict)
            and isinstance(item.get("fact"), str)
            and item["fact"].strip()
        ):
            valid_items.append(item)  # type: ignore[arg-type]
        else:
            return None, True, False
    return valid_items, False, False


def load_facts_with_status() -> tuple[list[MemoryFact], bool]:
    """Загрузить отдельную постоянную память фактов с double-check под lock перед карантином."""
    facts_p = _get_facts_path()
    if not facts_p:
        return [], True
    try:
        facts, corrupted, _ = _read_facts_raw(facts_p)
        if not corrupted and facts is not None:
            return facts, True
    except (ValueError, UnicodeDecodeError, TypeError):
        corrupted = True
    except OSError as exc:
        logger.warning("Failed to read memory facts %s: %s", facts_p, exc)
        return [], False

    if corrupted:
        try:
            with _facts_file_lock(facts_p):
                try:
                    facts2, corrupted2, _ = _read_facts_raw(facts_p)
                    if not corrupted2 and facts2 is not None:
                        return facts2, True
                except (ValueError, UnicodeDecodeError, TypeError):
                    pass
                except OSError as exc:
                    logger.warning("Failed to re-read memory facts %s under lock: %s", facts_p, exc)
                    return [], False
                quarantined = config.quarantine_corrupted_file(facts_p)
                return [], quarantined
        except (OSError, TimeoutError) as exc:
            logger.warning("Failed to lock memory facts %s before quarantine: %s", facts_p, exc)
            return [], False
    return [], False


def load_facts() -> list[MemoryFact]:
    """Загрузить отдельную постоянную память фактов."""
    facts, _ = load_facts_with_status()
    return facts


def save_facts(facts: Sequence[MemoryFact]) -> bool:
    facts_p = _get_facts_path()
    if not facts_p:
        return False
    try:
        config.atomic_write_text(
            facts_p,
            json.dumps(facts, ensure_ascii=False, indent=2),
        )
        return True
    except OSError as exc:
        logger.warning("Failed to save memory facts %s: %s", facts_p, exc)
        return False


def remember_fact(fact: str, *, limits: MemoryLimits = DEFAULT_MEMORY_LIMITS) -> str:
    """Запомнить пользовательский факт между диалогами.

    Args:
        fact: Короткий факт, который пользователь явно попросил запомнить.

    Returns:
        Подтверждение сохранения факта.
    """
    fact = " ".join(str("" if fact is None else fact).split()).strip(" .")
    if not fact:
        return "Ошибка: нечего запоминать."
    if len(fact) > limits.max_fact_chars:
        return f"Ошибка: один факт не должен быть длиннее {limits.max_fact_chars} символов."

    with _MEMORY_LOCK:
        try:
            with _facts_file_lock(_get_facts_path()):
                facts, ok = load_facts_with_status()
                if not ok:
                    return "Ошибка: не удалось прочитать существующую память (файл заблокирован)."
                normalized = fact.casefold()
                for item in facts:
                    if item["fact"].casefold() == normalized:
                        return f"Уже помню: {item['fact']}."
                facts.append(
                    {
                        "id": secrets.token_hex(4),
                        "fact": fact,
                        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                    }
                )
                if not save_facts(facts[-limits.max_stored_facts:]):
                    return "Ошибка: не удалось сохранить память."
        except (OSError, TimeoutError) as exc:
            logger.warning("Failed to lock memory facts for remember_fact: %s", exc)
            return "Ошибка: файл памяти временно занят другим процессом."
    return f"Запомнил: {fact}."


def _stem_word(word: str) -> str:
    """Удалить падежные окончания для точного поиска в русском языке."""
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
            return w[:-len(suffix)]
    return w


def _memory_words(text: str) -> set[str]:
    words = set()
    safe_text = "" if text is None else str(text)
    normalized = safe_text.replace("-", " ")
    for raw in re.findall(r"[a-zа-яё_]{2,}|\d+", normalized.casefold()):
        if raw not in _MEMORY_STOPWORDS:
            stem = _stem_word(raw)
            if stem:
                words.add(stem)
    return words


def _is_general_query(query: str) -> bool:
    q = ("" if query is None else str(query)).casefold().strip()
    if not q:
        return True
    return any(re.search(pat, q) for pat in _GENERAL_MEMORY_PATTERNS)


def _word_matches_fact(qw: str, fact_words: set[str]) -> bool:
    if qw in fact_words:
        return True
    if len(qw) < 4:
        return False
    return any(
        fw.startswith(qw) or (len(fw) >= 4 and qw.startswith(fw))
        for fw in fact_words
    )


def _rank_facts(
    facts: Sequence[MemoryFact],
    safe_query: str,
    *,
    limits: MemoryLimits = DEFAULT_MEMORY_LIMITS,
) -> list[str]:
    """Ранжировать факты по релевантности запросу."""
    if not facts:
        return []
    if _is_general_query(safe_query):
        return [item["fact"] for item in facts[-limits.recall_general_limit:]]

    query_words = _memory_words(safe_query)
    ranked = []
    for index, item in enumerate(facts):
        fact_words = _memory_words(item["fact"])
        overlap = sum(1 for qw in query_words if _word_matches_fact(qw, fact_words))
        if overlap:
            ranked.append((overlap, index, item["fact"]))

    if not ranked:
        return []

    ranked.sort(reverse=True)
    return [fact for _, _, fact in ranked[: limits.recall_ranked_limit]]


def recall_facts(query: str = "") -> str:
    """Найти факты в постоянной памяти W1x (хранится до 200 фактов).

    Args:
        query: Что именно нужно вспомнить. При пустом или общем запросе
            возвращает до 20 последних фактов; при уточняющем запросе —
            до 8 наиболее релевантных.

    Returns:
        Найденные факты или сообщение, что совпадений нет.
    """
    safe_query = "" if query is None else str(query)
    facts, ok = load_facts_with_status()
    if not ok:
        return "Ошибка: не удалось прочитать файл постоянной памяти с диска."
    if not facts:
        return "Постоянная память фактов пуста."

    matched = _rank_facts(facts, safe_query)
    if not matched:
        return "В постоянной памяти нет подходящего факта."

    return "Факты из постоянной памяти:\n" + "\n".join(
        f"- {fact}" for fact in matched
    )


def _forget_matches_fact(
    query_words: set[str],
    item: MemoryFact,
    raw_query_id: str,
) -> bool:
    """Проверить точное совпадение факта по ID или по всем нормализованным словам/числам запроса."""
    item_id = str(item.get("id") or "").strip().casefold()
    if raw_query_id and item_id and raw_query_id == item_id:
        return True
    if not query_words:
        return False
    fact_words = _memory_words(item["fact"])
    return query_words.issubset(fact_words)


def forget_facts(query: str) -> str:
    """Удалить подходящие факты из постоянной памяти (точное совпадение или ID)."""
    raw_clean = ("" if query is None else str(query)).strip()
    if raw_clean.startswith("#"):
        raw_clean = raw_clean[1:].strip()
    if raw_clean.casefold().startswith("id:"):
        raw_clean = raw_clean[3:].strip()
    raw_query_id = raw_clean.casefold() if re.fullmatch(r"[0-9a-f]{4,16}", raw_clean, re.IGNORECASE) else ""
    query_words = _memory_words(raw_clean)
    if not query_words and not raw_query_id:
        return "Ошибка: уточни, какой факт забыть."
    with _MEMORY_LOCK:
        try:
            with _facts_file_lock(_get_facts_path()):
                facts, ok = load_facts_with_status()
                if not ok:
                    return "Ошибка: не удалось прочитать память (файл заблокирован)."
                matched_indices: list[int] = [
                    idx
                    for idx, item in enumerate(facts)
                    if _forget_matches_fact(query_words, item, raw_query_id)
                ]
                if not matched_indices:
                    return "Подходящий факт в памяти не найден."
                if len(matched_indices) > 1 and not raw_query_id:
                    lines = [
                        f"- [{facts[idx].get('id') or idx}] {facts[idx]['fact']}"
                        for idx in matched_indices[:10]
                    ]
                    if len(matched_indices) > 10:
                        lines.append(f"... и ещё {len(matched_indices) - 10}")
                    return (
                        f"Найдено несколько подходящих фактов ({len(matched_indices)}). "
                        "Уточни фразу или удали конкретный факт командой /forget <id>:\n"
                        + "\n".join(lines)
                    )
                matched_set = set(matched_indices)
                removed = [facts[idx]["fact"] for idx in matched_indices]
                kept = [item for idx, item in enumerate(facts) if idx not in matched_set]
                if not save_facts(kept):
                    return "Ошибка: не удалось обновить память."
        except (OSError, TimeoutError) as exc:
            logger.warning("Failed to lock memory facts for forget_facts: %s", exc)
            return "Ошибка: файл памяти временно занят другим процессом."
    return "Забыл: " + "; ".join(removed) + "."


def memory(action: str, text: str = "") -> str:
    """Управление постоянной памятью фактов О ПОЛЬЗОВАТЕЛЕ (имя, питомцы, предпочтения).
    НЕ вызывай этот инструмент для общих вопросов о мире, географии, физике, истории или воде в море.

    Args:
        action: remember — сохранить факт о пользователе, recall — вспомнить факт о пользователе, forget — забыть факт.
        text: Личный факт о пользователе (для remember) или слова поиска (для recall/forget).

    Returns:
        Результат операции с постоянной памятью пользователя.
    """
    normalized_action = ("" if action is None else str(action)).strip().casefold()
    safe_text = "" if text is None else str(text)
    if normalized_action == "remember":
        return remember_fact(safe_text)
    if normalized_action == "recall":
        return recall_facts(safe_text)
    if normalized_action == "forget":
        return forget_facts(safe_text)
    return "Ошибка: action должен быть remember, recall или forget."


def relevant_memory_block(
    query: str = "",
    *,
    max_tokens: int | None = None,
    limits: MemoryLimits = DEFAULT_MEMORY_LIMITS,
) -> str:
    """Сформировать блок постоянной памяти с едиными лимитами и учётом токенного бюджета."""
    facts = load_facts()
    if not facts:
        return ""
    if len(facts) <= limits.prompt_max_facts:
        candidates = [item["fact"] for item in facts]
    else:
        safe_query = "" if query is None else str(query)
        selected = _rank_facts(facts, safe_query, limits=limits)
        seen = set(selected)
        if len(selected) < limits.prompt_max_facts:
            recent_tail = [
                item["fact"]
                for item in reversed(facts)
                if item["fact"] not in seen
            ][: limits.prompt_max_facts - len(selected)]
            selected.extend(reversed(recent_tail))
        candidates = selected[: limits.prompt_max_facts]
    raw_block = "Факты из постоянной памяти о пользователе:\n" + "\n".join(
        f"- {fact}" for fact in candidates
    )
    token_budget = (
        limits.default_prompt_token_budget if max_tokens is None else max_tokens
    )
    return _trim_memory_block(raw_block, token_budget)


def _clean_extracted_memory_payload(raw_text: str, extracted: str) -> str:
    if raw_text.rstrip().endswith("?"):
        return ""
    cleaned = extracted.strip(" \t\r\n:,-—.!?")
    if not cleaned or not re.search(r"[0-9a-zа-яё]", cleaned, re.IGNORECASE):
        return ""
    return cleaned


def extract_remember_request(text: str) -> str:
    match = re.match(
        r"^\s*(?:запомни|запиши\s+в\s+память|сохрани\s+в\s+память)"
        r"\b(?:\s*[:,\-—]\s*|\s+)(.+?)\s*$",
        text,
        re.IGNORECASE | re.DOTALL,
    )
    if not match:
        return ""
    return _clean_extracted_memory_payload(text, match.group(1))


def extract_forget_request(text: str) -> str:
    match = re.match(
        r"^\s*(?:забудь|удали\s+из\s+памяти)"
        r"\b(?:\s*[:,\-—]\s*|\s+)(.+?)\s*$",
        text,
        re.IGNORECASE | re.DOTALL,
    )
    if not match:
        return ""
    return _clean_extracted_memory_payload(text, match.group(1))


def looks_like_memory_question(text: str) -> bool:
    normalized = " ".join(text.casefold().split())
    return bool(
        re.search(r"\b(?:обо?\s+мне|про\s+меня|в\s+(?:постоянной\s+|своей\s+)?памяти|мои\s+факты)\b", normalized)
        or re.search(r"\b(?:помнишь|вспомни)\b[^.?!]*(?:\b(?:мой|моя|мо[её]|мои|моих|меня|обо?\s+мне|как\s+меня)\b)", normalized)
        or re.search(r"\b(?:ты|вы)\s+помни(?:шь|те)\b[?!.]*$", normalized)
        or re.search(r"\bкак\s+(?:зовут|называется)\s+(?:мой|моя|мо[её]|меня)\b", normalized)
        or re.search(r"\bчто\s+ты\s+(?:знаешь|помнишь|запомнил)\b[?!.]*$", normalized)
    )


def is_memory_migrated() -> bool:
    cfg, ok = config.load_user_config_with_status()
    if not ok:
        return True
    return bool(cfg.get("memory_migrated", False))


def set_memory_migrated() -> bool:
    """Безопасно отметить факт миграции памяти в config.json под файловой блокировкой."""
    return config.update_user_config({"memory_migrated": True})


def migrate_explicit_memory(
    messages: Sequence[ChatMessage],
    *,
    limits: MemoryLimits = DEFAULT_MEMORY_LIMITS,
) -> int:
    """Один раз подобрать старые фразы «запомни» из сохранённого диалога с учётом последующих «забудь»."""
    with _MEMORY_LOCK:
        try:
            with _facts_file_lock(_get_facts_path()):
                if is_memory_migrated():
                    return 0
                facts, ok = load_facts_with_status()
                if not ok:
                    return 0
                existing = {item["fact"].casefold() for item in facts}
                pending_facts: list[MemoryFact] = []
                for message in messages:
                    if message.get("role") != "user":
                        continue
                    content = message.get("content", "") or ""
                    forget_query = extract_forget_request(content)
                    if not forget_query:
                        stripped = content.lstrip()
                        if stripped.casefold().startswith("/forget "):
                            forget_query = stripped[8:].strip()
                    if forget_query:
                        q_words = _memory_words(forget_query)
                        if q_words and pending_facts:
                            pending_facts = [
                                item
                                for item in pending_facts
                                if not q_words.issubset(_memory_words(item["fact"]))
                            ]
                        continue

                    fact = extract_remember_request(content)
                    cleaned = " ".join(fact.split()).strip(" .")
                    if not cleaned or len(cleaned) > limits.max_fact_chars:
                        continue
                    normalized = cleaned.casefold()
                    if normalized in existing or any(
                        item["fact"].casefold() == normalized for item in pending_facts
                    ):
                        continue
                    pending_facts.append(
                        {
                            "id": secrets.token_hex(4),
                            "fact": cleaned,
                            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                        }
                    )
                if pending_facts:
                    facts.extend(pending_facts)
                    if not save_facts(facts[-limits.max_stored_facts:]):
                        return 0
                if not set_memory_migrated():
                    logger.warning("Failed to persist memory_migrated flag in config.json")
                return len(pending_facts)
        except (OSError, TimeoutError) as exc:
            logger.warning("Failed to lock memory facts for migrate_explicit_memory: %s", exc)
            return 0

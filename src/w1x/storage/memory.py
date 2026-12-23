"""Persistent user facts memory store for W1x."""
from __future__ import annotations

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

from .. import config
from ..types import ChatMessage, MemoryFact
from .memory_matcher import (
    forget_match_kind as _forget_match_kind,
)
from .memory_matcher import (
    memory_words as _memory_words,
)
from .memory_matcher import (
    rank_facts as _rank_facts_impl,
)


@dataclass(frozen=True, slots=True)
class MemoryLimits:
    """Centralized limits for storing and injecting persistent memory."""

    max_stored_facts: int = 200
    max_fact_chars: int = 500
    prompt_max_facts: int = 30
    recall_general_limit: int = 20
    recall_ranked_limit: int = 8
    default_prompt_token_budget: int = 1200


DEFAULT_MEMORY_LIMITS = MemoryLimits()

_MEMORY_LOCK = threading.Lock()
_FACTS_LOCK_PATHS = threading.local()
logger = logging.getLogger("w1x")
acquire_with_deadline = config.acquire_with_deadline


@contextmanager
def _facts_file_lock(facts_path: Path | None, timeout_seconds: float = 5.0) -> Iterator[None]:
    """Acquire a reentrant inter-process lock adjacent to memory-facts.json."""
    lock_key: Path | None = None
    if isinstance(facts_path, Path):
        try:
            lock_key = facts_path.resolve(strict=False)
        except OSError:
            lock_key = facts_path
    held_paths: set[Path | None] = getattr(_FACTS_LOCK_PATHS, "paths", None) or set()
    if lock_key in held_paths:
        yield
        return
    with config.file_lock(facts_path, timeout_seconds, acquire_fn=acquire_with_deadline):
        updated = set(held_paths)
        updated.add(lock_key)
        _FACTS_LOCK_PATHS.paths = updated
        try:
            yield
        finally:
            _FACTS_LOCK_PATHS.paths = held_paths


def _get_facts_path() -> Path | None:
    return getattr(config, "FACTS_PATH", None)


def _read_facts_raw(facts_p: Path) -> tuple[list[MemoryFact] | None, bool]:
    """Read facts.json and return (facts_or_None, is_corrupted)."""
    if not facts_p.exists():
        return [], False
    payload = json.loads(facts_p.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        return None, True
    valid_items: list[MemoryFact] = []
    for item in payload:
        if (
            isinstance(item, dict)
            and isinstance(item.get("fact"), str)
            and item["fact"].strip()
        ):
            valid_items.append(item)  # type: ignore[arg-type]
        else:
            return None, True
    return valid_items, False


def load_facts_with_status() -> tuple[list[MemoryFact], bool]:
    """Load persistent facts with locked double-check before quarantine."""
    facts_p = _get_facts_path()
    if not facts_p:
        return [], False
    try:
        facts, corrupted = _read_facts_raw(facts_p)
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
                    facts2, corrupted2 = _read_facts_raw(facts_p)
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
    """Load persistent user facts from disk."""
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
    """Save a persistent fact about the user across conversations."""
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


def _rank_facts(
    facts: Sequence[MemoryFact],
    safe_query: str,
    *,
    limits: MemoryLimits = DEFAULT_MEMORY_LIMITS,
) -> list[str]:
    """Rank facts by relevance to the query."""
    return _rank_facts_impl(
        facts,
        safe_query,
        general_limit=limits.recall_general_limit,
        ranked_limit=limits.recall_ranked_limit,
    )


def recall_facts(query: str = "") -> str:
    """Search persistent W1x memory facts (stores up to 200 facts)."""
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


def _resolve_forget_indices(
    facts: Sequence[MemoryFact],
    query_words: set[str],
    raw_query_id: str,
    *,
    has_id_prefix: bool,
) -> list[int]:
    id_matches: list[int] = []
    text_matches: list[int] = []
    for idx, item in enumerate(facts):
        matched, matched_by_id = _forget_match_kind(query_words, item, raw_query_id)
        if matched_by_id:
            id_matches.append(idx)
        elif matched and not has_id_prefix:
            text_matches.append(idx)
    return id_matches if id_matches else text_matches


def forget_facts(query: str) -> str:
    """Delete matching facts from persistent memory by ID or query."""
    raw_clean = ("" if query is None else str(query)).strip()
    has_id_prefix = False
    if raw_clean.startswith("#"):
        raw_clean = raw_clean[1:].strip()
        has_id_prefix = True
    if raw_clean.casefold().startswith("id:"):
        raw_clean = raw_clean[3:].strip()
        has_id_prefix = True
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
                matched_indices = _resolve_forget_indices(
                    facts, query_words, raw_query_id, has_id_prefix=has_id_prefix
                )
                if not matched_indices:
                    return "Подходящий факт в памяти не найден."
                if len(matched_indices) > 1:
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
    """Manage persistent facts about the user (name, pets, preferences)."""
    normalized_action = ("" if action is None else str(action)).strip().casefold()
    safe_text = "" if text is None else str(text)
    if normalized_action == "remember":
        return remember_fact(safe_text)
    if normalized_action == "recall":
        return recall_facts(safe_text)
    if normalized_action == "forget":
        return forget_facts(safe_text)
    return "Ошибка: action должен быть remember, recall или forget."


def format_relevant_memory_block(
    query: str = "",
    *,
    limits: MemoryLimits = DEFAULT_MEMORY_LIMITS,
) -> str:
    """Build an untrimmed memory context block honoring item limits."""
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
    return "Факты из постоянной памяти о пользователе:\n" + "\n".join(
        f"- {fact}" for fact in candidates
    )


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
    """Safely mark memory migration complete in config.json under lock."""
    return config.update_user_config({"memory_migrated": True})


def _extract_migration_forget_query(content: str) -> str:
    forget_query = extract_forget_request(content)
    if forget_query:
        return forget_query
    stripped = content.lstrip()
    if stripped.casefold().startswith("/forget "):
        return stripped[8:].strip()
    return ""


def _collect_pending_migrations(
    messages: Sequence[ChatMessage],
    existing: set[str],
    limits: MemoryLimits,
) -> list[MemoryFact]:
    pending_facts: list[MemoryFact] = []
    for message in messages:
        if message.get("role") != "user":
            continue
        content = message.get("content", "") or ""
        forget_query = _extract_migration_forget_query(content)
        if forget_query:
            q_words = _memory_words(forget_query)
            if q_words and pending_facts:
                pending_facts = [
                    item
                    for item in pending_facts
                    if not q_words.issubset(_memory_words(item["fact"]))
                ]
            continue

        cleaned = " ".join(extract_remember_request(content).split()).strip(" .")
        if not cleaned or len(cleaned) > limits.max_fact_chars:
            continue
        normalized = cleaned.casefold()
        if normalized in existing or any(item["fact"].casefold() == normalized for item in pending_facts):
            continue
        pending_facts.append(
            {
                "id": secrets.token_hex(4),
                "fact": cleaned,
                "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            }
        )
    return pending_facts


def migrate_explicit_memory(
    messages: Sequence[ChatMessage],
    *,
    limits: MemoryLimits = DEFAULT_MEMORY_LIMITS,
) -> int:
    """One-time migration of legacy remember/forget phrases from chat history."""
    with _MEMORY_LOCK:
        try:
            with _facts_file_lock(_get_facts_path()):
                if is_memory_migrated():
                    return 0
                facts, ok = load_facts_with_status()
                if not ok:
                    return 0
                existing = {item["fact"].casefold() for item in facts}
                pending_facts = _collect_pending_migrations(messages, existing, limits)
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

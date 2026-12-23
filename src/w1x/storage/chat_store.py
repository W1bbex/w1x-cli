"""Conversation history persistence and restoration for W1x."""
from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from .. import config
from ..types import ChatMessage


@dataclass(frozen=True, slots=True)
class SaveChatResult:
    """Structured result of persisting the active chat session."""

    saved: bool
    active_path: Path
    conflict_path: Path | None = None


def _revision_from_raw(raw: str, parsed: object | None = None) -> str:
    if isinstance(parsed, dict):
        rev = parsed.get("revision")
        if isinstance(rev, str) and rev:
            return rev
    return f"sha256:{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:16]}"


def _read_chat_revision(path: Path) -> str:
    try:
        if not path.exists():
            return ""
        raw = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return "unreadable"
    try:
        parsed = json.loads(raw)
    except (ValueError, TypeError):
        parsed = None
    return _revision_from_raw(raw, parsed)

_WINDOWS_RESERVED_STEMS = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)
_INVALID_FILENAME_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def _resolve_safe_chat_filename(requested_name: str) -> str | None:
    """Validate and normalize the exported Markdown chat filename."""
    if not requested_name or requested_name.strip() in {"", "."}:
        return None

    raw_leaf = requested_name.replace("\\", "/").rsplit("/", 1)[-1].strip()
    if raw_leaf.strip(" .") == "":
        raise ValueError("Некорректное имя файла для экспорта.")

    if _INVALID_FILENAME_CHARS_RE.search(raw_leaf):
        raise ValueError("Имя файла содержит недопустимые символы.")

    cleaned = raw_leaf.rstrip(" .")
    if not cleaned:
        raise ValueError("Некорректное имя файла для экспорта.")

    if not cleaned.lower().endswith(".md"):
        cleaned += ".md"
    else:
        stem = cleaned[:-3].rstrip(" .")
        if not stem:
            raise ValueError("Некорректное имя файла для экспорта.")
        cleaned = f"{stem}.md"

    base_stem = cleaned.split(".", 1)[0].strip()
    if base_stem.upper() in _WINDOWS_RESERVED_STEMS:
        raise ValueError(f"Зарезервированное имя файла Windows: {base_stem}")
    return cleaned


def new_context(system_prompt: str) -> list[ChatMessage]:
    """Create a fresh conversation context with the system prompt."""
    return [{"role": "system", "content": system_prompt}]


def _format_chat_markdown(messages: Sequence[ChatMessage]) -> str:
    lines = ["# Ollama chat", ""]
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        if role == "system":
            continue
        if role == "user":
            title = "Вы"
        elif role == "tool":
            title = "Инструмент"
        else:
            title = "Ассистент"
        raw_content = message.get("content")
        lines.extend([f"## {title}", "", "" if raw_content is None else str(raw_content), ""])
    return "\n".join(lines)


def save_chat(messages: Sequence[ChatMessage], requested_name: str = "") -> Path:
    """Atomically export conversation history to a safe Markdown file."""
    config.CHAT_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = _resolve_safe_chat_filename(requested_name)
    base_dir = config.CHAT_DIR.resolve()
    stem = datetime.now().strftime("chat-%Y-%m-%d-%H%M%S") if safe_name is None else ""

    def resolve_target(name: str) -> Path:
        target = (base_dir / name).resolve()
        if not target.is_relative_to(base_dir):
            raise ValueError("Invalid chat export path.")
        return target

    content = _format_chat_markdown(messages)
    with config.file_lock(base_dir / ".chat-export"):
        if safe_name is not None:
            path = resolve_target(safe_name)
            config.atomic_write_text(path, content)
            return path
        for idx in range(1, 1000):
            name = f"{stem}.md" if idx == 1 else f"{stem}-{idx}.md"
            path = resolve_target(name)
            if not path.exists():
                config.atomic_write_text(path, content)
                return path
        raise FileExistsError("No available name for automatic chat export.")


class ChatSessionStore:
    """Isolated state and revision tracker for one logical chat session."""

    def __init__(self, primary_path: Path | None = None) -> None:
        self._primary_path = primary_path
        self._tracked_primary_path: Path | None = None
        self._active_chat_target: Path | None = None
        self._expected_chat_revision: str | None = None
        self._session_id: str = ""
        self._last_conflict_path: Path | None = None
        self._conflict_notified: bool = False

    def _primary(self) -> Path:
        return self._primary_path if self._primary_path is not None else config.CURRENT_CHAT_PATH

    def reset(self) -> None:
        """Reset tracked session file revision state."""
        self._tracked_primary_path = None
        self._active_chat_target = None
        self._expected_chat_revision = None
        self._session_id = ""
        self._last_conflict_path = None
        self._conflict_notified = False

    def consume_conflict_notice(self) -> Path | None:
        """Pop the forked conflict file path once for user notification."""
        if self._last_conflict_path is not None and not self._conflict_notified:
            self._conflict_notified = True
            return self._last_conflict_path
        return None

    def get_active_chat_path(self) -> Path:
        """Return the actual file path used to persist this session."""
        primary_path = self._primary()
        if (
            self._active_chat_target is not None
            and (self._tracked_primary_path is None or self._tracked_primary_path == primary_path)
            and self._active_chat_target.parent == primary_path.parent
        ):
            return self._active_chat_target
        return primary_path

    def _ensure_session_id(self) -> str:
        if not self._session_id:
            self._session_id = f"{os.getpid()}-{secrets.token_hex(4)}"
        return self._session_id

    @staticmethod
    def _filter_saved_messages(
        messages: Sequence[ChatMessage],
    ) -> tuple[list[ChatMessage], bool]:
        saved: list[ChatMessage] = []
        partial_invalid = False
        for message in messages:
            if not isinstance(message, dict):
                partial_invalid = True
                continue
            role = message.get("role")
            content = message.get("content")
            if role in {"user", "assistant"} and isinstance(content, str):
                item: ChatMessage = {"role": role, "content": content}
                if role == "user":
                    allow_agy = message.get("allow_antigravity")
                    if allow_agy is False or allow_agy is True:
                        item["allow_antigravity"] = allow_agy
                saved.append(item)
            else:
                partial_invalid = True
        return saved, partial_invalid

    def _write_fork(
        self,
        primary_path: Path,
        sid: str,
        payload: str,
        new_revision: str,
        *,
        consume_notice: bool,
        reason: str,
    ) -> SaveChatResult:
        fork_path = primary_path.with_name(f"chat-session-{sid}.json")
        try:
            config.atomic_write_text(fork_path, payload)
            self._active_chat_target = fork_path
            self._expected_chat_revision = new_revision
            self._last_conflict_path = fork_path
            self._conflict_notified = consume_notice
            config.logger.warning("Chat history %s; saved session to %s", reason, fork_path)
            return SaveChatResult(saved=True, active_path=fork_path, conflict_path=fork_path)
        except OSError as fork_err:
            config.logger.warning("Failed to save forked chat history %s: %s", fork_path, fork_err)
            return SaveChatResult(saved=False, active_path=self.get_active_chat_path())

    def _save_to_active_fork(self, primary_path: Path, payload: str, new_revision: str) -> SaveChatResult | None:
        if self._active_chat_target is None or self._active_chat_target.parent != primary_path.parent:
            return None
        target = self._active_chat_target
        try:
            with config.file_lock(target):
                config.atomic_write_text(target, payload)
                self._expected_chat_revision = new_revision
                return SaveChatResult(saved=True, active_path=target)
        except (OSError, TimeoutError) as error:
            config.logger.warning(
                "Failed to save forked chat history %s: %s", target, error
            )
            return SaveChatResult(saved=False, active_path=target)

    def save_with_result(
        self,
        system_prompt: str,
        messages: Sequence[ChatMessage],
        *,
        consume_notice: bool = False,
    ) -> SaveChatResult:
        """Atomically persist the current chat and return a detailed result."""
        primary_path = self._primary()
        if self._tracked_primary_path is not None and self._tracked_primary_path != primary_path:
            self.reset()
        self._tracked_primary_path = primary_path

        sid = self._ensure_session_id()
        new_revision = secrets.token_hex(8)
        saved_messages, _ = self._filter_saved_messages(messages)
        state = {
            "version": 1,
            "revision": new_revision,
            "session_id": sid,
            "system_prompt": system_prompt,
            "custom_system_prompt": system_prompt != config.DEFAULT_SYSTEM_PROMPT,
            "messages": saved_messages[-config.MAX_SAVED_MESSAGES:],
        }
        payload = json.dumps(state, ensure_ascii=False, indent=2)
        fork_res = self._save_to_active_fork(primary_path, payload, new_revision)
        if fork_res is not None:
            return fork_res
        try:
            with config.file_lock(primary_path):
                disk_revision = _read_chat_revision(primary_path)
                if self._expected_chat_revision is not None and disk_revision != self._expected_chat_revision:
                    return self._write_fork(
                        primary_path, sid, payload, new_revision,
                        consume_notice=consume_notice, reason=f"conflict detected on {primary_path}",
                    )
                config.atomic_write_text(primary_path, payload)
                self._expected_chat_revision = new_revision
                return SaveChatResult(saved=True, active_path=primary_path)
        except TimeoutError as error:
            return self._write_fork(
                primary_path, sid, payload, new_revision,
                consume_notice=consume_notice, reason=f"lock timed out ({error})",
            )
        except OSError as error:
            config.logger.warning("Failed to save chat history %s: %s", primary_path, error)
            return SaveChatResult(saved=False, active_path=self.get_active_chat_path())

    def save(self, system_prompt: str, messages: Sequence[ChatMessage]) -> bool:
        """Persist the current chat and return a boolean success flag."""
        return self.save_with_result(system_prompt, messages).saved

    def load_with_status(self) -> tuple[str, list[ChatMessage], bool]:
        """Restore saved chat history alongside a read-success flag."""
        target_path = self._primary()
        try:
            try:
                return self._load(target_path)
            except (ValueError, TypeError, AttributeError):
                # A cooperating writer may have repaired the file since the first read.
                with config.file_lock(target_path):
                    return self._load(target_path, quarantine=True)
        except OSError as error:
            self.reset()
            config.logger.warning("Failed to restore chat history %s: %s", target_path, error)
            return config.DEFAULT_SYSTEM_PROMPT, new_context(config.DEFAULT_SYSTEM_PROMPT), False

    def _parse_loaded_state(
        self,
        raw: str,
        state: dict[str, Any],
        target_path: Path,
    ) -> tuple[str, list[ChatMessage], bool]:
        version = state.get("version")
        if version is not None and (type(version) is not int or version != 1):
            self.reset()
            config.logger.warning(
                "Unsupported chat history version %r in %s; keeping file untouched", version, target_path
            )
            return config.DEFAULT_SYSTEM_PROMPT, new_context(config.DEFAULT_SYSTEM_PROMPT), False

        saved_system_prompt = state.get("system_prompt") or ""
        has_custom_prompt = state.get("custom_system_prompt") is True
        system_prompt = str(saved_system_prompt) if has_custom_prompt and saved_system_prompt else config.DEFAULT_SYSTEM_PROMPT
        discard_legacy = (
            "custom_system_prompt" not in state
            and bool(saved_system_prompt)
            and saved_system_prompt != config.DEFAULT_SYSTEM_PROMPT
        )
        raw_messages = state.get("messages")
        if raw_messages is not None and not isinstance(raw_messages, list):
            self.reset()
            config.logger.warning("Malformed messages container in %s; disabling autosave to preserve file", target_path)
            return config.DEFAULT_SYSTEM_PROMPT, new_context(config.DEFAULT_SYSTEM_PROMPT), False

        saved_messages, partial_invalid = self._filter_saved_messages(
            [] if (discard_legacy or not isinstance(raw_messages, list)) else raw_messages
        )
        if discard_legacy:
            config.logger.info("Discarded legacy experimental system prompt without custom flag")
        self.reset()
        restored: list[ChatMessage] = [
            {"role": "system", "content": system_prompt},
            *saved_messages[-config.MAX_SAVED_MESSAGES:],
        ]
        if partial_invalid:
            config.logger.warning("Partially corrupted messages in %s; keeping original file untouched", target_path)
            return system_prompt, restored, False
        self._tracked_primary_path = target_path
        self._session_id = f"{os.getpid()}-{secrets.token_hex(4)}"
        self._expected_chat_revision = _revision_from_raw(raw, state)
        return system_prompt, restored, True

    def _load(
        self, target_path: Path, *, quarantine: bool = False
    ) -> tuple[str, list[ChatMessage], bool]:
        try:
            if not target_path.exists():
                self.reset()
                self._tracked_primary_path = target_path
                self._session_id = f"{os.getpid()}-{secrets.token_hex(4)}"
                self._expected_chat_revision = ""
                return config.DEFAULT_SYSTEM_PROMPT, new_context(config.DEFAULT_SYSTEM_PROMPT), True
            raw = target_path.read_text(encoding="utf-8")
            state = json.loads(raw)
            if not isinstance(state, dict):
                raise ValueError("Expected a JSON object in chat history")
            return self._parse_loaded_state(raw, state, target_path)
        except (ValueError, TypeError, AttributeError) as error:
            if not quarantine:
                raise
            self.reset()
            quarantined = config.quarantine_corrupted_file(target_path)
            if quarantined:
                self._tracked_primary_path = target_path
                self._expected_chat_revision = ""
                config.logger.warning("Corrupted chat history quarantined %s: %s", target_path, error)
            return config.DEFAULT_SYSTEM_PROMPT, new_context(config.DEFAULT_SYSTEM_PROMPT), quarantined

_DEFAULT_SESSION_STORE = ChatSessionStore()


def reset_session_tracking() -> None:
    """Reset session file revision tracking for a new session or test."""
    _DEFAULT_SESSION_STORE.reset()


def consume_conflict_notice() -> Path | None:
    """Pop the forked conflict file path once for user notification."""
    return _DEFAULT_SESSION_STORE.consume_conflict_notice()


def get_active_chat_path() -> Path:
    """Return the actual file path used to persist this session."""
    return _DEFAULT_SESSION_STORE.get_active_chat_path()


def save_current_chat_with_result(
    system_prompt: str,
    messages: Sequence[ChatMessage],
    *,
    consume_notice: bool = False,
) -> SaveChatResult:
    """Atomically persist the current chat and return a detailed result."""
    return _DEFAULT_SESSION_STORE.save_with_result(
        system_prompt,
        messages,
        consume_notice=consume_notice,
    )


def save_current_chat(system_prompt: str, messages: Sequence[ChatMessage]) -> bool:
    """Atomically persist the current chat without overwriting parallel sessions."""
    return _DEFAULT_SESSION_STORE.save(system_prompt, messages)


def load_current_chat_with_status() -> tuple[str, list[ChatMessage], bool]:
    """Restore saved chat history alongside a read-success flag."""
    return _DEFAULT_SESSION_STORE.load_with_status()

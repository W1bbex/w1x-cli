"""Хранение и восстановление истории диалога W1x."""
import json
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from . import config
from .types import ChatMessage


def new_context(system_prompt: str) -> list[ChatMessage]:
    """Создать чистый контекст диалога с системной инструкцией."""
    return [{"role": "system", "content": system_prompt}]


def save_chat(messages: Sequence[ChatMessage], requested_name: str = "") -> Path:
    """Экспортировать историю диалога в Markdown-файл."""
    config.CHAT_DIR.mkdir(parents=True, exist_ok=True)
    if requested_name:
        safe_name = Path(requested_name).name.strip()
        if safe_name.strip(" .") == "":
            safe_name = datetime.now().strftime("chat-%Y-%m-%d-%H%M%S.md")
        elif not safe_name.lower().endswith(".md"):
            safe_name += ".md"
    else:
        safe_name = datetime.now().strftime("chat-%Y-%m-%d-%H%M%S.md")
    path = config.CHAT_DIR / safe_name

    lines = ["# Ollama chat", ""]
    for message in messages:
        if message["role"] == "system":
            continue
        title = "Вы" if message["role"] == "user" else "Ассистент"
        lines.extend([f"## {title}", "", message["content"], ""])
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def save_current_chat(system_prompt: str, messages: Sequence[ChatMessage]) -> bool:
    """Атомарно сохранить текущий диалог на диск."""
    saved_messages = [
        {
            "role": message["role"],
            "content": message["content"],
        }
        for message in messages
        if message.get("role") in {"user", "assistant"}
        and isinstance(message.get("content"), str)
    ][-config.MAX_SAVED_MESSAGES:]

    state = {
        "version": 1,
        "system_prompt": system_prompt,
        "custom_system_prompt": system_prompt != config.DEFAULT_SYSTEM_PROMPT,
        "messages": saved_messages,
    }

    target_path = config.CURRENT_CHAT_PATH
    try:
        config.atomic_write_text(
            target_path,
            json.dumps(state, ensure_ascii=False, indent=2),
        )
        return True
    except OSError as error:
        config.logger.warning("Failed to save chat history %s: %s", target_path, error)
        return False


def _quarantine_corrupted_chat(target_path: Path) -> None:
    """Переместить повреждённый файл диалога в карантин перед сбросом."""
    config.quarantine_corrupted_file(target_path)


def load_current_chat_with_status() -> tuple[str, list[ChatMessage], bool]:
    """Восстановить сохранённый диалог с признаком успешности чтения с диска."""
    target_path = config.CURRENT_CHAT_PATH
    try:
        if not target_path.exists():
            return config.DEFAULT_SYSTEM_PROMPT, new_context(config.DEFAULT_SYSTEM_PROMPT), True
        state = json.loads(target_path.read_text(encoding="utf-8"))
        if not isinstance(state, dict):
            _quarantine_corrupted_chat(target_path)
            return config.DEFAULT_SYSTEM_PROMPT, new_context(config.DEFAULT_SYSTEM_PROMPT), True
        saved_system_prompt = state.get("system_prompt") or ""
        has_custom_prompt = state.get("custom_system_prompt") is True
        system_prompt = (
            str(saved_system_prompt)
            if has_custom_prompt and saved_system_prompt
            else config.DEFAULT_SYSTEM_PROMPT
        )
        saved_messages: list[ChatMessage] = []

        discard_legacy_style = (
            "custom_system_prompt" not in state
            and saved_system_prompt
            and saved_system_prompt != config.DEFAULT_SYSTEM_PROMPT
        )

        raw_messages = state.get("messages")
        message_list = raw_messages if isinstance(raw_messages, list) else []

        for message in ([] if discard_legacy_style else message_list):
            if not isinstance(message, dict):
                continue
            role = message.get("role")
            content = message.get("content")
            if role in {"user", "assistant"} and isinstance(content, str):
                saved_messages.append({"role": role, "content": content})

        if discard_legacy_style:
            config.logger.info("Discarded legacy experimental system prompt without custom flag")

        return system_prompt, [
            {"role": "system", "content": system_prompt},
            *saved_messages[-config.MAX_SAVED_MESSAGES:],
        ], True
    except (ValueError, TypeError, AttributeError) as error:
        _quarantine_corrupted_chat(target_path)
        config.logger.warning("Corrupted chat history quarantined %s: %s", target_path, error)
        return config.DEFAULT_SYSTEM_PROMPT, new_context(config.DEFAULT_SYSTEM_PROMPT), True
    except OSError as error:
        config.logger.warning("Failed to restore chat history %s: %s", target_path, error)
        return config.DEFAULT_SYSTEM_PROMPT, new_context(config.DEFAULT_SYSTEM_PROMPT), False


def load_current_chat() -> tuple[str, list[ChatMessage]]:
    """Восстановить сохранённый диалог или создать новый контекст."""
    system_prompt, messages, _ = load_current_chat_with_status()
    return system_prompt, messages

"""Изоляция тестового окружения от пользовательской директории ~/.w1x."""
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from w1x import chat_store, config, key_input, models, prompt_prep, prompts


@pytest.fixture(autouse=True)
def isolate_w1x_data_and_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Гарантирует, что тесты никогда не читают и не модифицируют файлы в ~/.w1x."""
    def _block_real_http(self, request, *args, **kwargs):
        raise ConnectionRefusedError(f"Blocked real HTTP request in tests: {request.url}")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", _block_real_http)
    test_data_dir = tmp_path / "w1x_test_data"
    test_chat_dir = test_data_dir / "chats"
    test_data_dir.mkdir(parents=True, exist_ok=True)
    test_chat_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(config, "DATA_DIR", test_data_dir)
    monkeypatch.setattr(config, "CHAT_DIR", test_chat_dir)
    monkeypatch.setattr(config, "CURRENT_CHAT_PATH", test_data_dir / "current-chat.json")
    monkeypatch.setattr(config, "FACTS_PATH", test_data_dir / "memory-facts.json")
    monkeypatch.setattr(config, "CONFIG_FILE_PATH", test_data_dir / "config.json")
    monkeypatch.setattr(models, "ps", lambda: SimpleNamespace(models=[]))
    monkeypatch.setattr(models, "generate", lambda **kwargs: None)

    config.ACTIVE_SESSION_DATA.clear()
    config.ACTIVE_SESSION_DATA["messages"] = []
    config.ACTIVE_SESSION_DATA["system_prompt"] = ""
    config.ACTIVE_FILE_ROOT = None
    chat_store.reset_session_tracking()
    models.LAST_LIST_ERROR = None
    models._CURRENT_PRELOAD = None
    models._ACTIVE_PRELOADS.clear()
    models._MODEL_PRELOAD_LOCKS.clear()
    key_input._UNIX_RAW_DEPTH = 0
    key_input._UNIX_SAVED_ATTRS = None
    prompts._session = None
    prompts._secondary_session = None
    prompts._last_paste_burst_time = 0.0
    prompts.set_undo_persist_callback(None)
    prompt_prep._TOOL_SCHEMA_TOKENS_CACHE.clear()

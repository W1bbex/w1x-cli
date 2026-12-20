"""Изоляция тестового окружения от пользовательской директории ~/.w1x."""
import subprocess
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from w1x import config
from w1x.core import models, prompt_prep
from w1x.storage import chat_store
from w1x.tools import antigravity, workspace
from w1x.ui import key_input, prompts


@pytest.fixture(autouse=True)
def isolate_w1x_data_and_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Гарантирует, что тесты никогда не читают и не модифицируют файлы в ~/.w1x."""
    def _block_real_http(self, request, *args, **kwargs):
        raise ConnectionRefusedError(f"Blocked real HTTP request in tests: {request.url}")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", _block_real_http)

    real_popen = subprocess.Popen
    create_new_console = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)

    def _guard_popen(args, *popen_args, **kwargs):
        flags = kwargs.get("creationflags", 0) or 0
        if create_new_console and (flags & create_new_console):
            raise AssertionError(f"Blocked CREATE_NEW_CONSOLE subprocess in tests: {args}")
        cmd_text = " ".join(str(part) for part in args) if isinstance(args, (list, tuple)) else str(args)
        if ("runner.py" in cmd_text or "_testpy_runner.py" in cmd_text) and (
            kwargs.get("stdin") is None or kwargs.get("stdout") is None
        ):
            raise AssertionError(f"Blocked uncaptured interactive testpy runner in tests: {args}")
        return real_popen(args, *popen_args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", _guard_popen)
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

    workspace.clear_file_workspace()
    antigravity.reset_agy_state()
    chat_store.reset_session_tracking()
    models.reset_runtime_state()
    key_input.reset_terminal_state()
    prompts.reset_prompt_state()
    prompt_prep.clear_tool_schema_cache()

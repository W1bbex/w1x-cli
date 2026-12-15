import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from threading import Barrier

import pytest

from w1x import chat_store, config


@pytest.mark.parametrize("old", ["{", "[]"])
def test_quarantine_rechecks_current_file(tmp_path, monkeypatch, old):
    target = tmp_path / "current-chat.json"
    target.write_text(old, encoding="utf-8")
    monkeypatch.setattr(config, "CURRENT_CHAT_PATH", target)
    read = Path.read_text
    first = True

    def replace_after_read(path, *args, **kwargs):
        nonlocal first
        raw = read(path, *args, **kwargs)
        if path == target and first:
            first = False
            with config.file_lock(target):
                config.atomic_write_text(target, json.dumps({
                    "version": 1, "revision": "new",
                    "messages": [{"role": "user", "content": "fresh"}],
                }))
        return raw

    monkeypatch.setattr(Path, "read_text", replace_after_read)
    _, messages, ok = chat_store.load_current_chat_with_status()
    assert ok
    assert messages[-1]["content"] == "fresh"
    assert target.exists()
    assert not list(tmp_path.glob("*.corrupted.*"))


@pytest.mark.parametrize("name", ["", "."])
def test_concurrent_automatic_exports_preserve_both(tmp_path, monkeypatch, name):
    monkeypatch.setattr(config, "CHAT_DIR", tmp_path)
    barrier = Barrier(2)

    class FrozenClock:
        @staticmethod
        def now():
            barrier.wait(timeout=3)
            return datetime(2026, 1, 1)

    monkeypatch.setattr(chat_store, "datetime", FrozenClock)
    with ThreadPoolExecutor(2) as pool:
        paths = list(pool.map(
            lambda content: chat_store.save_chat([{"role": "user", "content": content}], name),
            ["alpha", "beta"],
        ))
    assert paths[0] != paths[1]
    assert "alpha" in paths[0].read_text(encoding="utf-8")
    assert "beta" in paths[1].read_text(encoding="utf-8")

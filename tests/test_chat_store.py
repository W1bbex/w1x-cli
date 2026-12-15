from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from threading import Barrier

import pytest

from w1x import chat_store, config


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

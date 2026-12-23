import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from threading import Barrier

import pytest

from w1x import config
from w1x.storage import chat_store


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


def test_two_chat_session_stores_stay_isolated_in_same_process(tmp_path):
    path_a = tmp_path / "chat-a.json"
    path_b = tmp_path / "chat-b.json"
    store_a = chat_store.ChatSessionStore(path_a)
    store_b = chat_store.ChatSessionStore(path_b)

    _, msgs_a, ok_a = store_a.load_with_status()
    _, msgs_b, ok_b = store_b.load_with_status()
    assert ok_a is True and ok_b is True

    res_a1 = store_a.save_with_result("sys-a", [*msgs_a, {"role": "user", "content": "msg-a-1"}])
    res_b1 = store_b.save_with_result("sys-b", [*msgs_b, {"role": "user", "content": "msg-b-1"}])
    assert res_a1.saved is True and res_a1.active_path == path_a and res_a1.conflict_path is None
    assert res_b1.saved is True and res_b1.active_path == path_b and res_b1.conflict_path is None

    # External writer modifies chat-a.json; store_a forks while store_b stays unaffected.
    path_a.write_text(
        json.dumps({"version": 1, "revision": "external-rev", "messages": []}),
        encoding="utf-8",
    )

    res_a2 = store_a.save_with_result(
        "sys-a",
        [*msgs_a, {"role": "user", "content": "msg-a-2"}],
        consume_notice=True,
    )
    assert res_a2.saved is True
    assert res_a2.conflict_path is not None
    assert res_a2.active_path == res_a2.conflict_path
    assert res_a2.active_path != path_a
    assert store_a.get_active_chat_path() == res_a2.active_path
    assert store_a.consume_conflict_notice() is None

    res_b2 = store_b.save_with_result("sys-b", [*msgs_b, {"role": "user", "content": "msg-b-2"}])
    assert res_b2.saved is True
    assert res_b2.conflict_path is None
    assert res_b2.active_path == path_b
    assert store_b.get_active_chat_path() == path_b
    assert store_b.consume_conflict_notice() is None


def test_saving_to_active_fork_acquires_lock_and_handles_timeout(tmp_path, monkeypatch):
    from contextlib import contextmanager

    primary = tmp_path / "current-chat.json"
    store = chat_store.ChatSessionStore(primary)
    _, msgs, ok = store.load_with_status()
    assert ok is True
    assert store.save_with_result("sys", [*msgs, {"role": "user", "content": "first"}]).saved is True

    # Trigger conflict so subsequent saves target the active fork path.
    primary.write_text(
        json.dumps({"version": 1, "revision": "external-rev", "messages": []}),
        encoding="utf-8",
    )
    fork_res = store.save_with_result("sys", [*msgs, {"role": "user", "content": "forked"}])
    assert fork_res.saved is True and fork_res.conflict_path is not None
    fork_path = fork_res.conflict_path

    locked_paths: list[Path] = []
    real_file_lock = config.file_lock

    @contextmanager
    def recording_lock(path, *args, **kwargs):
        locked_paths.append(Path(path))
        with real_file_lock(path, *args, **kwargs):
            yield

    monkeypatch.setattr(config, "file_lock", recording_lock)
    follow_res = store.save_with_result("sys", [*msgs, {"role": "user", "content": "fork-update"}])
    assert follow_res.saved is True and follow_res.active_path == fork_path
    assert locked_paths == [fork_path]
    assert "fork-update" in fork_path.read_text(encoding="utf-8")

    # Timeout while acquiring the fork lock returns saved=False cleanly without overwriting.
    @contextmanager
    def timeout_lock(_path, *_args, **_kwargs):
        raise TimeoutError("busy")
        yield  # pragma: no cover

    monkeypatch.setattr(config, "file_lock", timeout_lock)
    blocked_res = store.save_with_result("sys", [*msgs, {"role": "user", "content": "lost-if-unlocked"}])
    assert blocked_res.saved is False and blocked_res.active_path == fork_path
    assert "lost-if-unlocked" not in fork_path.read_text(encoding="utf-8")
    assert "fork-update" in fork_path.read_text(encoding="utf-8")


def test_persist_session_chat_consumes_pending_conflict_notice_on_both_paths(tmp_path, monkeypatch):
    from w1x.core.session import persist_session_chat

    primary = tmp_path / "current-chat.json"
    monkeypatch.setattr(config, "CURRENT_CHAT_PATH", primary)
    chat_store.reset_session_tracking()
    _, msgs, ok = chat_store.load_current_chat_with_status()
    assert ok is True
    assert chat_store.save_current_chat("sys", [*msgs, {"role": "user", "content": "turn1"}]) is True

    # Simulate another process changing primary revision, then Ctrl+S / save_current_chat forks silently.
    primary.write_text(json.dumps({"version": 1, "revision": "external", "messages": []}), encoding="utf-8")
    assert chat_store.save_current_chat("sys", [*msgs, {"role": "user", "content": "forked"}]) is True

    seen_none: list[Path | None] = []
    persist_session_chat(
        "sys",
        [*msgs, {"role": "user", "content": "follow1"}],
        consume_notice_fn=chat_store.consume_conflict_notice,
        on_result=lambda _s, conflict: seen_none.append(conflict),
    )
    assert len(seen_none) == 1 and seen_none[0] is not None

    seen_none_again: list[Path | None] = []
    persist_session_chat(
        "sys",
        [*msgs, {"role": "user", "content": "follow2"}],
        consume_notice_fn=chat_store.consume_conflict_notice,
        on_result=lambda _s, conflict: seen_none_again.append(conflict),
    )
    assert seen_none_again == [None]

    # Now repeat with explicit save_fn returning SaveChatResult
    chat_store.reset_session_tracking()
    chat_store.load_current_chat_with_status()
    chat_store.save_current_chat("sys", [*msgs, {"role": "user", "content": "turn1"}])
    primary.write_text(json.dumps({"version": 1, "revision": "external2", "messages": []}), encoding="utf-8")
    assert chat_store.save_current_chat("sys", [*msgs, {"role": "user", "content": "forked2"}]) is True

    seen_explicit: list[Path | None] = []
    persist_session_chat(
        "sys",
        [*msgs, {"role": "user", "content": "follow3"}],
        save_fn=chat_store.save_current_chat_with_result,
        consume_notice_fn=chat_store.consume_conflict_notice,
        on_result=lambda _s, conflict: seen_explicit.append(conflict),
    )
    assert len(seen_explicit) == 1 and seen_explicit[0] is not None


@pytest.mark.parametrize("bad_name", ["foo/bar/", "dir/...", ".md", "..."])
def test_save_chat_rejects_invalid_nonempty_names(tmp_path, monkeypatch, bad_name):
    monkeypatch.setattr(config, "CHAT_DIR", tmp_path)
    with pytest.raises(ValueError, match="Некорректное имя"):
        chat_store.save_chat([{"role": "user", "content": "hi"}], bad_name)


def test_chat_store_bool_version_tool_role_and_primary_change(tmp_path, monkeypatch):
    # Bool True must be rejected as schema version
    primary = tmp_path / "chat-a.json"
    primary.write_text(json.dumps({"version": True, "messages": []}), encoding="utf-8")
    store = chat_store.ChatSessionStore(primary)
    _, _, ok = store.load_with_status()
    assert ok is False

    # save_chat labels tool role and skips non-dict entries
    monkeypatch.setattr(config, "CHAT_DIR", tmp_path / "exports")
    exported = chat_store.save_chat(
        [
            "not-a-dict",  # type: ignore[list-item]
            {"role": "user", "content": "q"},
            {"role": "tool", "content": "tool-out"},
            {"role": "assistant", "content": "a"},
        ],
        "notes.md",
    )
    md = exported.read_text(encoding="utf-8")
    assert "## Инструмент" in md and "tool-out" in md and "## Ассистент" in md

    # Switching CURRENT_CHAT_PATH to another file in same directory stops returning old fork path
    monkeypatch.setattr(config, "CURRENT_CHAT_PATH", primary)
    primary.write_text(json.dumps({"version": 1, "revision": "r1", "messages": []}), encoding="utf-8")
    chat_store.reset_session_tracking()
    chat_store.load_current_chat_with_status()
    primary.write_text(json.dumps({"version": 1, "revision": "r2", "messages": []}), encoding="utf-8")
    res = chat_store.save_current_chat_with_result("sys", [{"role": "user", "content": "fork"}])
    assert res.conflict_path is not None
    other = tmp_path / "chat-b.json"
    monkeypatch.setattr(config, "CURRENT_CHAT_PATH", other)
    assert chat_store.get_active_chat_path() == other

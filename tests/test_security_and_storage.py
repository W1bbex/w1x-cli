"""Регрессионные тесты безопасности, атомарного хранения и инструментов."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from w1x import config
from w1x.storage import chat_store
from w1x.tools import antigravity, datetime_tool, math_tool, workspace
from w1x.ui import app


def test_math_tool_rejects_nested_power_explosion_fast():
    res_big = math_tool.calculate_expression("(10**999)**999")
    assert res_big.startswith("Ошибка")

    res_tiny = math_tool.calculate_expression("(10**-999)**999")
    assert res_tiny.startswith("Ошибка")

    assert math_tool.calculate_expression("2**100") == str(2**100)


def test_workspace_list_filters_dotfiles_keys_and_case(tmp_path):
    project = tmp_path / "proj"
    project.mkdir()
    (project / "main.py").write_text("print(1)\n", encoding="utf-8")
    (project / ".env").write_text("TOKEN=secret\n", encoding="utf-8")
    (project / "prod.key").write_text("PRIVATE\n", encoding="utf-8")
    (project / "id_ed25519").write_text("KEY\n", encoding="utf-8")

    venv_upper = project / "VENV"
    venv_upper.mkdir()
    (venv_upper / "site.py").write_text("x = 1\n", encoding="utf-8")

    git_dir = project / ".git"
    git_dir.mkdir()
    (git_dir / "config").write_text("[core]\n", encoding="utf-8")

    workspace.set_file_workspace(str(project))
    listing = workspace.list_project_files(".")
    assert "main.py" in listing
    assert ".env" not in listing
    assert "prod.key" not in listing
    assert "id_ed25519" not in listing
    assert "site.py" not in listing


def test_workspace_list_filters_symlinks(tmp_path):
    project = tmp_path / "proj"
    project.mkdir()
    (project / "main.py").write_text("print(1)\n", encoding="utf-8")
    git_dir = project / ".git"
    git_dir.mkdir()
    (git_dir / "config").write_text("[core]\n", encoding="utf-8")

    link_path = project / "leaked_link.txt"
    try:
        os.symlink(git_dir / "config", link_path)
    except OSError as exc:
        pytest.skip(f"Symlink creation unavailable on this host: {exc}")

    workspace.set_file_workspace(str(project))
    listing = workspace.list_project_files(".")
    assert "main.py" in listing
    assert "leaked_link.txt" not in listing


def test_workspace_rejects_empty_path():
    with pytest.raises(ValueError):
        workspace.set_file_workspace("")
    with pytest.raises(ValueError):
        workspace.set_file_workspace("   ")


def test_load_current_chat_with_status_preserves_file_on_oserror(tmp_path, monkeypatch):
    chat_file = tmp_path / "current-chat.json"
    original_payload = {
        "version": 1,
        "system_prompt": "sys",
        "custom_system_prompt": False,
        "messages": [{"role": "user", "content": "важное сообщение"}],
    }
    chat_file.write_text(json.dumps(original_payload, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(config, "CURRENT_CHAT_PATH", chat_file)

    original_read_text = Path.read_text

    def fail_on_chat_read(self: Path, *args, **kwargs):
        if self == chat_file:
            raise PermissionError("locked by antivirus")
        return original_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", fail_on_chat_read)
    prompt, messages, ok = chat_store.load_current_chat_with_status()
    assert ok is False
    assert prompt == config.DEFAULT_SYSTEM_PROMPT
    assert len(messages) == 1

    monkeypatch.setattr(Path, "read_text", original_read_text)
    restored = json.loads(chat_file.read_text(encoding="utf-8"))
    assert restored["messages"][0]["content"] == "важное сообщение"


def test_interactive_chat_skips_overwrite_when_chat_load_fails(tmp_path, monkeypatch):
    from w1x.ui import commands, prompts

    saved_calls: list[tuple[str, list]] = []
    chat_file = tmp_path / "current-chat.json"
    chat_file.write_text('{"messages": [{"role": "user", "content": "важная история"}]}', encoding="utf-8")
    monkeypatch.setattr(config, "CURRENT_CHAT_PATH", chat_file)
    monkeypatch.setattr(config, "CHAT_DIR", tmp_path / "chats")

    monkeypatch.setattr(app, "start_background_preload", lambda _: None)
    monkeypatch.setattr(
        app,
        "load_current_chat_with_status",
        lambda: (config.DEFAULT_SYSTEM_PROMPT, [{"role": "system", "content": "sys"}], False),
    )
    monkeypatch.setattr(app, "migrate_explicit_memory", lambda _: 0)
    monkeypatch.setattr(app, "save_current_chat", lambda sp, msgs: saved_calls.append((sp, list(msgs))) or True)
    monkeypatch.setattr(commands.chat_store, "save_current_chat_with_result", lambda sp, msgs, **_kw: saved_calls.append((sp, list(msgs))))
    monkeypatch.setattr(app, "print_header", lambda _: None)
    monkeypatch.setattr(app, "shutdown", lambda: None)
    monkeypatch.setattr(app, "wait_for_model_ready", lambda *a, **kw: None)
    monkeypatch.setattr(app, "generate_answer", lambda *_a, **_kw: ("def f():\n    return 1", None, False))
    monkeypatch.setattr(commands, "run_interactive_python_test", lambda _code: (0, "ok"))

    def _trigger_ctrl_s_and_exit() -> str:
        fake_buf = SimpleNamespace(text="", cursor_position=0)
        fake_event = SimpleNamespace(app=SimpleNamespace(current_buffer=fake_buf))
        prompts.undo_and_restore_prompt(fake_event)
        return "/exit"

    inputs = iter([
        "напиши функцию",
        "/system новая инструкция",
        "/testpy",
        "/undo",
        "/save backup.md",
        "/new",
        "второй вопрос",
    ])
    monkeypatch.setattr(app, "save_current_chat", lambda sp, msgs: saved_calls.append((sp, list(msgs))) or True)

    def _next_input() -> str:
        try:
            return next(inputs)
        except StopIteration:
            return _trigger_ctrl_s_and_exit()

    monkeypatch.setattr(app, "read_input", _next_input)

    rc = app._run_interactive_chat("qwen3.5:4b")
    assert rc == 0
    assert saved_calls == []
    assert json.loads(chat_file.read_text(encoding="utf-8"))["messages"][0]["content"] == "важная история"
    assert (tmp_path / "chats" / "backup.md").exists()


def test_atomic_write_text_uses_unique_temp_file(tmp_path, monkeypatch):
    target = tmp_path / "config.json"
    created_paths: list[Path] = []
    orig_replace = Path.replace

    def tracking_replace(self: Path, dst: Path):
        created_paths.append(self)
        return orig_replace(self, dst)

    monkeypatch.setattr(Path, "replace", tracking_replace)
    config.atomic_write_text(target, '{"a": 1}')
    config.atomic_write_text(target, '{"a": 2}')

    assert len(created_paths) == 2
    assert created_paths[0] != created_paths[1]
    assert created_paths[0].name != "config.tmp"
    assert target.read_text(encoding="utf-8") == '{"a": 2}'


def test_antigravity_redacts_bearer_stderr(monkeypatch):
    captured_cmds: list[list[str]] = []

    class FakeProc:
        def __init__(self):
            self.pid = None
            self.returncode = 1

        def poll(self):
            return self.returncode

        def communicate(self, timeout=None):
            return "", "Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9"

        def kill(self):
            pass

    def fake_popen(cmd, **kwargs):
        captured_cmds.append(cmd)
        return FakeProc()

    monkeypatch.setattr(antigravity.shutil, "which", lambda _: "C:/fake/agy.exe")
    monkeypatch.setattr(antigravity.subprocess, "Popen", fake_popen)

    res = antigravity.ask_antigravity("Header Authorization: Bearer supersecret_jwt_token_value")
    assert "supersecret_jwt_token_value" not in res
    assert "eyJhbGci" not in res
    assert "[СЕКРЕТ СКРЫТ]" in res
    assert len(captured_cmds) == 1


def test_antigravity_rejects_cmd_bat_wrappers_on_windows(monkeypatch):
    monkeypatch.setattr(antigravity.os, "name", "nt")
    monkeypatch.setattr(
        antigravity.shutil,
        "which",
        lambda cmd: "C:/fake/agy.cmd" if cmd == "agy" else None,
    )
    called = False

    def fail_popen(*_a, **_kw):
        nonlocal called
        called = True
        raise AssertionError("Popen must not run for .cmd/.bat shims")

    monkeypatch.setattr(antigravity.subprocess, "Popen", fail_popen)
    res = antigravity.ask_antigravity('test " & calc.exe')
    assert res.startswith("ESCALATE_ERROR:")
    assert "agy.exe" in res
    assert called is False


def test_antigravity_cancel_invokes_tree_kill(monkeypatch):
    killed_pids: list[int] = []

    class FakeProc:
        pid = 424242

        def poll(self):
            return None

        def kill(self):
            killed_pids.append(self.pid)

    run_calls: list[list[str]] = []
    monkeypatch.setattr(
        antigravity.subprocess,
        "run",
        lambda cmd, **kwargs: run_calls.append(cmd) or SimpleNamespace(returncode=0),
    )

    with antigravity._AGY_STATE.lock:
        antigravity._AGY_STATE.active_process = FakeProc()  # type: ignore[assignment]
    try:
        antigravity.cancel_active_agy()
    finally:
        antigravity.reset_agy_state()

    assert 424242 in killed_pids
    if os.name == "nt":
        assert any("taskkill" in c[0] and "424242" in c for c in run_calls)


def test_datetime_tool_accepts_date_only_iso_string():
    res = json.loads(datetime_tool.calculate_datetime(days=2, base_datetime="2026-05-01"))
    assert "error" not in res
    assert res["result"].startswith("2026-05-03T00:00:00")


def test_quarantine_corrupted_file_preserves_source_on_move_failure(tmp_path, monkeypatch):
    bad_chat = tmp_path / "current-chat.json"
    bad_chat.write_text("{broken json", encoding="utf-8")
    monkeypatch.setattr(config, "CURRENT_CHAT_PATH", bad_chat)
    monkeypatch.setattr(
        config.shutil,
        "move",
        lambda _src, _dst: (_ for _ in ()).throw(PermissionError("locked")),
    )

    _, _, ok = chat_store.load_current_chat_with_status()
    assert ok is False
    assert bad_chat.exists()
    assert bad_chat.read_text(encoding="utf-8") == "{broken json"


def test_save_chat_rejects_windows_reserved_and_invalid_names(tmp_path, monkeypatch):
    chats_dir = tmp_path / "chats"
    monkeypatch.setattr(config, "CHAT_DIR", chats_dir)

    for bad_name in ("CON", "nul.md", "LPT1", "bad:name", "a*b", "q?w"):
        with pytest.raises(ValueError):
            chat_store.save_chat([{"role": "user", "content": "hi"}], bad_name)

    assert list(chats_dir.glob("*")) == []


def test_save_chat_writes_atomically_and_preserves_existing_on_failure(tmp_path, monkeypatch):
    chats_dir = tmp_path / "chats"
    chats_dir.mkdir()
    existing = chats_dir / "session.md"
    existing.write_text("previous export", encoding="utf-8")
    monkeypatch.setattr(config, "CHAT_DIR", chats_dir)

    orig_replace = Path.replace

    def fail_replace(self: Path, dst: Path):
        if dst == existing.resolve():
            raise PermissionError("target locked")
        return orig_replace(self, dst)

    monkeypatch.setattr(Path, "replace", fail_replace)
    with pytest.raises(PermissionError):
        chat_store.save_chat([{"role": "user", "content": "new"}], "session")

    assert existing.read_text(encoding="utf-8") == "previous export"
    assert list(chats_dir.glob("*.tmp")) == []



def test_app_load_current_chat_corrupted_list(tmp_path, monkeypatch):
    """Verify chat memory loader recovers gracefully from empty or list-typed JSON."""
    chat_file = tmp_path / "current-chat.json"
    chat_file.write_text("[]", encoding="utf-8")
    monkeypatch.setattr(config, "CURRENT_CHAT_PATH", chat_file)

    sys_prompt, messages, _loaded_ok = chat_store.load_current_chat_with_status()
    assert sys_prompt == config.DEFAULT_SYSTEM_PROMPT
    assert len(messages) >= 1
    assert messages[0]["role"] == "system"


def test_save_chat_empty_or_dot_name_defaults_to_timestamp(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CHAT_DIR", tmp_path / "chats")

    # Saving with "." or "/" should generate chat-*.md, not ".md"
    saved_path = chat_store.save_chat([], ".")
    assert saved_path.name.startswith("chat-")
    assert saved_path.name.endswith(".md")
    assert saved_path.name != ".md"


def test_chat_store_load_current_chat_handles_null_messages(tmp_path, monkeypatch):
    chat_file = tmp_path / "current-chat.json"
    chat_file.write_text(
        json.dumps({"custom_system_prompt": True, "system_prompt": "Custom prompt", "messages": None}),
        encoding="utf-8",
    )
    monkeypatch.setattr(config, "CURRENT_CHAT_PATH", chat_file)

    prompt, messages, _loaded_ok = chat_store.load_current_chat_with_status()
    assert prompt == "Custom prompt"
    assert len(messages) == 1
    assert messages[0]["content"] == "Custom prompt"


def test_conftest_hermetic_isolation_active():
    # The autouse fixture must guarantee isolated directories
    assert config.DATA_DIR != Path.home() / ".w1x"
    assert config.CONFIG_FILE_PATH != Path.home() / ".w1x" / "config.json"
    assert config.CURRENT_CHAT_PATH != Path.home() / ".w1x" / "current-chat.json"
    assert config.FACTS_PATH != Path.home() / ".w1x" / "memory-facts.json"


def test_chat_store_quarantines_corrupted_json(tmp_path, monkeypatch):
    corrupted_chat = tmp_path / "current-chat.json"
    corrupted_chat.write_text("{\"broken_json\": ", encoding="utf-8")
    monkeypatch.setattr(config, "CURRENT_CHAT_PATH", corrupted_chat)

    prompt, messages, _loaded_ok = chat_store.load_current_chat_with_status()
    assert prompt == config.DEFAULT_SYSTEM_PROMPT
    assert len(messages) == 1

    corrupted_backups = list(tmp_path.glob("current-chat.corrupted.*.json"))
    assert len(corrupted_backups) == 1


def test_save_current_chat_forks_to_session_file_on_concurrent_revision_conflict(tmp_path, monkeypatch):
    chat_file = tmp_path / "current-chat.json"
    chat_file.write_text(
        json.dumps(
            {
                "version": 1,
                "revision": "rev-initial",
                "system_prompt": config.DEFAULT_SYSTEM_PROMPT,
                "custom_system_prompt": False,
                "messages": [{"role": "user", "content": "общая база"}],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(config, "CURRENT_CHAT_PATH", chat_file)

    _, msgs_a, ok = chat_store.load_current_chat_with_status()
    assert ok is True

    # Simulate another running session updating current-chat.json with a newer revision
    session_b_payload = {
        "version": 1,
        "revision": "rev-session-b",
        "system_prompt": config.DEFAULT_SYSTEM_PROMPT,
        "custom_system_prompt": False,
        "messages": [
            {"role": "user", "content": "общая база"},
            {"role": "user", "content": "ход сессии B"},
        ],
    }
    chat_file.write_text(json.dumps(session_b_payload, ensure_ascii=False), encoding="utf-8")

    msgs_a.append({"role": "user", "content": "ход сессии A"})
    assert chat_store.save_current_chat(config.DEFAULT_SYSTEM_PROMPT, msgs_a) is True

    # Primary current-chat.json must still hold session B intact
    primary_data = json.loads(chat_file.read_text(encoding="utf-8"))
    assert primary_data["revision"] == "rev-session-b"
    assert [m["content"] for m in primary_data["messages"]] == ["общая база", "ход сессии B"]

    # Session A must have forked into a separate chat-session-*.json file and notified once
    conflict_path = chat_store.consume_conflict_notice()
    assert conflict_path is not None
    assert conflict_path.exists()
    assert conflict_path.parent == tmp_path
    assert conflict_path.name.startswith("chat-session-")
    assert chat_store.consume_conflict_notice() is None

    forked_data = json.loads(conflict_path.read_text(encoding="utf-8"))
    assert [m["content"] for m in forked_data["messages"]] == ["общая база", "ход сессии A"]


def test_chat_store_persists_per_turn_declined_antigravity_across_restart(tmp_path, monkeypatch):
    chat_file = tmp_path / "current-chat.json"
    monkeypatch.setattr(config, "CURRENT_CHAT_PATH", chat_file)

    messages = [
        {"role": "system", "content": config.DEFAULT_SYSTEM_PROMPT},
        {"role": "user", "content": "обычный вопрос"},
        {"role": "assistant", "content": "обычный ответ"},
        {"role": "user", "content": "без старшей модели", "allow_antigravity": False},
        {"role": "assistant", "content": "локальный ответ"},
    ]
    assert chat_store.save_current_chat(config.DEFAULT_SYSTEM_PROMPT, messages) is True

    raw_saved = json.loads(chat_file.read_text(encoding="utf-8"))["messages"]
    assert "allow_antigravity" not in raw_saved[0]
    assert raw_saved[2]["allow_antigravity"] is False

    sys_prompt, restored, ok = chat_store.load_current_chat_with_status()
    assert ok is True
    assert "allow_antigravity" not in restored[1]
    assert restored[3].get("allow_antigravity") is False

    seen_flags: list[bool] = []
    state = app.SessionState(model="demo", system_prompt=sys_prompt, messages=restored)
    monkeypatch.setattr(app, "wait_for_model_ready", lambda *a, **kw: None)
    monkeypatch.setattr(
        app,
        "generate_answer",
        lambda _m, _msgs, _think, *, allow_antigravity=True, **_kw: (
            seen_flags.append(allow_antigravity) or "повторный локальный ответ",
            None,
            False,
        ),
    )

    app._execute_chat_turn("", retrying=True, state=state)
    assert seen_flags == [False]


def test_chat_store_preserves_unsupported_version_and_forks_after_quarantine(tmp_path, monkeypatch):
    chat_file = tmp_path / "current-chat.json"
    v2_payload = {"version": 2, "messages": [{"role": "user", "content": "будущее"}]}
    chat_file.write_text(json.dumps(v2_payload, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(config, "CURRENT_CHAT_PATH", chat_file)

    _, msgs, ok = chat_store.load_current_chat_with_status()
    assert ok is False
    assert len(msgs) == 1
    assert json.loads(chat_file.read_text(encoding="utf-8"))["version"] == 2

    # P2-28: after quarantining a corrupted file, concurrent save from another window must trigger fork
    chat_file.write_text("{corrupt json", encoding="utf-8")
    _, _, ok_quarantined = chat_store.load_current_chat_with_status()
    assert ok_quarantined is True
    assert not chat_file.exists()

    other_window_payload = {
        "version": 1,
        "revision": "rev-window-b",
        "system_prompt": config.DEFAULT_SYSTEM_PROMPT,
        "custom_system_prompt": False,
        "messages": [{"role": "user", "content": "чат окна B"}],
    }
    chat_file.write_text(json.dumps(other_window_payload, ensure_ascii=False), encoding="utf-8")
    assert chat_store.save_current_chat(config.DEFAULT_SYSTEM_PROMPT, [{"role": "user", "content": "чат окна A"}]) is True
    assert json.loads(chat_file.read_text(encoding="utf-8"))["revision"] == "rev-window-b"
    assert chat_store.consume_conflict_notice() is not None


def test_chat_store_handles_corrupted_utf8_on_save_and_unique_export_names(tmp_path, monkeypatch):
    chat_file = tmp_path / "current-chat.json"
    chat_file.write_text(
        json.dumps({"version": 1, "revision": "r1", "messages": []}),
        encoding="utf-8",
    )
    monkeypatch.setattr(config, "CURRENT_CHAT_PATH", chat_file)
    monkeypatch.setattr(config, "CHAT_DIR", tmp_path / "chats")

    _, msgs, ok = chat_store.load_current_chat_with_status()
    assert ok is True
    chat_file.write_bytes(b"\xff\xfe\xfd{bad-utf8")
    assert chat_store.save_current_chat(config.DEFAULT_SYSTEM_PROMPT, [*msgs, {"role": "user", "content": "new"}]) is True
    forked = chat_store.consume_conflict_notice()
    assert forked is not None and forked.exists()

    p1 = chat_store.save_chat([{"role": "user", "content": "1"}], "")
    p2 = chat_store.save_chat([{"role": "user", "content": "2"}], "")
    assert p1 != p2
    assert p1.exists() and p2.exists()

"""Unit tests for prompt_toolkit key bindings, completion, and clipboard actions."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from prompt_toolkit.document import Document

from w1x.core.session import SessionState
from w1x.ui import prompts


def _fake_event(text: str = "", cursor: int | None = None, *, selection: bool = False):
    buf_data = {"text": text, "cursor": len(text) if cursor is None else cursor, "cut": 0, "inserted": []}

    class FakeBuffer:
        def __init__(self) -> None:
            self.selection_state = object() if selection else None
            self.suggestion = None
            self.complete_state = None
            self.validated = False

        @property
        def text(self) -> str:
            return buf_data["text"]

        @text.setter
        def text(self, value: str) -> None:
            buf_data["text"] = value

        @property
        def cursor_position(self) -> int:
            return buf_data["cursor"]

        @cursor_position.setter
        def cursor_position(self, value: int) -> None:
            buf_data["cursor"] = value

        @property
        def document(self) -> Document:
            return Document(text=buf_data["text"], cursor_position=buf_data["cursor"])

        def insert_text(self, value: str) -> None:
            buf_data["inserted"].append(value)
            pos = buf_data["cursor"]
            buf_data["text"] = buf_data["text"][:pos] + value + buf_data["text"][pos:]
            buf_data["cursor"] += len(value)

        def delete(self, count: int) -> None:
            pos = buf_data["cursor"]
            buf_data["text"] = buf_data["text"][:pos] + buf_data["text"][pos + count:]

        def delete_before_cursor(self, count: int) -> None:
            pos = buf_data["cursor"]
            buf_data["text"] = buf_data["text"][:max(0, pos - count)] + buf_data["text"][pos:]
            buf_data["cursor"] = max(0, pos - count)

        def cut_selection(self):
            buf_data["cut"] += 1
            self.selection_state = None
            return SimpleNamespace(text="selected")

        def copy_selection(self):
            return SimpleNamespace(text="copied")

        def exit_selection(self) -> None:
            self.selection_state = None

        def validate_and_handle(self) -> None:
            self.validated = True

        def apply_completion(self, comp) -> None:
            self.insert_text(comp.text)

    buf = FakeBuffer()
    exited: list[object] = []
    app = SimpleNamespace(
        current_buffer=buf,
        exit=lambda result=None, exception=None, style="": exited.append((result, exception, style)),
    )
    event = SimpleNamespace(current_buffer=buf, app=app, data="")
    return event, buf, buf_data, exited


def test_newline_and_exit_key_bindings() -> None:
    event, buf, data, exited = _fake_event("hi")
    event.data = "a\r\nb\rc"
    prompts.bracketed_paste_handler(event)
    assert data["inserted"] == ["a\nb\nc"]

    prompts.insert_line_ctrl_j(event)
    prompts.insert_line_ctrl_enter(event)
    prompts.insert_line_alt_enter(event)
    assert data["inserted"].count("\n") == 3

    prompts.exit_app_ctrl_q(event)
    assert exited == [("/exit", None, "")]


def test_submit_message_handles_completion_suggestion_shift_and_paste(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(prompts, "_windows_shift_is_pressed", lambda: False)
    monkeypatch.setattr(prompts, "_is_multiline_paste_event", lambda _e: False)

    # 1. Active completion wins
    ev, buf, data, _ = _fake_event("/")
    buf.complete_state = SimpleNamespace(current_completion=SimpleNamespace(text="help"))
    prompts.submit_message(ev)
    assert data["inserted"] == ["help"]

    # 2. Ghost suggestion accepted when not an exact command
    ev, buf, data, _ = _fake_event("/he")
    buf.suggestion = SimpleNamespace(text="lp")
    prompts.submit_message(ev)
    assert data["inserted"] == ["lp"]

    # 3. Shift held inserts newline
    monkeypatch.setattr(prompts, "_windows_shift_is_pressed", lambda: True)
    ev, buf, data, _ = _fake_event("line1")
    prompts.submit_message(ev)
    assert data["inserted"] == ["\n"]

    # 4. Paste burst inserts newline
    monkeypatch.setattr(prompts, "_windows_shift_is_pressed", lambda: False)
    monkeypatch.setattr(prompts, "_is_multiline_paste_event", lambda _e: True)
    ev, buf, data, _ = _fake_event("line1")
    prompts.submit_message(ev)
    assert data["inserted"] == ["\n"]


def test_undo_and_restore_prompt_uses_cancelled_or_persists_undo() -> None:
    state = SessionState("m", "sys", [{"role": "system", "content": "sys"}, {"role": "user", "content": "prev"}])
    state.set_cancelled_prompt("cancelled text")
    prompts.bind_session_state(state, persist_fn=lambda *_a: False)

    ev, buf, data, _ = _fake_event("")
    prompts.undo_and_restore_prompt(ev)
    assert data["text"] == "cancelled text"

    # Next Ctrl+S undoes the user turn and marks persist error when persist_fn returns False
    prompts.undo_and_restore_prompt(ev)
    assert data["text"] == "prev"
    assert state.last_persist_error is True


def test_delete_word_right_and_clipboard_bindings(monkeypatch: pytest.MonkeyPatch) -> None:
    copied: list[str] = []
    monkeypatch.setattr(prompts, "copy_to_clipboard", lambda text: copied.append(text))

    ev, _buf, data, _ = _fake_event("hello world", cursor=0)
    prompts.delete_word_right(ev)
    assert data["text"] != "hello world"

    ev_sel, _buf_sel, data_sel, _ = _fake_event("hello", selection=True)
    prompts.delete_word_right(ev_sel)
    assert data_sel["cut"] == 1

    ev_cut, _buf_cut, data_cut, _ = _fake_event("all text")
    prompts.cut_selection_to_clipboard(ev_cut)
    assert copied[-1] == "all text"
    assert data_cut["text"] == ""

    ev_copy, _buf_copy, _data_copy, _ = _fake_event("abc", selection=True)
    prompts.copy_selection_or_abort(ev_copy)
    assert copied[-1] == "copied"

    ev_abort, _buf_abort, _data_abort, exited_abort = _fake_event("abc", selection=False)
    prompts.copy_selection_or_abort(ev_abort)
    assert exited_abort == [(None, KeyboardInterrupt, "class:aborting")]

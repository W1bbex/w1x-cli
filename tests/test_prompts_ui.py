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


def test_slash_completer_and_autosuggest() -> None:
    completer = prompts.SlashCommandCompleter()
    assert list(completer.get_completions(Document("hello"), None)) == []
    assert list(completer.get_completions(Document("/he "), None)) == []
    comps = list(completer.get_completions(Document("/he"), None))
    assert any(c.text == "/help" for c in comps)

    suggester = prompts.SlashCommandAutoSuggest()
    assert suggester.get_suggestion(None, Document("hello")) is None
    assert suggester.get_suggestion(None, Document("/help")) is None
    assert suggester.get_suggestion(None, Document("/zzzz")) is None
    suggestion = suggester.get_suggestion(None, Document("/he"))
    assert suggestion is not None and suggestion.text == "lp"


def test_undo_and_restore_edge_cases() -> None:
    prompts.reset_prompt_state()
    ev, _buf, data, _ = _fake_event("")
    prompts.undo_and_restore_prompt(ev)
    assert data["text"] == ""

    empty_state = SessionState("m", "sys", [{"role": "system", "content": "sys"}])
    prompts.bind_session_state(empty_state)
    prompts.undo_and_restore_prompt(ev)
    assert data["text"] == ""

    persisted: list[tuple[str, int]] = []
    pair_state = SessionState(
        "m",
        "sys",
        [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "question"},
            {"role": "assistant", "content": "answer"},
        ],
    )
    prompts.bind_session_state(pair_state, persist_fn=lambda sp, msgs: persisted.append((sp, len(msgs))) or True)
    saved_binding = prompts.get_session_binding()
    prompts.restore_session_binding(saved_binding)
    prompts.undo_and_restore_prompt(ev)
    assert data["text"] == "question"
    assert persisted == [("sys", 1)]
    prompts.reset_paste_burst_state()
    prompts.reset_prompt_state()


def test_selection_paste_delete_and_error_bells(monkeypatch: pytest.MonkeyPatch) -> None:
    bells: list[str] = []
    ev, buf, data, _ = _fake_event("hello world", cursor=5)
    ev.app.output = SimpleNamespace(bell=lambda: bells.append("bell"))
    buf.start_selection = lambda selection_type=None: setattr(buf, "selection_state", selection_type)

    # select_all on empty vs non-empty
    ev_empty, _b_empty, data_empty, _ = _fake_event("")
    prompts.select_all_input(ev_empty)
    assert data_empty["cursor"] == 0
    prompts.select_all_input(ev)
    assert data["cursor"] == len("hello world")

    # cut active selection: clipboard failure rings bell, success cuts
    cut_calls = {"n": 0}
    buf_sel = SimpleNamespace(
        selection_state=object(),
        document=SimpleNamespace(text="hello", selection_ranges=lambda: [(0, 5)]),
        text="hello",
        cursor_position=5,
        cut_selection=lambda: cut_calls.__setitem__("n", cut_calls["n"] + 1),
        copy_selection=lambda: SimpleNamespace(text="sel"),
        exit_selection=lambda: None,
    )
    ev_sel = SimpleNamespace(app=SimpleNamespace(current_buffer=buf_sel, output=SimpleNamespace(bell=lambda: bells.append("bell"))))
    monkeypatch.setattr(prompts, "copy_to_clipboard", lambda _t: (_ for _ in ()).throw(RuntimeError("no clip")))
    prompts.cut_selection_to_clipboard(ev_sel)
    assert bells == ["bell"]
    assert cut_calls["n"] == 0
    prompts.copy_selection_or_abort(ev_sel)
    assert len(bells) == 2

    monkeypatch.setattr(prompts, "copy_to_clipboard", lambda _t: None)
    prompts.cut_selection_to_clipboard(ev_sel)
    assert cut_calls["n"] == 1

    # paste empty bells, non-empty normalizes CRLF
    monkeypatch.setattr(prompts, "read_clipboard_text", lambda: "")
    prompts.paste_clipboard(ev)
    assert len(bells) == 3
    monkeypatch.setattr(prompts, "read_clipboard_text", lambda: "a\r\nb\rc")
    prompts.paste_clipboard(ev)
    assert data["inserted"][-1] == "a\nb\nc"

    # delete / backspace / ctrl-w branches
    ev_del, _bd, data_del, _ = _fake_event("abcd", cursor=1)
    prompts.delete_or_clear_selection(ev_del)
    assert data_del["text"] == "acd"
    ev_dels, _bds, data_dels, _ = _fake_event("abcd", selection=True)
    prompts.delete_or_clear_selection(ev_dels)
    assert data_dels["cut"] == 1

    monkeypatch.setattr(prompts, "_windows_ctrl_is_pressed", lambda: False)
    ev_bs, _bbs, data_bs, _ = _fake_event("abcd", cursor=2)
    prompts.backspace_or_clear_selection(ev_bs)
    assert data_bs["text"] == "acd"
    monkeypatch.setattr(prompts, "_windows_ctrl_is_pressed", lambda: True)
    ev_cbs, _bcbs, data_cbs, _ = _fake_event("foo bar", cursor=7)
    prompts.backspace_or_clear_selection(ev_cbs)
    assert data_cbs["text"] == "foo "
    ev_dwl, _bdwl, data_dwl, _ = _fake_event("foo bar", selection=True)
    prompts.delete_word_left(ev_dwl)
    assert data_dwl["cut"] == 1
    ev_dwl2, _bdwl2, data_dwl2, _ = _fake_event("foo bar", cursor=7)
    prompts.delete_word_left(ev_dwl2)
    assert data_dwl2["text"] == "foo "


def test_format_prompt_session_proxy_and_win32_patch_error(monkeypatch: pytest.MonkeyPatch, caplog) -> None:
    import logging

    from prompt_toolkit.formatted_text import HTML

    assert prompts._format_prompt_for_input("") == ""
    assert prompts._format_prompt_for_input(HTML("<b>Hi</b>")) == "Hi"
    monkeypatch.setattr(prompts, "to_plain_text", lambda _x: (_ for _ in ()).throw(ValueError("bad")))
    assert prompts._format_prompt_for_input("fallback") == "fallback"

    proxy_none = prompts._SessionProxy(lambda: None)
    with pytest.raises(RuntimeError, match="PromptSession недоступен"):
        _ = proxy_none.some_attr
    monkeypatch.setattr("builtins.input", lambda _p="": "typed")
    assert proxy_none.prompt("q") == "typed"

    class NoConsoleScreenBufferError(Exception):
        pass

    proxy_err = prompts._SessionProxy(
        lambda: SimpleNamespace(prompt=lambda *_a, **_kw: (_ for _ in ()).throw(NoConsoleScreenBufferError()))
    )
    assert proxy_err.prompt("q") == "typed"

    proxy_boom = prompts._SessionProxy(
        lambda: SimpleNamespace(prompt=lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom")))
    )
    with pytest.raises(RuntimeError, match="boom"):
        proxy_boom.prompt("q")

    monkeypatch.setattr(prompts.os, "name", "nt")
    monkeypatch.setattr(prompts._PROMPT_STATE, "win32_patch_installed", False)
    monkeypatch.setitem(__import__("sys").modules, "prompt_toolkit.input.win32", None)
    with caplog.at_level(logging.DEBUG, logger="w1x"):
        prompts.install_win32_key_bindings()
    assert any("Failed to install Win32 key bindings" in rec.message for rec in caplog.records)

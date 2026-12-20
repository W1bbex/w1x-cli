"""Тесты конфигурации, slash-команд, SessionState, мастера первого запуска и CLI-режима."""


import json

import pytest

import w1x.ui.app as w1x_app
from w1x import config


def test_dispatch_slash_command_syncs_session_state_after_config(monkeypatch):
    from w1x.ui import commands

    state = w1x_app.SessionState(
        model="old-model",
        system_prompt="sys",
        messages=[],
        think_mode=False,
        stats_enabled=False,
    )

    new_cfg = {
        "default_model": "new-configured-model",
        "stats_enabled": True,
    }

    deps = commands.CommandDeps(
        interactive_config_menu_fn=lambda: None,
        load_user_config_fn=lambda: new_cfg,
        reset_all_models_fn=lambda **_kw: None,
        start_background_preload_fn=lambda _: None,
        print_header_fn=lambda _: None,
    )

    handled = commands.dispatch_slash_command("/config", "", state, deps=deps)
    assert handled is True
    assert state.model == "new-configured-model"
    assert state.stats_enabled is True


def test_execute_chat_turn_handles_keyboard_interrupt(monkeypatch):
    state = w1x_app.SessionState(
        model="test-model",
        system_prompt="sys",
        messages=[{"role": "system", "content": "sys"}],
        think_mode=False,
        stats_enabled=False,
        last_response="",
    )

    def fake_wait(model, **_kw):
        raise KeyboardInterrupt()

    monkeypatch.setattr(w1x_app, "wait_for_model_ready", fake_wait)

    # Should catch KeyboardInterrupt, mark interrupted, pop user message, and set cancelled_prompt
    w1x_app._execute_chat_turn("cancelled prompt text", retrying=False, state=state)

    assert len(state.messages) == 1
    assert state.messages[0]["role"] == "system"
    assert state.cancelled_prompt == "cancelled prompt text"


def test_session_state_encapsulation():
    state = w1x_app.SessionState(
        model="demo-model",
        system_prompt="system instruction",
        messages=[{"role": "system", "content": "system instruction"}],
    )

    assert state.system_prompt == "system instruction"

    # User turn and cancelled prompt handling
    state.set_cancelled_prompt("draft query")
    assert state.cancelled_prompt == "draft query"
    assert state.pop_cancelled_prompt() == "draft query"
    assert state.cancelled_prompt == ""

    # Adding messages through state methods
    state.append_user_message("Test user question")
    assert len(state.messages) == 2
    assert state.messages[-1]["content"] == "Test user question"

    state.append_assistant_reply("Assistant answer", None)
    assert len(state.messages) == 3
    assert state.last_response == "Assistant answer"
    assert state.messages[-1]["content"] == "Assistant answer"

    # Undo turn
    assert state.undo_turn() is True
    assert len(state.messages) == 1
    assert state.last_response == ""

    # Reset context
    state.append_user_message("Another turn")
    state.reset_context()
    assert len(state.messages) == 1
    assert state.messages[0]["content"] == "system instruction"


def test_execute_chat_turn_retry_interrupt_resilience(monkeypatch):
    state = w1x_app.SessionState(
        model="demo",
        system_prompt="sys",
        messages=[
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "первый вопрос"},
            {"role": "assistant", "content": "первый ответ"},
        ],
        last_response="первый ответ",
    )
    monkeypatch.setattr(w1x_app, "wait_for_model_ready", lambda *a, **kw: None)
    monkeypatch.setattr(
        w1x_app,
        "generate_answer",
        lambda *a, **kw: ("", None, True),
    )

    w1x_app._execute_chat_turn("", retrying=True, state=state)
    assert [m["role"] for m in state.messages] == ["system", "user", "assistant"]
    assert state.messages[1]["content"] == "первый вопрос"
    assert state.messages[2]["content"] == "первый ответ"
    assert state.last_response == "первый ответ"

    state_unanswered = w1x_app.SessionState(
        model="demo",
        system_prompt="sys",
        messages=[
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "отменённый вопрос"},
        ],
    )
    w1x_app._execute_chat_turn("", retrying=True, state=state_unanswered)
    assert not state_unanswered.pop_cancelled_prompt()
    assert [m["role"] for m in state_unanswered.messages] == ["system", "user"]

    monkeypatch.setattr(
        w1x_app,
        "generate_answer",
        lambda *a, **kw: ("новый ответ", None, False),
    )
    w1x_app._execute_chat_turn("новый вопрос", retrying=False, state=state_unanswered)
    assert [m["role"] for m in state_unanswered.messages] == ["system", "user", "assistant"]
    assert state_unanswered.messages[1]["content"] == "новый вопрос"
    assert state_unanswered.messages[2]["content"] == "новый ответ"


def test_session_state_pop_cancelled_prompt():
    state = w1x_app.SessionState(model="demo", system_prompt="sys", messages=[])
    state.set_cancelled_prompt("prompt to restore")
    assert state.cancelled_prompt == "prompt to restore"

    popped = state.pop_cancelled_prompt()
    assert popped == "prompt to restore"
    assert state.cancelled_prompt == ""
    assert state.pop_cancelled_prompt() == ""


def test_execute_chat_turn_retry_preserves_saved_pair_on_exception(tmp_path, monkeypatch):
    from w1x.storage import chat_store

    chat_file = tmp_path / "current-chat.json"
    monkeypatch.setattr(config, "CURRENT_CHAT_PATH", chat_file)
    initial_messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "вопрос 1"},
        {"role": "assistant", "content": "ответ 1"},
    ]
    assert chat_store.save_current_chat("sys", initial_messages) is True
    saved_before = chat_file.read_text(encoding="utf-8")

    state = w1x_app.SessionState(
        model="demo",
        system_prompt="sys",
        messages=list(initial_messages),
        last_response="ответ 1",
    )
    monkeypatch.setattr(w1x_app, "wait_for_model_ready", lambda *a, **kw: None)
    monkeypatch.setattr(
        w1x_app,
        "generate_answer",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("ollama down")),
    )

    w1x_app._execute_chat_turn("", retrying=True, state=state)

    assert state.messages == initial_messages
    assert state.last_response == "ответ 1"
    assert chat_file.read_text(encoding="utf-8") == saved_before


def test_execute_chat_turn_retry_preserves_saved_pair_on_empty_response(tmp_path, monkeypatch):
    from w1x.storage import chat_store

    chat_file = tmp_path / "current-chat.json"
    monkeypatch.setattr(config, "CURRENT_CHAT_PATH", chat_file)
    initial_messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "вопрос 1"},
        {"role": "assistant", "content": "ответ 1"},
    ]
    assert chat_store.save_current_chat("sys", initial_messages) is True

    state = w1x_app.SessionState(
        model="demo",
        system_prompt="sys",
        messages=list(initial_messages),
        last_response="ответ 1",
    )
    monkeypatch.setattr(w1x_app, "wait_for_model_ready", lambda *a, **kw: None)
    monkeypatch.setattr(w1x_app, "generate_answer", lambda *_a, **_kw: ("", None, False))

    w1x_app._execute_chat_turn("", retrying=True, state=state)

    assert state.messages == initial_messages
    assert state.last_response == "ответ 1"
    loaded_msgs = json.loads(chat_file.read_text(encoding="utf-8"))["messages"]
    assert loaded_msgs == initial_messages[1:]


def test_execute_chat_turn_retry_replaces_pair_only_after_success(tmp_path, monkeypatch):
    from w1x.storage import chat_store

    chat_file = tmp_path / "current-chat.json"
    monkeypatch.setattr(config, "CURRENT_CHAT_PATH", chat_file)
    initial_messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "вопрос 1"},
        {"role": "assistant", "content": "ответ 1"},
    ]
    assert chat_store.save_current_chat("sys", initial_messages) is True

    state = w1x_app.SessionState(
        model="demo",
        system_prompt="sys",
        messages=list(initial_messages),
        last_response="ответ 1",
    )
    seen_prompt_msgs: list[list[dict]] = []

    def fake_gen(_model, msgs, _think, **_kw):
        seen_prompt_msgs.append([dict(m) for m in msgs])
        return "ответ 2", None, False

    monkeypatch.setattr(w1x_app, "wait_for_model_ready", lambda *a, **kw: None)
    monkeypatch.setattr(w1x_app, "generate_answer", fake_gen)

    w1x_app._execute_chat_turn("", retrying=True, state=state)

    assert seen_prompt_msgs == [[{"role": "system", "content": "sys"}, {"role": "user", "content": "вопрос 1"}]]
    assert state.messages == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "вопрос 1"},
        {"role": "assistant", "content": "ответ 2"},
    ]
    assert state.last_response == "ответ 2"
    loaded_msgs = json.loads(chat_file.read_text(encoding="utf-8"))["messages"]
    assert loaded_msgs == [
        {"role": "user", "content": "вопрос 1"},
        {"role": "assistant", "content": "ответ 2"},
    ]


def test_retry_prioritizes_cancelled_prompt_over_previous_completed_turn(monkeypatch):
    state = w1x_app.SessionState(
        model="demo",
        system_prompt="sys",
        messages=[
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "первый вопрос"},
            {"role": "assistant", "content": "первый ответ"},
        ],
        last_response="первый ответ",
    )
    monkeypatch.setattr(w1x_app, "wait_for_model_ready", lambda *a, **kw: None)

    # Interrupt Turn 2: Turn 1 must stay untouched and Turn 2 stays in cancelled_prompt
    monkeypatch.setattr(
        w1x_app,
        "generate_answer",
        lambda *_a, **_kw: ("", None, True),
    )
    w1x_app._execute_chat_turn("второй отменённый вопрос", retrying=False, state=state)
    assert [m["content"] for m in state.messages] == ["sys", "первый вопрос", "первый ответ"]
    assert state.cancelled_prompt == "второй отменённый вопрос"

    # First /retry fails: Turn 1 must remain intact and cancelled prompt must stay queued for retry
    monkeypatch.setattr(
        w1x_app,
        "generate_answer",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("ollama down")),
    )
    w1x_app._execute_chat_turn("", retrying=True, state=state)
    assert [m["content"] for m in state.messages] == ["sys", "первый вопрос", "первый ответ"]
    assert state.cancelled_prompt == "второй отменённый вопрос"

    # Next /retry succeeds and appends Turn 2 after Turn 1 without overwriting Turn 1
    seen_prompts: list[list[dict]] = []

    def fake_gen(_model, msgs, _think, **_kw):
        seen_prompts.append([dict(m) for m in msgs])
        return "второй ответ", None, False

    monkeypatch.setattr(w1x_app, "generate_answer", fake_gen)
    w1x_app._execute_chat_turn("", retrying=True, state=state)

    assert [m["content"] for m in seen_prompts[0]] == [
        "sys",
        "первый вопрос",
        "первый ответ",
        "второй отменённый вопрос",
    ]
    assert [(m["role"], m["content"]) for m in state.messages] == [
        ("system", "sys"),
        ("user", "первый вопрос"),
        ("assistant", "первый ответ"),
        ("user", "второй отменённый вопрос"),
        ("assistant", "второй ответ"),
    ]


def test_retry_preserves_declined_antigravity_after_undo_and_cancelled_turn(monkeypatch):
    state = w1x_app.SessionState(
        model="demo",
        system_prompt="sys",
        messages=[{"role": "system", "content": "sys"}],
    )
    allow_flags: list[bool] = []
    monkeypatch.setattr(w1x_app, "wait_for_model_ready", lambda *a, **kw: None)

    def fake_gen(_model, _msgs, _think, *, allow_antigravity=True, **_kw):
        allow_flags.append(allow_antigravity)
        return f"ответ #{len(allow_flags)}", None, False

    monkeypatch.setattr(w1x_app, "generate_answer", fake_gen)

    # Turn 1 declined Antigravity, Turn 2 allowed it, then /undo removes Turn 2
    w1x_app._execute_chat_turn("вопрос 1 без agy", retrying=False, state=state, allow_antigravity=False)
    w1x_app._execute_chat_turn("вопрос 2 с agy", retrying=False, state=state, allow_antigravity=True)
    assert state.undo_turn() is True
    assert state.allow_antigravity_for_last_turn is False

    w1x_app._execute_chat_turn("", retrying=True, state=state)
    assert allow_flags == [False, True, False]

    # Confirmed Turn 1 with allow_antigravity=True must ALSO survive /undo of Turn 2
    state_allowed = w1x_app.SessionState(
        model="demo",
        system_prompt="sys",
        messages=[{"role": "system", "content": "sys"}],
    )
    allow_flags.clear()
    w1x_app._execute_chat_turn("вопрос A с согласием", retrying=False, state=state_allowed, allow_antigravity=True)
    w1x_app._execute_chat_turn("вопрос B без agy", retrying=False, state=state_allowed, allow_antigravity=False)
    assert state_allowed.undo_turn() is True
    assert state_allowed.allow_antigravity_for_last_turn is True
    w1x_app._execute_chat_turn("", retrying=True, state=state_allowed)
    assert allow_flags == [True, False, True]

    # Interrupted declined Turn 3 keeps allow_antigravity=False across /retry
    monkeypatch.setattr(w1x_app, "generate_answer", lambda *_a, **_kw: ("", None, True))
    w1x_app._execute_chat_turn("вопрос 3 отменён", retrying=False, state=state, allow_antigravity=False)
    assert state.allow_antigravity_for_last_turn is False

    retried_flags: list[bool] = []

    def fake_gen_after_cancel(_model, _msgs, _think, *, allow_antigravity=True, **_kw):
        retried_flags.append(allow_antigravity)
        return "ответ 3", None, False

    monkeypatch.setattr(w1x_app, "generate_answer", fake_gen_after_cancel)
    w1x_app._execute_chat_turn("", retrying=True, state=state)
    assert retried_flags == [False]


def test_retry_on_unanswered_saved_user_message_preserves_question_on_failure(monkeypatch):
    state = w1x_app.SessionState(
        model="demo",
        system_prompt="sys",
        messages=[
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "сохранённый вопрос без ответа"},
        ],
    )
    monkeypatch.setattr(w1x_app, "wait_for_model_ready", lambda *a, **kw: None)
    monkeypatch.setattr(
        w1x_app,
        "generate_answer",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("network error")),
    )
    w1x_app._execute_chat_turn("", retrying=True, state=state)
    assert [m["content"] for m in state.messages] == ["sys", "сохранённый вопрос без ответа"]

    monkeypatch.setattr(w1x_app, "generate_answer", lambda *_a, **_kw: ("   \n", None, False))
    w1x_app._execute_chat_turn("", retrying=True, state=state)
    assert [m["content"] for m in state.messages] == ["sys", "сохранённый вопрос без ответа"]


def test_interrupted_retry_keeps_saved_unanswered_question(monkeypatch):
    state = w1x_app.SessionState(
        model="demo", system_prompt="sys",
        messages=[{"role": "user", "content": "pending", "allow_antigravity": False}],
    )
    writes = []
    monkeypatch.setattr(w1x_app, "_persist_session_chat", lambda s: writes.append(list(s.messages)))
    monkeypatch.setattr(w1x_app, "wait_for_model_ready", lambda *a, **kw: None)

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(w1x_app, "generate_answer", interrupt)
    w1x_app._execute_chat_turn("", retrying=True, state=state)
    assert state.messages == [{"role": "user", "content": "pending", "allow_antigravity": False}]
    assert writes == []
    assert not state.cancelled_prompt


def test_retry_then_undo_restores_stats_for_remaining_reply(monkeypatch):
    state = w1x_app.SessionState(model="demo", system_prompt="sys", messages=[])
    prior, original, replacement = ({"output_tokens": n} for n in (1, 2, 3))
    state.append_user_message("first")
    state.append_assistant_reply("A", prior)
    state.append_user_message("second")
    state.append_assistant_reply("B", original)
    monkeypatch.setattr(w1x_app, "_persist_session_chat", lambda s: None)
    monkeypatch.setattr(w1x_app, "wait_for_model_ready", lambda *a, **kw: None)
    monkeypatch.setattr(w1x_app, "generate_answer", lambda *a, **k: ("B revised", replacement, False))
    w1x_app._execute_chat_turn("", retrying=True, state=state)
    assert state.last_stats == replacement
    assert state.undo_turn()
    assert state.last_response == "A"
    assert state.last_stats == prior


@pytest.mark.parametrize("mode", ["new", "retry_cancelled", "retry_replace", "retry_unanswered"])
@pytest.mark.parametrize("outcome", ["success", "interrupt", "error", "empty"])
def test_execute_chat_turn_transition_matrix(monkeypatch, mode, outcome):
    from w1x.core import session

    persisted_snapshots: list[list[dict]] = []
    monkeypatch.setattr(
        w1x_app,
        "_persist_session_chat",
        lambda st: persisted_snapshots.append([dict(m) for m in st.messages]) or True,
    )
    monkeypatch.setattr(w1x_app, "wait_for_model_ready", lambda *a, **kw: None)

    prior_stats = {"output_tokens": 11}
    old_stats = {"output_tokens": 22}
    new_stats = {"output_tokens": 33}

    state = session.SessionState(model="demo", system_prompt="sys", messages=[{"role": "system", "content": "sys"}])
    state.append_user_message("base-q", allow_antigravity=True)
    state.append_assistant_reply("base-a", prior_stats)

    retrying = mode != "new"
    prompt = ""
    allow_agy = False
    if mode == "new":
        prompt = "fresh-q"
        allow_agy = True
    elif mode == "retry_cancelled":
        state.set_cancelled_prompt("draft-q", allow_antigravity=False)
    elif mode == "retry_replace":
        state.append_user_message("replace-q", allow_antigravity=False)
        state.append_assistant_reply("old-a", old_stats)
    elif mode == "retry_unanswered":
        state.append_user_message("pending-q", allow_antigravity=True)

    def fake_generate(_model, _msgs, _think, *, allow_antigravity=False, **_kw):
        if outcome == "interrupt":
            raise KeyboardInterrupt
        if outcome == "error":
            raise RuntimeError("boom")
        if outcome == "empty":
            return "   ", None, False
        return "fresh-a", new_stats, False

    monkeypatch.setattr(w1x_app, "generate_answer", fake_generate)

    w1x_app._execute_chat_turn(prompt, retrying=retrying, state=state, allow_antigravity=allow_agy)

    contents = [(m["role"], m["content"]) for m in state.messages]
    if outcome == "success":
        assert len(persisted_snapshots) == 1
        assert not state.cancelled_prompt
        assert state.last_stats == new_stats
        if mode == "new":
            assert contents[-2:] == [("user", "fresh-q"), ("assistant", "fresh-a")]
            assert state.allow_antigravity_for_last_turn is True
        elif mode == "retry_cancelled":
            assert contents[-2:] == [("user", "draft-q"), ("assistant", "fresh-a")]
            assert state.allow_antigravity_for_last_turn is False
        elif mode == "retry_replace":
            assert contents[-2:] == [("user", "replace-q"), ("assistant", "fresh-a")]
            assert state.allow_antigravity_for_last_turn is False
        elif mode == "retry_unanswered":
            assert contents[-2:] == [("user", "pending-q"), ("assistant", "fresh-a")]
            assert state.allow_antigravity_for_last_turn is True

        assert state.undo_turn() is True
        assert state.last_response == "base-a"
        assert state.last_stats == prior_stats
    else:
        if mode == "new":
            assert len(persisted_snapshots) == 1
            assert contents == [("system", "sys"), ("user", "base-q"), ("assistant", "base-a")]
            assert state.cancelled_prompt == ("fresh-q" if outcome == "interrupt" else "")
            if outcome == "interrupt":
                assert state.allow_antigravity_for_last_turn is True
        elif mode == "retry_cancelled":
            assert persisted_snapshots == []
            assert contents == [("system", "sys"), ("user", "base-q"), ("assistant", "base-a")]
            assert state.cancelled_prompt == "draft-q"
            assert state.allow_antigravity_for_last_turn is False
        elif mode == "retry_replace":
            assert persisted_snapshots == []
            assert contents[-2:] == [("user", "replace-q"), ("assistant", "old-a")]
            assert state.last_stats == old_stats
            assert not state.cancelled_prompt
        elif mode == "retry_unanswered":
            assert persisted_snapshots == []
            assert contents[-1] == ("user", "pending-q")
            assert state.allow_antigravity_for_last_turn is True
            assert not state.cancelled_prompt


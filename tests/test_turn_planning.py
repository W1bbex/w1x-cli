from io import StringIO
from unittest.mock import Mock

import pytest
from rich.console import Console

from w1x.core.session import SessionState
from w1x.core.turn_planner import plan_chat_turn
from w1x.ui import commands


@pytest.mark.parametrize("retry", [True, False])
def test_planning_preserves_history_and_draft(retry):
    state = SessionState("demo", "sys", [{"role": "user", "content": "previous"}])
    state.set_cancelled_prompt("draft", allow_antigravity=True)
    plan = plan_chat_turn("next", retrying=retry, state=state)
    assert plan is not None
    assert plan.request_messages[-1]["content"] == ("draft" if retry else "next")
    assert state.messages == [{"role": "user", "content": "previous"}]
    assert state.cancelled_prompt == "draft"
    assert state.cancelled_allow_antigravity


@pytest.mark.parametrize("command", ["/new", "/clear", "/system", "/undo"])
def test_disabled_autosave_reports_memory_only(command):
    state = SessionState("demo", "sys", [{"role": "user", "content": "previous"}], chat_loaded_ok=False)
    buf = StringIO()
    save = Mock()
    deps = commands.CommandDeps(console=Console(file=buf, width=160))
    assert commands.dispatch_slash_command(command, "changed", state, save_chat_fn=save, deps=deps)
    save.assert_not_called()
    assert "только в памяти" in buf.getvalue()

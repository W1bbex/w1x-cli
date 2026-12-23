"""Тесты инструментов рабочего пространства, поиска, реестра и эскалации Antigravity."""
import shutil
import subprocess

from w1x.tools import antigravity, math_tool, python_runner, registry, search, workspace
from w1x.ui import presenter


def test_set_file_workspace_updates_owner_state(tmp_path):
    """Verify set_file_workspace updates workspace.ACTIVE_FILE_ROOT as single source of truth."""
    orig = workspace.get_file_workspace()
    try:
        workspace.set_file_workspace(str(tmp_path))
        assert workspace.get_file_workspace() == tmp_path.resolve()
        assert workspace._safe_workspace_path(".") == (tmp_path.resolve(), tmp_path.resolve())
    finally:
        if orig is None:
            workspace.clear_file_workspace()
        else:
            workspace.set_file_workspace(str(orig))


def test_ask_antigravity_kills_process_before_tempdir_cleanup_on_timeout(tmp_path, monkeypatch):
    events = []

    class FakeTempDir:
        def __init__(self, prefix="", ignore_cleanup_errors=False):
            self.path = tmp_path / "agy-temp"
            self.path.mkdir(exist_ok=True)

        def __enter__(self):
            return str(self.path)

        def __exit__(self, exc_type, exc, tb):
            events.append("tempdir_exit")
            return False

    class FakeProcess:
        def __init__(self):
            self.returncode = None
            self._killed = False

        def poll(self):
            return 0 if self._killed else None

        def communicate(self, timeout=None):
            if not self._killed:
                raise subprocess.TimeoutExpired(cmd="agy", timeout=timeout)
            events.append("reaped")
            return ("", "")

        def kill(self):
            self._killed = True
            events.append("killed")

    monkeypatch.setattr(antigravity.shutil, "which", lambda name, **_kw: "C:/fake/agy.exe")
    monkeypatch.setattr(antigravity.tempfile, "TemporaryDirectory", FakeTempDir)
    monkeypatch.setattr(antigravity.subprocess, "Popen", lambda *a, **kw: FakeProcess())

    res = antigravity.ask_antigravity("analyze project")
    assert res.startswith("ESCALATE_ERROR: Antigravity не ответила за")
    assert events.index("killed") < events.index("tempdir_exit")


def test_workspace_list_files_ignores_system_and_hidden_dirs(tmp_path, monkeypatch):
    root = tmp_path / "project"
    root.mkdir()
    (root / ".git").mkdir()
    (root / ".git" / "config").write_text("git config", encoding="utf-8")
    (root / ".venv").mkdir()
    (root / ".venv" / "bin.py").write_text("venv binary", encoding="utf-8")
    (root / "node_modules").mkdir()
    (root / "node_modules" / "pkg.js").write_text("pkg", encoding="utf-8")
    (root / "__pycache__").mkdir()
    (root / "__pycache__" / "c.pyc").write_text("cache", encoding="utf-8")
    (root / "main.py").write_text("print('hello')", encoding="utf-8")
    (root / "utils.py").write_text("def helper(): pass", encoding="utf-8")

    workspace.set_file_workspace(str(root))
    listing = workspace.list_project_files(".")
    assert "main.py" in listing
    assert "utils.py" in listing
    assert ".git" not in listing
    assert ".venv" not in listing
    assert "node_modules" not in listing
    assert "__pycache__" not in listing


def test_tools_none_argument_safety(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda _cmd: None)
    assert search.search_web(None) == "Ошибка: пустой поисковый запрос."
    assert math_tool.calculate_expression(None) == "Ошибка: выражение пустое или слишком длинное."
    assert python_runner.run_python_code(None, "purpose") == "Ошибка: модель передала пустой код."
    assert antigravity.ask_antigravity(None) == "ESCALATE_ERROR: задача для Antigravity пуста."


def test_project_files_not_in_direct_passthrough_tools():
    assert "project_files" not in registry.DIRECT_PASSTHROUGH_TOOLS
    assert "calculate_expression" in registry.DIRECT_PASSTHROUGH_TOOLS
    assert "ask_antigravity" in registry.DIRECT_PASSTHROUGH_TOOLS


def test_ask_antigravity_allows_permission_denied_in_successful_output(monkeypatch):
    class FakeProc:
        def __init__(self, rc: int, stdout: str, stderr: str):
            self.returncode = rc
            self._stdout = stdout
            self._stderr = stderr

        def communicate(self, timeout=None):
            return self._stdout, self._stderr

        def poll(self):
            return self.returncode

    monkeypatch.setattr(antigravity.shutil, "which", lambda cmd, **_kw: "agy")

    # 1. Successful run mentioning permission denied in text explanation
    monkeypatch.setattr(
        antigravity.subprocess,
        "Popen",
        lambda *args, **kwargs: FakeProc(0, "Fixing permission denied in Linux via chmod", ""),
    )
    res_ok = antigravity.ask_antigravity("how to fix permission denied?")
    assert "Fixing permission denied in Linux" in res_ok
    assert "ESCALATE_ERROR" not in res_ok

    # 2. Failed run with permission denied error
    monkeypatch.setattr(
        antigravity.subprocess,
        "Popen",
        lambda *args, **kwargs: FakeProc(1, "", "fatal: permission denied on socket"),
    )
    res_err = antigravity.ask_antigravity("run task")
    assert "ESCALATE_ERROR: Antigravity запросила запрещённое действие; доступ не выдан." == res_err


def test_project_files_handles_none_and_invalid_action():
    assert "Ошибка: action должен быть list или read" in workspace.project_files(None)  # type: ignore[arg-type]
    assert "Ошибка: action должен быть list или read" in workspace.project_files(123)   # type: ignore[arg-type]
    assert "Ошибка: action должен быть list или read" in workspace.project_files("invalid")


def test_workspace_rejects_dotfiles_and_env(tmp_path):
    workspace_dir = tmp_path / "my_project"
    workspace_dir.mkdir()
    env_file = workspace_dir / ".env"
    env_file.write_text("SECRET_KEY=12345", encoding="utf-8")
    git_dir = workspace_dir / ".git"
    git_dir.mkdir()
    git_config = git_dir / "config"
    git_config.write_text("[core]\nrepositoryformatversion = 0", encoding="utf-8")

    workspace.set_file_workspace(str(workspace_dir))
    assert "Ошибка доступа" in workspace.read_project_file(".env")
    assert "Ошибка доступа" in workspace.read_project_file(".git/config")


def test_antigravity_secret_mask_handles_hyphens():
    sample = "Keys: sk-proj-1234567890abcdef and sk-ant-api03-1234567890abcdef and ghp_1234567890abcdef"
    redacted = antigravity.redact_secrets(sample)
    assert "sk-proj" not in redacted
    assert "sk-ant" not in redacted
    assert "ghp_" not in redacted
    assert "[СЕКРЕТ СКРЫТ]" in redacted


def test_ask_antigravity_cancel_during_communicate_returns_cancel_message(monkeypatch):
    class FakeProc:
        pid = 99999
        returncode = 1

        def poll(self):
            return self.returncode

        def communicate(self, timeout=None):
            antigravity.cancel_active_agy()
            return "", "terminated"

        def kill(self):
            pass

    monkeypatch.setattr(antigravity.shutil, "which", lambda _, **_kw: "C:/fake/agy.exe")
    monkeypatch.setattr(antigravity.subprocess, "Popen", lambda *a, **kw: FakeProc())
    monkeypatch.setattr(antigravity, "_kill_process_tree", lambda _p: None)

    res = antigravity.ask_antigravity("analyze")
    assert res == "ESCALATE_ERROR: Antigravity отменена пользователем."


def test_is_explicit_agy_request_rejects_bare_mentions_and_questions():
    assert antigravity.is_explicit_agy_request("Что такое agy?") is False
    assert antigravity.is_explicit_agy_request("Как работает антигравити в этом CLI?") is False
    assert antigravity.is_explicit_agy_request("Когда стоит использовать antigravity?") is False
    assert antigravity.is_explicit_agy_request("agy помогает в сложных задачах") is False


def test_is_explicit_agy_request_rejects_negation_and_marks_declined():
    declined_samples = [
        "Не передавай это старшей модели, ответь сам",
        "Не передавай в agy, просто объясни",
        "Реши без антигравити",
        "Не спрашивай у antigravity про этот баг",
    ]
    for prompt in declined_samples:
        assert antigravity.is_explicit_agy_request(prompt) is False
        assert antigravity.is_agy_declined_in_text(prompt) is True
        assert antigravity.should_auto_escalate(prompt) is False


def test_is_explicit_agy_request_accepts_imperative_delegation():
    explicit_samples = [
        "Передай это в agy",
        "Передай задачу старшей модели",
        "Спроси у antigravity про архитектуру",
        "Эскалируй в антигравити",
        "Ask antigravity about this crash",
    ]
    for prompt in explicit_samples:
        assert antigravity.is_agy_declined_in_text(prompt) is False
        assert antigravity.is_explicit_agy_request(prompt) is True
        assert antigravity.should_auto_escalate(prompt) is True


def test_ask_antigravity_early_cancel_during_which_prevents_popen(monkeypatch):
    import threading

    entered_which = threading.Event()
    cancel_issued = threading.Event()
    popen_calls: list[object] = []
    worker_results: list[str] = []

    def slow_which(_cmd: str, **_kw) -> str:
        entered_which.set()
        assert cancel_issued.wait(timeout=2.0)
        return "C:/fake/agy.exe"

    def fail_popen(*args, **kwargs):
        popen_calls.append((args, kwargs))
        raise AssertionError("Popen must not run after early cancel")

    def simulated_spinner(_text, fn, on_interrupt=None):
        def _run():
            worker_results.append(fn())

        thread = threading.Thread(target=_run)
        thread.start()
        assert entered_which.wait(timeout=2.0)
        if callable(on_interrupt):
            on_interrupt()
        cancel_issued.set()
        thread.join(timeout=2.0)
        return worker_results[-1]

    monkeypatch.setattr(antigravity.shutil, "which", slow_which)
    monkeypatch.setattr(antigravity.subprocess, "Popen", fail_popen)
    monkeypatch.setattr(presenter, "run_with_spinner", simulated_spinner)

    res = presenter.run_agy_for_user("analyze project", [])
    assert not res.ok and res.cancelled is True
    assert res.to_tool_text() == "ESCALATE_ERROR: Antigravity отменена пользователем."
    assert popen_calls == []


def test_workspace_list_reports_oserror_instead_of_silent_omission(tmp_path, monkeypatch):
    root = tmp_path / "proj"
    root.mkdir()
    ok_file = root / "app.py"
    ok_file.write_text("print(1)\n", encoding="utf-8")
    broken_file = root / "locked.py"
    broken_file.write_text("print(2)\n", encoding="utf-8")

    workspace.set_file_workspace(str(root))
    orig_resolve = workspace.Path.resolve

    def flaky_resolve(self, *args, **kwargs):
        if self.name == "locked.py" and kwargs.get("strict"):
            raise PermissionError("access denied")
        return orig_resolve(self, *args, **kwargs)

    monkeypatch.setattr(workspace.Path, "resolve", flaky_resolve)
    listing = workspace.list_project_files(".")
    assert "app.py" in listing
    assert "Пропущено недоступных объектов: 1" in listing


def test_recent_context_for_agy_excludes_declined_turns():
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "разрешённый вопрос", "allow_antigravity": True},
        {"role": "assistant", "content": "разрешённый ответ"},
        {"role": "user", "content": "приватный вопрос без старшей модели", "allow_antigravity": False},
        {"role": "assistant", "content": "приватный ответ"},
        {"role": "user", "content": "текущая задача"},
    ]
    ctx = antigravity.recent_context_for_agy(messages)
    assert "разрешённый вопрос" in ctx
    assert "приватный вопрос" not in ctx
    assert "приватный ответ" not in ctx
    assert "текущая задача" in ctx


def test_prepare_agy_payload_redacts_and_run_agy_for_user_defaults_to_task_only(monkeypatch):
    prepared = antigravity.prepare_agy_payload(
        "проверь api_key=super_secret_token_1234",
        "user: previous message with ghp_1234567890abcdef1234",
    )
    assert "super_secret_token_1234" not in prepared.task
    assert "ghp_1234567890abcdef1234" not in prepared.context
    assert "[СЕКРЕТ СКРЫТ]" in prepared.prompt

    captured: list[tuple[str, str]] = []
    monkeypatch.setattr(
        presenter,
        "run_agy_task",
        lambda task, context="": captured.append((task, context)) or antigravity.AgyResult(ok=True, text="ответ agy"),
    )
    monkeypatch.setattr(presenter, "render_message", lambda *_a, **_kw: None)
    monkeypatch.setattr(presenter, "run_with_spinner", lambda _msg, fn, on_interrupt=None: fn())

    msgs = [
        {"role": "user", "content": "прошлый диалог"},
        {"role": "assistant", "content": "прошлый ответ"},
    ]
    assert presenter.run_agy_for_user("текущая задача", msgs) == antigravity.AgyResult(ok=True, text="ответ agy")
    assert presenter.run_agy_for_user("текущая задача", msgs, include_context=True) == antigravity.AgyResult(ok=True, text="ответ agy")
    assert captured[0] == ("текущая задача", "")
    assert captured[1][0] == "текущая задача"
    assert "прошлый диалог" in captured[1][1]


def test_prepare_agy_payload_truncation_and_format_output_fence_repair():
    prepared = antigravity.prepare_agy_payload("x" * 5000, "c" * 2000)
    assert prepared.trimmed is True
    assert "задача сокращена" in prepared.task
    assert len(prepared.prompt) <= antigravity.config.AGY_MAX_PROMPT_CHARS

    # Empty output and unclosed code fence truncation handling
    assert antigravity._format_agy_output("", "", 0, trimmed=False).ok is False
    huge_fenced = "```python\n" + ("print(1)\n" * 5000)
    res = antigravity._format_agy_output(huge_fenced, "", 0, trimmed=False)
    assert res.ok is True
    assert res.text.count("```") % 2 == 0
    assert "обрезан по лимиту" in res.text


def test_redact_secrets_covers_env_json_urls_and_runs_before_truncation():
    samples = [
        ("GITHUB_TOKEN=abcdefghijklmnop", "abcdefghijklmnop"),
        ("bot_token=1234567890:ABCdefGHIjklMNOpqrSTUvwxYZ123456789", "ABCdefGHIjklMNOpqrSTUvwxYZ"),
        ("DB_PASSWORD=supersecretpassword", "supersecretpassword"),
        ('{"api_key": "abcdefghijkl1234"}', "abcdefghijkl1234"),
        ("http://user:secretpass@proxy.local:8080", "secretpass"),
        ("https://api.example.com?key=abcdefghijkl1234", "abcdefghijkl1234"),
    ]
    for raw, secret in samples:
        redacted = antigravity.redact_secrets(raw)
        assert secret not in redacted, raw
        assert "[СЕКРЕТ СКРЫТ]" in redacted, raw

    ctx_messages = [
        {"role": "user", "content": "token=" + ("A" * 1250) + " " + ("x" * 1190)},
        {"role": "assistant", "content": None},
    ]
    ctx = antigravity.recent_context_for_agy(ctx_messages)
    assert "A" * 20 not in ctx
    assert "None" not in ctx

    err_res = antigravity._format_agy_output("", "token=" + ("Z" * 1300), 1, trimmed=False)
    assert err_res.ok is False
    assert "Z" * 20 not in err_res.error
    assert "[СЕКРЕТ СКРЫТ]" in err_res.error


def test_agy_negation_handles_english_and_russian_filler_words():
    declined_samples = [
        "don't ask agy about this",
        "don’t ask agy",
        "do not escalate to antigravity",
        "не используй, пожалуйста, antigravity",
        "не передавай этот файл в antigravity",
    ]
    for prompt in declined_samples:
        assert antigravity.is_agy_declined_in_text(prompt) is True, prompt
        assert antigravity.is_explicit_agy_request(prompt) is False, prompt
        assert antigravity.should_auto_escalate(prompt) is False, prompt


def test_safe_search_path_strips_cwd_and_spawn_releases_lock_during_popen(monkeypatch):
    import os

    monkeypatch.setenv("PATH", f".{os.pathsep}{os.pathsep}./{os.pathsep}C:\\bin")
    safe_path = antigravity._safe_search_path()
    parts = safe_path.split(os.pathsep)
    assert "." not in parts
    assert "./" not in parts
    assert "" not in parts
    assert "C:\\bin" in parts

    lock_held_during_popen: list[bool] = []

    class DummyProc:
        returncode = 0

        def poll(self):
            return 0

    def fake_popen(*_a, **_kw):
        acquired = antigravity._AGY_STATE.lock.acquire(blocking=False)
        lock_held_during_popen.append(not acquired)
        if acquired:
            antigravity._AGY_STATE.lock.release()
        return DummyProc()

    import threading

    monkeypatch.setattr(antigravity.subprocess, "Popen", fake_popen)
    antigravity.reset_agy_state()
    proc = antigravity._spawn_and_register_agy("agy.exe", "hi", {}, threading.Event())
    assert proc is not None
    assert lock_held_during_popen == [False]
    antigravity.reset_agy_state()


def test_python_runner_sanitizes_env_and_caps_output(monkeypatch):
    monkeypatch.setenv("W1X_TEST_SECRET_ENV", "top-secret-value")
    out = python_runner.execute_python_code(
        "import os; print(os.environ.get('W1X_TEST_SECRET_ENV', 'MISSING'))",
        "check env isolation",
        inputs=None,  # type: ignore[arg-type]
        confirm_fn=lambda _c, _p, inp: isinstance(inp, str),
    )
    assert "Код завершения: 0" in out
    assert "MISSING" in out
    assert "top-secret-value" not in out

    spam = python_runner.execute_python_code(
        "print('x' * 200000)",
        "check bounded output",
        confirm_fn=lambda _c, _p, _i: True,
    )
    assert "вывод обрезан" in spam
    assert len(spam) < 13_000

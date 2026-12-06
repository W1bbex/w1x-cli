"""Тесты инструментов рабочего пространства, поиска, реестра и эскалации Antigravity."""
import shutil
import subprocess

from w1x import config
from w1x.tools import antigravity, math_tool, python_runner, registry, search, workspace


def test_set_file_workspace_syncs_globals(tmp_path):
    """Verify set_file_workspace updates config.ACTIVE_FILE_ROOT as single source of truth."""
    orig = getattr(config, "ACTIVE_FILE_ROOT", None)
    try:
        workspace.set_file_workspace(str(tmp_path))
        assert config.ACTIVE_FILE_ROOT == tmp_path.resolve()
        assert workspace._safe_workspace_path(".") == tmp_path.resolve()
    finally:
        config.ACTIVE_FILE_ROOT = orig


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

    monkeypatch.setattr(antigravity.shutil, "which", lambda name: "C:/fake/agy.exe")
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

    monkeypatch.setattr(config, "ACTIVE_FILE_ROOT", root)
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

    monkeypatch.setattr(antigravity.shutil, "which", lambda cmd: "agy")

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
    redacted = antigravity._redact_secrets(sample)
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

    monkeypatch.setattr(antigravity.shutil, "which", lambda _: "C:/fake/agy.exe")
    monkeypatch.setattr(antigravity.subprocess, "Popen", lambda *a, **kw: FakeProc())
    monkeypatch.setattr(antigravity, "_kill_process_tree", lambda _p: None)

    res = antigravity.ask_antigravity("analyze")
    assert res == "ESCALATE_ERROR: Antigravity отменена пользователем."

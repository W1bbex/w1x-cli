"""Interactive Python code testing launcher in a separate CMD window."""
from __future__ import annotations

import ast
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

from ..types import ChatMessage
from .terminal import console, render_message
from .testpy_runner import has_explicit_top_call as has_explicit_top_call


def is_valid_python(code_str: str) -> bool:
    """Return True if the string parses as valid, meaningful Python code."""
    cleaned = code_str.strip()
    if not cleaned:
        return False
    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    if len(lines) <= 2 and any(
        lines[0].lower().startswith(cmd)
        for cmd in ("python ", "python3 ", "py ", "pip ", "cd ", "npm ", "git ")
    ):
        return False
    try:
        tree = ast.parse(cleaned)
        has_logic = any(
            isinstance(
                node,
                (
                    ast.FunctionDef,
                    ast.AsyncFunctionDef,
                    ast.ClassDef,
                    ast.For,
                    ast.While,
                    ast.If,
                    ast.Assign,
                    ast.Expr,
                ),
            )
            for node in ast.walk(tree)
        )
        return has_logic
    except (SyntaxError, ValueError):
        return False


_UNFENCED_START_RE = re.compile(
    r"^\s*(?:def\s|import\s|from\s|class\s|if\s|for\s|while\s|try:|#|print\(|input\(|[a-zA-Z_]\w*\s*=\s*\S)"
)
_UNFENCED_CONT_RE = re.compile(r"^\s*(?:elif\s|else\s*:|except\b|finally\s*:)")


def _inspect_fenced_blocks(content: str) -> tuple[str, str | None] | None:
    blocks = list(re.finditer(r"```([a-zA-Z0-9_-]*)[ \t]*\r?\n([\s\S]*?)```", content))
    explicit_py_blocks: list[str] = []
    plain_blocks: list[str] = []
    for match in reversed(blocks):
        lang = match.group(1).strip().lower()
        if lang and lang not in {"python", "py", "python3"}:
            continue
        candidate = match.group(2).strip()
        (explicit_py_blocks if lang in {"python", "py", "python3"} else plain_blocks).append(candidate)

    for candidate in explicit_py_blocks:
        if is_valid_python(candidate):
            return candidate, None
        if candidate:
            try:
                ast.parse(candidate)
            except (SyntaxError, ValueError) as err:
                lineno = getattr(err, "lineno", None)
                msg = getattr(err, "msg", None) or str(err)
                return "", (f"строка {lineno}: {msg}" if lineno else msg)

    for candidate in plain_blocks:
        if is_valid_python(candidate):
            return candidate, None
    return None


def _extract_unfenced_candidate(content: str) -> str:
    unfenced = re.sub(r"```[\s\S]*?```", "", content)
    candidates: list[str] = []
    current_chunk: list[str] = []

    def _flush() -> None:
        if not current_chunk:
            return
        chunk_text = "\n".join(current_chunk).strip()
        if is_valid_python(chunk_text):
            candidates.append(chunk_text)
        current_chunk.clear()

    for line in unfenced.splitlines():
        starts = bool(_UNFENCED_START_RE.match(line))
        continues = bool(
            current_chunk
            and (
                _UNFENCED_CONT_RE.match(line)
                or line.startswith(("    ", "\t"))
                or line.strip() == ""
                or line.strip().startswith("#")
            )
        )
        if starts or continues:
            current_chunk.append(line)
        else:
            _flush()
    _flush()
    return max(candidates, key=len) if candidates else ""


def inspect_latest_python_code(messages: Sequence[ChatMessage]) -> tuple[str, str | None]:
    """Find the latest Python block in assistant replies or return SyntaxError."""
    for message in reversed(messages):
        if message.get("role") != "assistant":
            continue
        content = str(message.get("content") or "")
        fenced = _inspect_fenced_blocks(content)
        if fenced is not None:
            return fenced
        unfenced = _extract_unfenced_candidate(content)
        if unfenced:
            return unfenced, None
    return "", None


def _stop_child_process(child_proc: subprocess.Popen[bytes] | None) -> None:
    if child_proc is None or child_proc.poll() is not None:
        return
    try:
        child_proc.wait(timeout=0.5)
        return
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        child_proc.terminate()
        child_proc.wait(timeout=2)
    except (OSError, subprocess.SubprocessError):
        try:
            child_proc.kill()
            child_proc.wait(timeout=2)
        except (OSError, subprocess.SubprocessError):
            pass


def _read_text_quietly(path: Path) -> str:
    if not path.exists():
        return ""
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""


def _resolve_runner_exit_code(proc_returncode: int, exit_code_file: Path) -> int:
    # 0xC000013A: user closed CMD window via [X]
    ctrl_close_codes = {3221225786, -1073741510}
    if proc_returncode != 0 and not (sys.platform == "win32" and proc_returncode in ctrl_close_codes):
        return proc_returncode
    raw_code = _read_text_quietly(exit_code_file)
    if not raw_code:
        return 1
    try:
        return int(raw_code)
    except ValueError:
        return 1


def _print_runner_intro() -> None:
    console.print()
    if sys.platform == "win32":
        render_message("Открываю отдельное окно CMD для тестирования…", role="tool")
        console.print("[dim]Окно открыто. Протестируйте программу и завершите её для возврата в чат.[/dim]")
    else:
        render_message("Запускаю интерактивное тестирование…", role="tool")
        console.print("[dim]Протестируйте программу и завершите её для возврата в чат.[/dim]")
    console.print("[dim]⚠ Код выполняется локально в окружении пользователя (без песочницы).[/dim]")


def run_interactive_python_test(
    code: str,
    *,
    spawn_new_console: bool | None = None,
) -> tuple[int, str]:
    """Launch interactive Python testing in a separate console window."""
    temp_dir = Path(tempfile.mkdtemp(prefix="w1x-testpy-"))
    script_file = temp_dir / "user_script.py"
    runner_file = temp_dir / "runner.py"
    log_file = temp_dir / "session_log.txt"
    exit_code_file = temp_dir / "exit_code.txt"

    use_new_console = (sys.platform == "win32") if spawn_new_console is None else spawn_new_console
    creation_flags = getattr(subprocess, "CREATE_NEW_CONSOLE", 0) if use_new_console else 0
    try:
        runner_code = Path(__file__).with_name("testpy_runner.py").read_text(encoding="utf-8")
        script_file.write_text(code, encoding="utf-8")
        runner_file.write_text(runner_code, encoding="utf-8")
        _print_runner_intro()
        child_proc: subprocess.Popen[bytes] | None = None
        try:
            child_proc = subprocess.Popen([sys.executable, str(runner_file)], creationflags=creation_flags)
            proc_returncode = child_proc.wait()
        except KeyboardInterrupt:
            _stop_child_process(child_proc)
            partial_log = _read_text_quietly(log_file)
            marker = "[Тестирование прервано пользователем по Ctrl+C]"
            return 130, (f"{partial_log}\n\n{marker}" if partial_log else marker)
        except OSError as err:
            return 1, f"[Не удалось запустить процесс: {err}]"
        return _resolve_runner_exit_code(proc_returncode, exit_code_file), _read_text_quietly(log_file)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

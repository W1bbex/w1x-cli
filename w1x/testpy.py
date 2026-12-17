"""Модуль интерактивного запуска и отладки Python-кода в отдельном окне терминала CMD."""
import ast
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

from ._testpy_runner import has_explicit_top_call as has_explicit_top_call
from .terminal import console, render_message
from .types import ChatMessage

_DEFAULT_SUBPROCESS_RUN = subprocess.run


def is_valid_python(code_str: str) -> bool:
    """Проверить, является ли строка валидным и осмысленным Python-кодом."""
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


def inspect_latest_python_code(messages: Sequence[ChatMessage]) -> tuple[str, str | None]:
    """Найти последний Python-блок из ответов ассистента или вернуть причину SyntaxError."""
    for message in reversed(messages):
        if message.get("role") != "assistant":
            continue
        content = str(message.get("content") or "")

        # 1. Ищем блоки в тройных кавычках ``` ... ``` (приоритет явным Python-блокам перед безымянными)
        blocks = list(re.finditer(r"```([a-zA-Z0-9_-]*)[ \t]*\r?\n([\s\S]*?)```", content))
        explicit_py_blocks: list[str] = []
        plain_blocks: list[str] = []
        for match in reversed(blocks):
            lang = match.group(1).strip().lower()
            if lang and lang not in {"python", "py", "python3"}:
                continue
            candidate = match.group(2).strip()
            if lang in {"python", "py", "python3"}:
                explicit_py_blocks.append(candidate)
            else:
                plain_blocks.append(candidate)

        for candidate in explicit_py_blocks:
            if is_valid_python(candidate):
                return candidate, None
            if candidate:
                try:
                    ast.parse(candidate)
                except (SyntaxError, ValueError) as err:
                    lineno = getattr(err, "lineno", None)
                    msg = getattr(err, "msg", None) or str(err)
                    detail = f"строка {lineno}: {msg}" if lineno else msg
                    return "", detail

        for candidate in plain_blocks:
            if is_valid_python(candidate):
                return candidate, None

        # 2. Если тройных кавычек нет, ищем непрерывный блок кода по ключевым словам вне fenced-блоков
        unfenced_content = re.sub(r"```[\s\S]*?```", "", content)
        lines = unfenced_content.splitlines()
        code_candidates: list[str] = []
        current_chunk: list[str] = []
        for line in lines:
            if re.match(
                r"^\s*(?:def\s|import\s|from\s|class\s|if\s|for\s|while\s|try:|#|print\(|input\(|[a-zA-Z_]\w*\s*=\s*\S)",
                line,
            ) or (
                current_chunk
                and (
                    re.match(r"^\s*(?:elif\s|else\s*:|except\b|finally\s*:)", line)
                    or line.startswith("    ")
                    or line.startswith("\t")
                    or line.strip() == ""
                    or line.strip().startswith("#")
                )
            ):
                current_chunk.append(line)
            else:
                if current_chunk:
                    chunk_text = "\n".join(current_chunk).strip()
                    if is_valid_python(chunk_text):
                        code_candidates.append(chunk_text)
                    current_chunk = []
        if current_chunk:
            chunk_text = "\n".join(current_chunk).strip()
            if is_valid_python(chunk_text):
                code_candidates.append(chunk_text)

        if code_candidates:
            return max(code_candidates, key=len), None

    return "", None


def extract_latest_python_code(messages: Sequence[ChatMessage]) -> str:
    """Извлечь последний реальный блок Python-кода из ответов ассистента."""
    code, _ = inspect_latest_python_code(messages)
    return code


def run_interactive_python_test(code: str) -> tuple[int, str]:
    """Запустить интерактивное тестирование Python-кода в отдельном окне CMD."""
    temp_dir = Path(tempfile.mkdtemp(prefix="w1x-testpy-"))
    script_file = temp_dir / "user_script.py"
    runner_file = temp_dir / "runner.py"
    log_file = temp_dir / "session_log.txt"
    exit_code_file = temp_dir / "exit_code.txt"

    runner_code = Path(__file__).with_name("_testpy_runner.py").read_text(encoding="utf-8")
    creation_flags = (
        getattr(subprocess, "CREATE_NEW_CONSOLE", 0)
        if sys.platform == "win32" and not os.environ.get("PYTEST_CURRENT_TEST")
        else 0
    )
    exit_code = 0
    log_content = ""
    try:
        script_file.write_text(code, encoding="utf-8")
        runner_file.write_text(runner_code, encoding="utf-8")

        console.print()
        if sys.platform == "win32":
            render_message("Открываю отдельное окно CMD для тестирования…", role="tool")
            console.print("[dim]Окно открыто. Протестируйте программу и завершите её для возврата в чат.[/dim]")
        else:
            render_message("Запускаю интерактивное тестирование…", role="tool")
            console.print("[dim]Протестируйте программу и завершите её для возврата в чат.[/dim]")
        console.print("[dim]⚠ Код выполняется локально в окружении пользователя (без песочницы).[/dim]")

        proc_returncode = 0
        child_proc: subprocess.Popen[bytes] | None = None
        try:
            if subprocess.run is not _DEFAULT_SUBPROCESS_RUN:
                completed = subprocess.run(
                    [sys.executable, str(runner_file)],
                    creationflags=creation_flags,
                    check=False,
                )
                proc_returncode = completed.returncode
            else:
                child_proc = subprocess.Popen(
                    [sys.executable, str(runner_file)],
                    creationflags=creation_flags,
                )
                proc_returncode = child_proc.wait()
        except KeyboardInterrupt:
            if child_proc is not None and child_proc.poll() is None:
                try:
                    child_proc.wait(timeout=0.5)
                except Exception:
                    try:
                        child_proc.terminate()
                        child_proc.wait(timeout=2)
                    except Exception:
                        try:
                            child_proc.kill()
                            child_proc.wait(timeout=2)
                        except Exception:
                            pass
            exit_code = 130
            partial_log = ""
            if log_file.exists():
                try:
                    partial_log = log_file.read_text(encoding="utf-8", errors="replace").strip()
                except Exception:
                    partial_log = ""
            marker = "[Тестирование прервано пользователем по Ctrl+C]"
            log_content = f"{partial_log}\n\n{marker}" if partial_log else marker
            return exit_code, log_content
        except OSError as err:
            exit_code = 1
            log_content = f"[Не удалось запустить процесс: {err}]"
            return exit_code, log_content

        # 0xC000013A (3221225786 / -1073741510): пользователь закрыл окно CMD крестиком [X]
        ctrl_close_codes = {3221225786, -1073741510}
        if (proc_returncode == 0 or (sys.platform == "win32" and proc_returncode in ctrl_close_codes)) and exit_code_file.exists():
            try:
                exit_code = int(exit_code_file.read_text(encoding="utf-8").strip())
            except Exception:
                exit_code = 1
        elif proc_returncode != 0:
            exit_code = proc_returncode
        elif exit_code_file.exists():
            try:
                exit_code = int(exit_code_file.read_text(encoding="utf-8").strip())
            except Exception:
                exit_code = 1
        else:
            exit_code = 1

        if log_file.exists():
            try:
                log_content = log_file.read_text(encoding="utf-8", errors="replace").strip()
            except Exception:
                log_content = ""
    finally:
        try:
            shutil.rmtree(temp_dir, ignore_errors=True)
        except Exception:
            pass

    return exit_code, log_content

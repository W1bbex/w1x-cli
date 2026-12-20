"""Local Python execution tool with mandatory caller-supplied confirmation callback."""
from __future__ import annotations

import subprocess
import sys
import tempfile
from collections.abc import Callable


def _format_python_outcome(return_code: int, stdout: str, stderr: str) -> str:
    parts = [f"Код завершения: {return_code}"]
    if stdout:
        parts.append(f"stdout:\n{stdout}")
    if stderr:
        parts.append(f"stderr:\n{stderr}")
    if not stdout and not stderr:
        parts.append(
            "Программа завершилась успешно (код 0), но в stdout ничего не выведено "
            "(код выполнился без ошибок, но без явного вызова print())."
            if return_code == 0
            else "Программа завершилась с ошибкой (код != 0) без вывода в stdout."
        )
    return "\n\n".join(parts)


def execute_python_code(
    code: str,
    purpose: str,
    inputs: str = "",
    *,
    confirm_fn: Callable[[str, str, str], bool] | None = None,
) -> str:
    """Validate, confirm via confirm_fn (fail-closed), and run a Python snippet."""
    code = str("" if code is None else code).strip()
    if not code:
        return "Ошибка: модель передала пустой код."
    if len(code) > 8000:
        return "Ошибка: код длиннее 8000 символов и не будет запущен."
    purpose = " ".join(str(purpose or "").split())
    if not purpose:
        return "Ошибка: модель не объяснила, зачем ей запускать Python-код."
    if confirm_fn is None or not confirm_fn(code, purpose, inputs):
        return "Пользователь отказался запускать код."

    has_inputs = inputs is not None and str(inputs) != ""
    raw_inputs = str(inputs)
    stdin_payload = (raw_inputs if raw_inputs.endswith("\n") else raw_inputs + "\n").encode("utf-8")
    with tempfile.TemporaryDirectory(prefix="ollama-python-", ignore_cleanup_errors=True) as temp_dir:
        try:
            completed = subprocess.run(
                [sys.executable, "-I", "-X", "utf8", "-c", code],
                input=stdin_payload if has_inputs else None,
                stdin=None if has_inputs else subprocess.DEVNULL,
                cwd=temp_dir,
                capture_output=True,
                timeout=10,
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except subprocess.TimeoutExpired as error:
            stdout_err = (
                (error.stdout.decode("utf-8", errors="replace") if error.stdout else "")
                + (error.stderr.decode("utf-8", errors="replace") if error.stderr else "")
            )[-12000:]
            return f"Выполнение остановлено через 10 секунд.\n{stdout_err}"
        except Exception as error:
            return f"Ошибка запуска: {type(error).__name__}: {error}"
    stdout = completed.stdout.decode("utf-8", errors="replace")[-12000:].rstrip()
    stderr = completed.stderr.decode("utf-8", errors="replace")[-12000:].rstrip()
    return _format_python_outcome(completed.returncode, stdout, stderr)


def run_python_code(code: str, purpose: str, inputs: str = "") -> str:
    """Run a small Python snippet locally after explicit user confirmation."""
    return execute_python_code(code, purpose, inputs, confirm_fn=None)

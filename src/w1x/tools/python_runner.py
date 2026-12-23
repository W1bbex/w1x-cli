"""Local Python execution tool with mandatory caller-supplied confirmation callback."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from collections.abc import Callable

from .. import config
from .subprocess_utils import communicate_bounded, kill_process_tree

_PYTHON_ALLOWED_ENV_NAMES = frozenset({
    "LANG", "LC_ALL", "PATH", "PATHEXT", "SYSTEMDRIVE", "SYSTEMROOT", "TEMP", "TMP", "WINDIR",
})
_MAX_STREAM_BYTES = 64_000
_MAX_OUTPUT_CHARS = 12_000


def _clip_tail(text: str, *, truncated: bool) -> str:
    trimmed = text[-_MAX_OUTPUT_CHARS:].rstrip()
    if truncated or len(text) > _MAX_OUTPUT_CHARS:
        return f"… [вывод обрезан до последних {_MAX_OUTPUT_CHARS} символов]\n{trimmed}"
    return trimmed


def _format_python_outcome(
    return_code: int,
    stdout: str,
    stderr: str,
    *,
    stdout_truncated: bool = False,
    stderr_truncated: bool = False,
) -> str:
    parts = [f"Код завершения: {return_code}"]
    if stdout:
        parts.append(f"stdout:\n{_clip_tail(stdout, truncated=stdout_truncated)}")
    if stderr:
        parts.append(f"stderr:\n{_clip_tail(stderr, truncated=stderr_truncated)}")
    if not stdout and not stderr:
        parts.append(
            "Программа завершилась успешно (код 0), но в stdout ничего не выведено "
            "(код выполнился без ошибок, но без явного вызова print())."
            if return_code == 0
            else "Программа завершилась с ошибкой (код != 0) без вывода в stdout."
        )
    return "\n\n".join(parts)


def _format_timeout_outcome(stdout: str, stderr: str, *, stdout_truncated: bool, stderr_truncated: bool) -> str:
    parts = ["Выполнение остановлено через 10 секунд."]
    if stdout:
        parts.append(f"stdout:\n{_clip_tail(stdout, truncated=stdout_truncated)}")
    if stderr:
        parts.append(f"stderr:\n{_clip_tail(stderr, truncated=stderr_truncated)}")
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
    normalized_inputs = "" if inputs is None else str(inputs)
    if confirm_fn is None or not confirm_fn(code, purpose, normalized_inputs):
        return "Пользователь отказался запускать код."

    has_inputs = normalized_inputs != ""
    stdin_payload = (
        normalized_inputs if normalized_inputs.endswith("\n") else normalized_inputs + "\n"
    ).encode("utf-8")
    safe_env = config.build_sanitized_subprocess_env(_PYTHON_ALLOWED_ENV_NAMES)
    with tempfile.TemporaryDirectory(prefix="w1x-python-", ignore_cleanup_errors=True) as temp_dir:
        process: subprocess.Popen[bytes] | None = None
        popen_kwargs: dict[str, object] = {
            "stdin": subprocess.PIPE if has_inputs else subprocess.DEVNULL,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "cwd": temp_dir,
            "env": safe_env,
            "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0),
        }
        if os.name != "nt":
            popen_kwargs["start_new_session"] = True
        try:
            process = subprocess.Popen([sys.executable, "-I", "-X", "utf8", "-c", code], **popen_kwargs)  # type: ignore[call-overload]
            result = communicate_bounded(
                process,
                timeout=10.0,
                max_stdout_bytes=_MAX_STREAM_BYTES,
                max_stderr_bytes=_MAX_STREAM_BYTES,
                stdout_keep="tail",
                stderr_keep="tail",
                stdin_bytes=stdin_payload if has_inputs else None,
            )
        except Exception as error:
            if process is not None and process.poll() is None:
                kill_process_tree(process)
            return f"Ошибка запуска: {type(error).__name__}: {error}"
        if result.timed_out:
            return _format_timeout_outcome(
                result.stdout,
                result.stderr,
                stdout_truncated=result.stdout_truncated,
                stderr_truncated=result.stderr_truncated,
            )
        rc = 1 if result.returncode is None else result.returncode
        return _format_python_outcome(
            rc,
            result.stdout,
            result.stderr,
            stdout_truncated=result.stdout_truncated,
            stderr_truncated=result.stderr_truncated,
        )


def run_python_code(code: str, purpose: str, inputs: str = "") -> str:
    """Run a small Python snippet locally after explicit user confirmation."""
    return execute_python_code(code, purpose, inputs, confirm_fn=None)

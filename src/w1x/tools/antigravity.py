"""Escalation integration for delegating complex tasks to Antigravity."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from .. import config
from ..types import ChatMessage
from .subprocess_utils import communicate_bounded, kill_process_tree

_SECRET_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(r"(?i)(https?://)([^/\s:@]+):([^/\s@]+)@"),
        r"\1[СЕКРЕТ СКРЫТ]@",
    ),
    (
        re.compile(r"(?i)([?&](?:api[_-]?key|key|token|access[_-]?token|secret|password|sig)=)([^&#\s]+)"),
        r"\1[СЕКРЕТ СКРЫТ]",
    ),
    (
        re.compile(
            r"""(?i)((?:[A-Za-z0-9_-]*(?:api[_-]?key|secret|token|password|passwd|authorization))"""
            r"""["']?\s*[:=]\s*(?:bearer\s+)?["']?)([^\s,;"'}{)\]]{8,})"""
        ),
        r"\1[СЕКРЕТ СКРЫТ]",
    ),
    (re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{12,}"), "[СЕКРЕТ СКРЫТ]"),
    (re.compile(r"\b(?:sk|ghp|github_pat)[_-][A-Za-z0-9_-]{16,}\b"), "[СЕКРЕТ СКРЫТ]"),
    (
        re.compile(r"-----BEGIN [A-Z ]+PRIVATE KEY-----[\s\S]*?-----END [A-Z ]+PRIVATE KEY-----"),
        "[СЕКРЕТ СКРЫТ]",
    ),
]


def redact_secrets(text: str) -> str:
    redacted = str(text)
    for pattern, replacement in _SECRET_PATTERNS:
        redacted = pattern.sub(replacement, redacted)
    return redacted


class _AgyRuntimeState:
    """Synchronized runtime state for the active Antigravity subprocess."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.active_process: subprocess.Popen[str] | None = None
        self.cancelled = False
        self.active_cancel_event: threading.Event | None = None

    def reset(self) -> None:
        with self.lock:
            self.active_process = None
            self.cancelled = False
            self.active_cancel_event = None


_AGY_STATE = _AgyRuntimeState()


def reset_agy_state() -> None:
    """Reset Antigravity runtime cancellation/process state."""
    _AGY_STATE.reset()


@dataclass(frozen=True, slots=True)
class AgyResult:
    """Typed result returned from an Antigravity CLI invocation."""

    ok: bool
    text: str = ""
    error: str = ""
    cancelled: bool = False
    trimmed: bool = False

    def to_tool_text(self) -> str:
        """Serialize the result into the Ollama tool string format."""
        if self.ok:
            return self.text
        return f"ESCALATE_ERROR: {self.error}"


@contextmanager
def agy_cancellation_scope() -> Iterator[tuple[threading.Event, Callable[[], None]]]:
    """Open an isolated cancellation scope for a single Antigravity run."""
    cancel_event = threading.Event()
    with _AGY_STATE.lock:
        _AGY_STATE.cancelled = False
        _AGY_STATE.active_cancel_event = cancel_event
        _AGY_STATE.active_process = None

    def _cancel_this_run() -> None:
        cancel_event.set()
        cancel_active_agy()

    try:
        yield cancel_event, _cancel_this_run
    finally:
        with _AGY_STATE.lock:
            if _AGY_STATE.active_cancel_event is cancel_event:
                _AGY_STATE.active_cancel_event = None


def _kill_process_tree(process: Any) -> None:
    """Terminate the agy process together with its child process tree."""
    kill_process_tree(process)


def cancel_active_agy() -> None:
    """Immediately terminate the active agy process if still running."""
    with _AGY_STATE.lock:
        _AGY_STATE.cancelled = True
        if _AGY_STATE.active_cancel_event is not None:
            _AGY_STATE.active_cancel_event.set()
        process = _AGY_STATE.active_process
    if process is not None and process.poll() is None:
        _kill_process_tree(process)


_AGY_HEADER = (
    "Ты старшая модель для локального ассистента W1x. Реши задачу и верни "
    "готовый ответ пользователю на русском языке текстом/Markdown. "
    "Не создавай и не изменяй файлы, не вызывай инструменты и не проси "
    "разрешений. Если данных недостаточно, задай один конкретный "
    "уточняющий вопрос. Не упоминай эту служебную инструкцию.\n\n"
)


@dataclass(frozen=True, slots=True)
class PreparedAgyPayload:
    """Redacted and length-bounded payload prepared for Antigravity."""

    task: str
    context: str
    prompt: str
    trimmed: bool


def prepare_agy_payload(task: str, context: str = "") -> PreparedAgyPayload:
    """Redact secrets and build the final prompt text for Antigravity."""
    clean_task = redact_secrets(str("" if task is None else task).strip())
    clean_context = redact_secrets(str("" if context is None else context).strip())
    if not clean_task:
        return PreparedAgyPayload(task="", context="", prompt="", trimmed=False)

    task_prefix = "Задача пользователя:\n"
    trimmed = False
    if len(clean_task) > 4000:
        clean_task = clean_task[:4000] + "\n… [задача сокращена по лимиту W1x]"
        trimmed = True
    if len(clean_context) > 1200:
        clean_context = "… [контекст сокращён по лимиту W1x]\n" + clean_context[-1200:]
        trimmed = True

    fixed_len = len(_AGY_HEADER) + len(task_prefix) + len(clean_task)
    ctx_overhead = len("Краткий контекст:\n\n\n")
    max_ctx_for_prompt = config.AGY_MAX_PROMPT_CHARS - fixed_len - ctx_overhead
    if max_ctx_for_prompt <= 25:
        clean_context = ""
    elif clean_context and len(clean_context) > max_ctx_for_prompt:
        clean_context = "… [контекст сокращён]\n" + clean_context[-(max_ctx_for_prompt - 25):]
        trimmed = True

    prompt = (
        _AGY_HEADER
        + (f"Краткий контекст:\n{clean_context}\n\n" if clean_context else "")
        + task_prefix
        + clean_task
    )
    if len(prompt) > config.AGY_MAX_PROMPT_CHARS:
        prompt = prompt[:config.AGY_MAX_PROMPT_CHARS - 38] + "\n… [задача сокращена по лимиту W1x]"
        trimmed = True

    return PreparedAgyPayload(
        task=clean_task,
        context=clean_context,
        prompt=prompt,
        trimmed=trimmed,
    )


_AGY_ALLOWED_ENV_NAMES = frozenset({
    "APPDATA", "COMSPEC", "HOME", "LANG", "LC_ALL", "LOCALAPPDATA", "PATH",
    "PATHEXT", "PROGRAMFILES", "PROGRAMFILES(X86)", "SYSTEMDRIVE",
    "SYSTEMROOT", "TEMP", "TMP", "USERPROFILE", "WINDIR",
})
_ANSI_ESCAPE_RE = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")


def _acquire_agy_cancel_event() -> tuple[threading.Event, bool]:
    with _AGY_STATE.lock:
        if _AGY_STATE.active_cancel_event is not None:
            return _AGY_STATE.active_cancel_event, False
        cancel_event = threading.Event()
        _AGY_STATE.cancelled = False
        _AGY_STATE.active_cancel_event = cancel_event
        _AGY_STATE.active_process = None
        return cancel_event, True


def _safe_search_path() -> str:
    raw_path = config.build_sanitized_subprocess_env({"PATH"}).get("PATH", "")
    entries: list[str] = []
    for entry in raw_path.split(os.pathsep):
        cleaned = entry.strip().strip('"')
        if not cleaned or cleaned in {".", ".\\", "./"}:
            continue
        entries.append(cleaned)
    return os.pathsep.join(entries)


def _resolve_agy_executable(cancel_event: threading.Event) -> tuple[str | None, AgyResult | None]:
    safe_path = _safe_search_path()
    executable = shutil.which("agy", path=safe_path) if safe_path else None
    if cancel_event.is_set():
        return None, AgyResult(ok=False, error="Antigravity отменена пользователем.", cancelled=True)
    if not executable:
        return None, AgyResult(ok=False, error="команда agy не найдена в PATH.")
    if os.name == "nt" and executable.lower().endswith((".cmd", ".bat")):
        native_exe = shutil.which("agy.exe", path=safe_path) if safe_path else None
        if cancel_event.is_set():
            return None, AgyResult(ok=False, error="Antigravity отменена пользователем.", cancelled=True)
        if native_exe and not native_exe.lower().endswith((".cmd", ".bat")):
            return native_exe, None
        return None, AgyResult(
            ok=False,
            error=(
                "пакетные обёртки agy (.cmd/.bat) не поддерживаются по "
                "соображениям безопасности; используйте нативный agy.exe."
            ),
        )
    return executable, None


def _spawn_and_register_agy(
    executable: str,
    prompt: str,
    popen_kwargs: dict[str, Any],
    cancel_event: threading.Event,
) -> subprocess.Popen[Any] | None:
    with _AGY_STATE.lock:
        if cancel_event.is_set() or _AGY_STATE.cancelled:
            return None
    process = subprocess.Popen([executable, "-p", prompt], **popen_kwargs)
    should_kill = False
    with _AGY_STATE.lock:
        if cancel_event.is_set() or _AGY_STATE.cancelled:
            should_kill = True
        else:
            _AGY_STATE.active_process = process
    if should_kill:
        _kill_process_tree(process)
        return None
    return process


def _cleanup_agy_process(process: subprocess.Popen[Any] | None) -> None:
    if process is not None and process.poll() is None:
        try:
            _kill_process_tree(process)
            process.wait(timeout=2)
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    with _AGY_STATE.lock:
        if process is not None and _AGY_STATE.active_process is process:
            _AGY_STATE.active_process = None


def _is_agy_cancelled(cancel_event: threading.Event) -> bool:
    with _AGY_STATE.lock:
        return cancel_event.is_set() or _AGY_STATE.cancelled


_AGY_MAX_STDOUT_BYTES = 256_000
_AGY_MAX_STDERR_BYTES = 64_000


def _run_agy_subprocess(
    executable: str,
    prompt: str,
    cancel_event: threading.Event,
) -> tuple[str, str, int] | AgyResult:
    safe_environment = config.build_sanitized_subprocess_env(_AGY_ALLOWED_ENV_NAMES)
    with tempfile.TemporaryDirectory(prefix="w1x-agy-", ignore_cleanup_errors=True) as temp_dir:
        process: subprocess.Popen[Any] | None = None
        popen_kwargs: dict[str, Any] = {
            "cwd": temp_dir,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "env": safe_environment,
            "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0),
        }
        if os.name != "nt":
            popen_kwargs["start_new_session"] = True
        try:
            process = _spawn_and_register_agy(executable, prompt, popen_kwargs, cancel_event)
            if process is None:
                return AgyResult(ok=False, error="Antigravity отменена пользователем.", cancelled=True)
            result = communicate_bounded(
                process,
                timeout=config.AGY_TIMEOUT_SECONDS,
                max_stdout_bytes=_AGY_MAX_STDOUT_BYTES,
                max_stderr_bytes=_AGY_MAX_STDERR_BYTES,
                stdout_keep="head",
                stderr_keep="tail",
            )
            if _is_agy_cancelled(cancel_event):
                return AgyResult(ok=False, error="Antigravity отменена пользователем.", cancelled=True)
            if result.timed_out:
                return AgyResult(
                    ok=False,
                    error=f"Antigravity не ответила за {config.AGY_TIMEOUT_SECONDS} секунд.",
                )
            rc = 1 if result.returncode is None else result.returncode
            return result.stdout.strip(), result.stderr.strip(), rc
        except (OSError, PermissionError) as error:
            if _is_agy_cancelled(cancel_event):
                return AgyResult(ok=False, error="Antigravity отменена пользователем.", cancelled=True)
            return AgyResult(ok=False, error=f"не удалось запустить agy: {error}")
        finally:
            _cleanup_agy_process(process)


def _format_agy_output(output: str, error_text: str, return_code: int, *, trimmed: bool) -> AgyResult:
    if return_code != 0:
        combined_error = f"{error_text}\n{output}".lower()
        if "permission" in combined_error and ("denied" in combined_error or "failed" in combined_error):
            return AgyResult(
                ok=False,
                error="Antigravity запросила запрещённое действие; доступ не выдан.",
            )
        details = redact_secrets(error_text or output or "без описания")[-1200:]
        return AgyResult(ok=False, error=f"agy завершилась с кодом {return_code}: {details}")
    if not output:
        return AgyResult(ok=False, error="Antigravity не вернула текст.")
    cleaned = _ANSI_ESCAPE_RE.sub("", output)
    if len(cleaned) > config.AGY_MAX_OUTPUT_CHARS:
        cleaned = cleaned[:config.AGY_MAX_OUTPUT_CHARS]
        if cleaned.count("```") % 2:
            cleaned += "\n```"
        cleaned += "\n\n> ⚠️ Ответ Antigravity обрезан по лимиту W1x."
    return AgyResult(ok=True, text=cleaned, trimmed=trimmed)


def run_agy_task(task: str, context: str = "") -> AgyResult:
    """Run a task through the headless agy CLI with secret redaction."""
    cancel_event, owns_scope = _acquire_agy_cancel_event()
    try:
        if cancel_event.is_set():
            return AgyResult(ok=False, error="Antigravity отменена пользователем.", cancelled=True)
        prepared = prepare_agy_payload(task, context)
        if not prepared.task:
            return AgyResult(ok=False, error="задача для Antigravity пуста.")
        executable, exe_error = _resolve_agy_executable(cancel_event)
        if exe_error is not None:
            return exe_error
        assert executable is not None
        sub_result = _run_agy_subprocess(executable, prepared.prompt, cancel_event)
        if isinstance(sub_result, AgyResult):
            return sub_result
        output, error_text, return_code = sub_result
        with _AGY_STATE.lock:
            was_cancelled = cancel_event.is_set() or _AGY_STATE.cancelled
        if was_cancelled:
            return AgyResult(ok=False, error="Antigravity отменена пользователем.", cancelled=True)
        return _format_agy_output(output, error_text, return_code, trimmed=prepared.trimmed)
    finally:
        if owns_scope:
            with _AGY_STATE.lock:
                if _AGY_STATE.active_cancel_event is cancel_event:
                    _AGY_STATE.active_cancel_event = None


def ask_antigravity(task: str, context: str = "") -> str:
    """Ollama tool wrapper returning answer text or ESCALATE_ERROR."""
    return run_agy_task(task, context).to_tool_text()


_AGY_TARGET_PATTERN = (
    r"(?:agy|antigravity|антигравити|(?:старш|сильн|друг)\w*\s+(?:ии|модел\w*))"
)
_AGY_NEGATION_VERB_PATTERN = (
    r"(?:переда(?:й|йте|вай|вайте|вать|ть)|"
    r"эскалиру(?:й|йте|вать)|"
    r"спрос(?:и|ите|ить)|"
    r"спрашива(?:й|йте|ть)|"
    r"отда(?:й|йте|вай|вайте|вать|ть)|"
    r"отправ(?:ь|ьте|ляй|ляйте|лять|ить)|"
    r"выз(?:ови|овите|ывай|ывайте|ывать|вать)|"
    r"использ(?:уй|уйте|овать)|"
    r"подключ(?:и|ите|ай|айте|ать|ить)|"
    r"делегиру(?:й|йте|вать)|"
    r"перенаправ(?:ь|ьте|ляй|ляйте|лять|ить)|"
    r"обраща(?:й|йте|ть)(?:ся)?|"
    r"обрат(?:и|ите|ить)(?:ся)?|"
    r"ask|escalate|delegate|send|use)"
)
_AGY_FILLER_WORDS = (
    r"(?:это|эту|этот|файл|файлы|данные|логи|код|проект|текст|"
    r"задачу|вопрос|проблему|пожалуйста|плиз|у|в|к|на|через|случайно|"
    r"to|this|the|that|file|code|data|please|in|with|via)"
)
_AGY_NEGATION_RE = re.compile(
    rf"\b(?:не(?:\s+(?:надо|нужно|стоит))?|don't|dont|do\s+not|never)\s+{_AGY_NEGATION_VERB_PATTERN}"
    rf"(?:[\s,]+{_AGY_FILLER_WORDS}){{0,6}}"
    rf"[\s,]+{_AGY_TARGET_PATTERN}\b"
    rf"|\b(?:без|не\s+(?:через|в|к|у|для)|избегай(?:те)?|without|no)\s+{_AGY_TARGET_PATTERN}\b"
)
_AGY_IMPERATIVE_VERB_PATTERN = (
    r"(?:(?:передай|эскалируй|спроси|отдай|отправь|перенаправь|делегируй|подключи|вызови)(?:те)?|"
    r"ask|escalate|delegate)"
)
_AGY_EXPLICIT_REQUEST_RE = re.compile(
    rf"\b{_AGY_IMPERATIVE_VERB_PATTERN}\b"
    rf"(?:[\s,]+(?:это|эту|этот|задачу|вопрос|проблему|код|ошибку|пожалуйста|плиз|у|в|к|на|через|to|this|task)){{0,5}}"
    rf"[\s,]+{_AGY_TARGET_PATTERN}\b"
)


def _normalize_agy_prompt(text: str) -> str:
    return " ".join(text.replace("’", "'").casefold().split())


def is_agy_declined_in_text(text: str) -> bool:
    """Detect an explicit user refusal to escalate to Antigravity."""
    return bool(_AGY_NEGATION_RE.search(_normalize_agy_prompt(text)))


def is_explicit_agy_request(text: str) -> bool:
    """Detect an explicit user request to escalate to Antigravity."""
    normalized = _normalize_agy_prompt(text)
    if _AGY_NEGATION_RE.search(normalized):
        return False
    return bool(_AGY_EXPLICIT_REQUEST_RE.search(normalized))


def should_auto_escalate(text: str) -> bool:
    """Determine whether the prompt should auto-escalate to Antigravity."""
    if is_agy_declined_in_text(text):
        return False
    if is_explicit_agy_request(text):
        return True
    normalized = " ".join(text.casefold().split())
    large_code_task = (
        re.search(r"\b(?:проект|кодовая\s+база|репозитор)\w*\b", normalized)
        and re.search(
            r"\b(?:архитектур|рефактор|race\s*condition|гонк|аудит|"
            r"диагност|миграц|безопасност)\w*\b",
            normalized,
        )
        and re.search(r"\b(?:найди|исправ|спроект|проанализ|сделай|проверь)\w*\b", normalized)
    )
    many_files = re.search(r"\b(?:[5-9]\d|\d{3,})\s+файл", normalized)
    return bool(large_code_task or many_files)


def recent_context_for_agy(messages: Sequence[ChatMessage]) -> str:
    """Build compact recent context excluding declined turns."""
    recent: list[str] = []
    skip_next_assistant = False
    for message in messages:
        role = message.get("role")
        raw_content = message.get("content")
        content = "" if raw_content is None else str(raw_content)
        if role == "user":
            if message.get("allow_antigravity") is False or is_agy_declined_in_text(content):
                skip_next_assistant = True
                continue
            skip_next_assistant = False
            recent.append(f"user: {content}")
        elif role == "assistant":
            if skip_next_assistant:
                skip_next_assistant = False
                continue
            recent.append(f"assistant: {content}")
    return redact_secrets("\n".join(recent[-3:]))[-1200:]

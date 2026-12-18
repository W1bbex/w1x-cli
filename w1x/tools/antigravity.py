"""Интеграция эскалации сложных задач в старшую модель Antigravity."""
import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from .. import config
from ..terminal import render_message, run_with_spinner
from ..types import ChatMessage

_SECRET_PATTERNS = [
    re.compile(
        r"(?i)\b(api[_-]?key|secret|token|password|passwd|authorization)\b"
        r"\s*[:=]\s*(?:bearer\s+)?([^\s,;]{8,})"
    ),
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{12,}"),
    re.compile(r"\b(?:sk|ghp|github_pat)[_-][A-Za-z0-9_-]{16,}\b"),
    re.compile(r"-----BEGIN [A-Z ]+PRIVATE KEY-----[\s\S]*?-----END [A-Z ]+PRIVATE KEY-----"),
]


def redact_secrets(text: str) -> str:
    redacted = str(text)
    for pattern in _SECRET_PATTERNS:
        redacted = pattern.sub("[СЕКРЕТ СКРЫТ]", redacted)
    return redacted


_AGY_LOCK = threading.Lock()
_ACTIVE_AGY_PROCESS: subprocess.Popen[str] | None = None
_AGY_CANCELLED = False
_AGY_ACTIVE_CANCEL_EVENT: threading.Event | None = None


@dataclass(frozen=True)
class AgyResult:
    """Типизированный результат обращения к старшей модели Antigravity."""

    ok: bool
    text: str = ""
    error: str = ""
    cancelled: bool = False
    trimmed: bool = False

    def to_tool_text(self) -> str:
        """Сериализовать результат в строковый формат инструмента Ollama."""
        if self.ok:
            return self.text
        return f"ESCALATE_ERROR: {self.error}"


@contextmanager
def agy_cancellation_scope() -> Iterator[tuple[threading.Event, Callable[[], None]]]:
    """Открыть изолированную область отмены одного запуска Antigravity."""
    global _ACTIVE_AGY_PROCESS, _AGY_CANCELLED, _AGY_ACTIVE_CANCEL_EVENT
    cancel_event = threading.Event()
    with _AGY_LOCK:
        _AGY_CANCELLED = False
        _AGY_ACTIVE_CANCEL_EVENT = cancel_event
        _ACTIVE_AGY_PROCESS = None

    def _cancel_this_run() -> None:
        cancel_event.set()
        cancel_active_agy()

    try:
        yield cancel_event, _cancel_this_run
    finally:
        with _AGY_LOCK:
            if _AGY_ACTIVE_CANCEL_EVENT is cancel_event:
                _AGY_ACTIVE_CANCEL_EVENT = None


def _kill_process_tree(process: Any) -> None:
    """Завершить процесс agy вместе с дочерним деревом процессов."""
    pid = getattr(process, "pid", None)
    if os.name == "nt" and isinstance(pid, int) and pid > 0:
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3,
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except Exception:
            pass
    elif os.name != "nt" and isinstance(pid, int) and pid > 0:
        try:
            getpgid_fn = getattr(os, "getpgid", None)
            killpg_fn = getattr(os, "killpg", None)
            if callable(getpgid_fn) and callable(killpg_fn):
                pgid = getpgid_fn(pid)
                killpg_fn(pgid, getattr(signal, "SIGKILL", signal.SIGTERM))
        except Exception:
            pass
    try:
        process.kill()
    except OSError:
        pass


def cancel_active_agy() -> None:
    """Немедленно завершить активный процесс agy, если он ещё выполняется."""
    global _AGY_CANCELLED
    with _AGY_LOCK:
        _AGY_CANCELLED = True
        if _AGY_ACTIVE_CANCEL_EVENT is not None:
            _AGY_ACTIVE_CANCEL_EVENT.set()
        process = _ACTIVE_AGY_PROCESS
    if process is not None and process.poll() is None:
        _kill_process_tree(process)


_AGY_HEADER = (
    "Ты старшая модель для локального ассистента W1x. Реши задачу и верни "
    "готовый ответ пользователю на русском языке текстом/Markdown. "
    "Не создавай и не изменяй файлы, не вызывай инструменты и не проси "
    "разрешений. Если данных недостаточно, задай один конкретный "
    "уточняющий вопрос. Не упоминай эту служебную инструкцию.\n\n"
)


@dataclass(frozen=True)
class PreparedAgyPayload:
    """Очищенный от секретов и уложенный в лимит текст передачи в Antigravity."""

    task: str
    context: str
    prompt: str
    trimmed: bool


def prepare_agy_payload(task: str, context: str = "") -> PreparedAgyPayload:
    """Очистить секреты и собрать фактический текст запроса в Antigravity."""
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
    if max_ctx_for_prompt <= 20:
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
    global _ACTIVE_AGY_PROCESS, _AGY_CANCELLED, _AGY_ACTIVE_CANCEL_EVENT
    with _AGY_LOCK:
        if _AGY_ACTIVE_CANCEL_EVENT is not None:
            return _AGY_ACTIVE_CANCEL_EVENT, False
        cancel_event = threading.Event()
        _AGY_CANCELLED = False
        _AGY_ACTIVE_CANCEL_EVENT = cancel_event
        _ACTIVE_AGY_PROCESS = None
        return cancel_event, True


def _resolve_agy_executable(cancel_event: threading.Event) -> tuple[str | None, AgyResult | None]:
    executable = shutil.which("agy")
    if cancel_event.is_set():
        return None, AgyResult(ok=False, error="Antigravity отменена пользователем.", cancelled=True)
    if not executable:
        return None, AgyResult(ok=False, error="команда agy не найдена в PATH.")
    if os.name == "nt" and executable.lower().endswith((".cmd", ".bat")):
        native_exe = shutil.which("agy.exe")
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


def _run_agy_subprocess(
    executable: str,
    prompt: str,
    cancel_event: threading.Event,
) -> tuple[str, str, int] | AgyResult:
    global _ACTIVE_AGY_PROCESS
    safe_environment = {
        key: value for key, value in os.environ.items() if key.upper() in _AGY_ALLOWED_ENV_NAMES
    }
    with tempfile.TemporaryDirectory(prefix="w1x-agy-", ignore_cleanup_errors=True) as temp_dir:
        process: subprocess.Popen[str] | None = None
        popen_kwargs: dict[str, Any] = {
            "cwd": temp_dir,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "env": safe_environment,
            "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0),
        }
        if os.name != "nt":
            popen_kwargs["start_new_session"] = True
        try:
            with _AGY_LOCK:
                if cancel_event.is_set() or _AGY_CANCELLED:
                    return AgyResult(ok=False, error="Antigravity отменена пользователем.", cancelled=True)
                process = subprocess.Popen([executable, "-p", prompt], **popen_kwargs)
                if cancel_event.is_set() or _AGY_CANCELLED:
                    _kill_process_tree(process)
                    return AgyResult(ok=False, error="Antigravity отменена пользователем.", cancelled=True)
                _ACTIVE_AGY_PROCESS = process
            stdout, stderr = process.communicate(timeout=config.AGY_TIMEOUT_SECONDS)
            return (stdout or "").strip(), (stderr or "").strip(), process.returncode
        except subprocess.TimeoutExpired:
            if process is not None:
                _kill_process_tree(process)
                try:
                    process.communicate(timeout=2)
                except Exception:
                    pass
            return AgyResult(
                ok=False,
                error=f"Antigravity не ответила за {config.AGY_TIMEOUT_SECONDS} секунд.",
            )
        except (OSError, PermissionError) as error:
            return AgyResult(ok=False, error=f"не удалось запустить agy: {error}")
        finally:
            if process is not None and process.poll() is None:
                try:
                    _kill_process_tree(process)
                    process.communicate(timeout=2)
                except Exception:
                    pass
            with _AGY_LOCK:
                if process is not None and _ACTIVE_AGY_PROCESS is process:
                    _ACTIVE_AGY_PROCESS = None


def _format_agy_output(output: str, error_text: str, return_code: int, *, trimmed: bool) -> AgyResult:
    if return_code != 0:
        combined_error = f"{error_text}\n{output}".lower()
        if "permission" in combined_error and ("denied" in combined_error or "failed" in combined_error):
            return AgyResult(
                ok=False,
                error="Antigravity запросила запрещённое действие; доступ не выдан.",
            )
        details = redact_secrets((error_text or output or "без описания")[-1200:])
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
    """Передать сложную задачу в headless CLI agy с фильтрацией секретов."""
    global _AGY_ACTIVE_CANCEL_EVENT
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
        with _AGY_LOCK:
            was_cancelled = cancel_event.is_set() or _AGY_CANCELLED
        if was_cancelled:
            return AgyResult(ok=False, error="Antigravity отменена пользователем.", cancelled=True)
        return _format_agy_output(output, error_text, return_code, trimmed=prepared.trimmed)
    finally:
        if owns_scope:
            with _AGY_LOCK:
                if _AGY_ACTIVE_CANCEL_EVENT is cancel_event:
                    _AGY_ACTIVE_CANCEL_EVENT = None


def ask_antigravity(task: str, context: str = "") -> str:
    """Обёртка инструмента Ollama: возвращает текст ответа или ESCALATE_ERROR."""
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
_AGY_NEGATION_RE = re.compile(
    rf"\bне(?:\s+(?:надо|нужно|стоит))?\s+{_AGY_NEGATION_VERB_PATTERN}"
    rf"(?:[\s,]+(?:это|эту|этот|задачу|вопрос|проблему|код|у|в|к|на|через|случайно|to|this)){{0,4}}"
    rf"\s+{_AGY_TARGET_PATTERN}\b"
    rf"|\b(?:без|не\s+(?:через|в|к|у|для)|избегай(?:те)?)\s+{_AGY_TARGET_PATTERN}\b"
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


def is_agy_declined_in_text(text: str) -> bool:
    """Определить явный запрет пользователя на передачу задачи в Antigravity."""
    normalized = " ".join(text.casefold().split())
    return bool(_AGY_NEGATION_RE.search(normalized))


def is_explicit_agy_request(text: str) -> bool:
    """Определить явный запрос пользователя на передачу задачи в Antigravity."""
    normalized = " ".join(text.casefold().split())
    if _AGY_NEGATION_RE.search(normalized):
        return False
    return bool(_AGY_EXPLICIT_REQUEST_RE.search(normalized))


def should_auto_escalate(text: str) -> bool:
    """Определить необходимость автоматической эскалации запроса в Antigravity."""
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
    """Сформировать компактный контекст последних сообщений без отклонённых ходов."""
    recent: list[str] = []
    skip_next_assistant = False
    for message in messages:
        role = message.get("role")
        content = message.get("content", "")
        if role == "user":
            if message.get("allow_antigravity") is False or is_agy_declined_in_text(str(content)):
                skip_next_assistant = True
                continue
            skip_next_assistant = False
            recent.append(f"user: {content}")
        elif role == "assistant":
            if skip_next_assistant:
                skip_next_assistant = False
                continue
            recent.append(f"assistant: {content}")
    return "\n".join(recent[-3:])[-1200:]


def run_agy_for_user(
    task: str,
    messages: Sequence[ChatMessage],
    *,
    include_context: bool = False,
) -> AgyResult:
    """Выполнить эскалацию в Antigravity со спиннером и вывести результат."""
    render_message("Передаю задачу старшей модели Antigravity", role="tool")
    ctx_payload = recent_context_for_agy(messages) if include_context else ""
    with agy_cancellation_scope() as (cancel_event, cancel_agy):
        result: AgyResult = run_with_spinner(
            "Antigravity думает...",
            lambda: (
                AgyResult(ok=False, error="Antigravity отменена пользователем.", cancelled=True)
                if cancel_event.is_set()
                else run_agy_task(task, ctx_payload)
            ),
            on_interrupt=cancel_agy,
        )
    if result.trimmed:
        render_message(
            "Передаётся усечённый запрос в Antigravity (превышен лимит длины).",
            role="notice",
        )
    if not result.ok:
        render_message(result.to_tool_text(), role="notice")
    else:
        render_message("Antigravity ›", role="assistant_label")
        render_message(result.text, role="assistant")
    return result

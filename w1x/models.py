"""Управление моделями Ollama, фоновой предзагрузкой и выгрузкой из VRAM."""
import logging
import os
import threading
import time
from collections.abc import Sequence
from typing import Any

from ollama import generate, ps
from ollama import list as ollama_list
from rich.markup import escape as escape_markup
from rich.panel import Panel

from .config import (
    get_context_tokens,
    get_keep_alive,
    load_user_config,
    load_user_config_with_status,
    save_user_config,
)
from .terminal import console, run_with_spinner

LAST_LIST_ERROR: Exception | None = None
_LIST_LOCK = threading.Lock()
_CONSOLE_CTRL_HANDLER_REF: Any = None


def model_name(item: Any) -> str | None:
    """Извлечь строковое имя модели из структуры ответа Ollama."""
    if isinstance(item, dict):
        raw = item.get("model") or item.get("name")
    else:
        raw = getattr(item, "model", None) or getattr(item, "name", None)
    return str(raw) if raw else None


def _fetch_installed_models_unlocked(
    *, show_error: bool = True
) -> tuple[list[str], Exception | None]:
    global LAST_LIST_ERROR
    try:
        names = [model_name(item) for item in ollama_list().models]
        clean_names = [name for name in names if name]
        with _LIST_LOCK:
            LAST_LIST_ERROR = None
        return clean_names, None
    except Exception as error:
        with _LIST_LOCK:
            LAST_LIST_ERROR = error
        if show_error:
            err_str = str(error).lower()
            if any(w in err_str for w in ("connection", "connect", "refused", "111", "10061")):
                console.print(
                    Panel(
                        "[bold red]❌ Не удалось подключиться к серверу Ollama.[/bold red]\n\n"
                        "• Убедитесь, что [bold green]Ollama[/bold green] запущена в Windows (значок в трее рядом с часами).\n"
                        "• Если Ollama ещё не установлена — скачайте её с официального сайта: [bold cyan]https://ollama.com[/bold cyan]",
                        title="[bold]Сервер Ollama недоступен[/bold]",
                        border_style="red",
                        padding=(1, 2),
                    )
                )
            else:
                console.print(f"[red]Не удалось получить список моделей: {escape_markup(str(error))}[/red]")
        return [], error


def installed_models(*, show_error: bool = True) -> list[str]:
    """Вернуть список установленных в Ollama моделей или [] при ошибке."""
    names, _ = _fetch_installed_models_unlocked(show_error=show_error)
    return names


_DEFAULT_INSTALLED_MODELS = installed_models


def get_installed_models_with_status(
    *, show_error: bool = True
) -> tuple[list[str], Exception | None]:
    """Получить список установленных в Ollama моделей и объект ошибки (если возникла)."""
    global LAST_LIST_ERROR
    if installed_models is _DEFAULT_INSTALLED_MODELS:
        return _fetch_installed_models_unlocked(show_error=show_error)
    try:
        names = installed_models(show_error=show_error)
    except TypeError:
        names = installed_models()
    if names:
        return names, None
    with _LIST_LOCK:
        err = LAST_LIST_ERROR
    return names, err


def running_models_with_status() -> tuple[list[str], Exception | None]:
    """Вернуть список моделей в VRAM и ошибку запроса, если Ollama недоступна."""
    try:
        return [
            name
            for item in ps().models
            if (name := model_name(item))
        ], None
    except Exception as error:
        logging.getLogger("w1x").warning("Failed to query running models: %s", error)
        return [], error


def running_models() -> list[str]:
    """Вернуть список моделей, загруженных сейчас в память VRAM."""
    names, _ = running_models_with_status()
    return names


def unload_all_models_with_status() -> tuple[list[str], Exception | None]:
    """Выгрузить активные модели из VRAM и вернуть список и ошибку подключения (если была)."""
    active, error = running_models_with_status()
    if error is not None:
        return [], error
    unloaded: list[str] = []
    last_error: Exception | None = None
    for name in active:
        try:
            generate(model=name, prompt="", keep_alive=0)
            unloaded.append(name)
        except Exception as err:
            last_error = err
            logging.getLogger("w1x").warning("Failed to unload model %s: %s", name, err)
    return unloaded, last_error


def unload_all_models() -> list[str]:
    """Выгрузить все активные модели из VRAM."""
    unloaded, _ = unload_all_models_with_status()
    return unloaded


_DEFAULT_UNLOAD_ALL_MODELS = unload_all_models


def register_console_ctrl_handler() -> None:
    """Зарегистрировать системный обработчик закрытия консоли Windows для выгрузки VRAM."""
    global _CONSOLE_CTRL_HANDLER_REF
    if os.name != "nt" or _CONSOLE_CTRL_HANDLER_REF is not None:
        return
    try:
        import ctypes
        from ctypes import wintypes

        ctypes_mod: Any = ctypes
        _PHANDLER_ROUTINE = ctypes_mod.WINFUNCTYPE(wintypes.BOOL, wintypes.DWORD)

        def _console_ctrl_handler(ctrl_type: int) -> bool:
            if ctrl_type in {2, 5, 6}:
                try:
                    reset_all_models(wait_timeout=2.0)
                except Exception as exc:
                    logging.getLogger("w1x").warning("Console ctrl handler unload failed: %s", exc)
            return False

        kernel32 = ctypes_mod.windll.kernel32
        kernel32.SetConsoleCtrlHandler.argtypes = [_PHANDLER_ROUTINE, wintypes.BOOL]
        kernel32.SetConsoleCtrlHandler.restype = wintypes.BOOL
        handler = _PHANDLER_ROUTINE(_console_ctrl_handler)
        if kernel32.SetConsoleCtrlHandler(handler, True):
            _CONSOLE_CTRL_HANDLER_REF = handler
    except Exception:
        pass


def reset_all_models(show_message: bool = False, *, wait_timeout: float = 0.0) -> list[str]:
    """Выгрузить модели из памяти и при необходимости вывести результат пользователю."""
    global _CURRENT_PRELOAD
    cancelled_tasks: list[PreloadTask] = []
    with _PRELOAD_LOCK:
        if _CURRENT_PRELOAD is not None:
            _CURRENT_PRELOAD.cancelled = True
            if _CURRENT_PRELOAD not in _ACTIVE_PRELOADS:
                _ACTIVE_PRELOADS.append(_CURRENT_PRELOAD)
            _CURRENT_PRELOAD = None
        for pending in list(_ACTIVE_PRELOADS):
            pending.cancelled = True
            cancelled_tasks.append(pending)
    if wait_timeout > 0 and cancelled_tasks:
        deadline = time.monotonic() + wait_timeout
        for pending in cancelled_tasks:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            pending.event.wait(timeout=remaining)
    if unload_all_models is _DEFAULT_UNLOAD_ALL_MODELS:
        unloaded, error = unload_all_models_with_status()
    else:
        unloaded, error = unload_all_models(), None
    if show_message:
        if unloaded:
            safe_names = ", ".join(escape_markup(name) for name in unloaded)
            console.print(f"[green]✓ Модели выгружены из VRAM:[/green] {safe_names}")
        if error is not None:
            console.print(f"[yellow]Не удалось связаться с Ollama для выгрузки VRAM: {escape_markup(str(error))}[/yellow]")
        elif not unloaded and any(not t.event.is_set() for t in cancelled_tasks):
            console.print("[dim]Отменяю фоновый прогрев модели — выгрузка завершится автоматически.[/dim]")
        elif not unloaded:
            console.print("[dim]Активных моделей в VRAM не найдено.[/dim]")
    return unloaded


class PreloadTask:
    """Состояние асинхронного прогрева модели в памяти."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.event = threading.Event()
        self.error: Exception | None = None
        self.thread: threading.Thread | None = None
        self.cancelled: bool = False
        self.inherited_loaded: bool = False


_CURRENT_PRELOAD: PreloadTask | None = None
_ACTIVE_PRELOADS: list[PreloadTask] = []
_PRELOAD_LOCK = threading.Lock()
_MODEL_PRELOAD_LOCKS: dict[str, Any] = {}


def _handoff_or_should_unload_locked(task: PreloadTask, key: str) -> bool:
    """Under _PRELOAD_LOCK, transfer loaded ownership to an active replacement or request unload."""
    replacement = _CURRENT_PRELOAD
    if (
        replacement is not None
        and replacement is not task
        and not replacement.cancelled
        and _normalize_model_tag(replacement.name) == key
    ):
        replacement.inherited_loaded = True
        return False
    return True


def _background_preload_worker(task: PreloadTask) -> None:
    try:
        key = _normalize_model_tag(task.name)
        with _PRELOAD_LOCK:
            model_lock = _MODEL_PRELOAD_LOCKS.setdefault(key, threading.Lock())
        with model_lock:
            with _PRELOAD_LOCK:
                cancelled_before_load = task.cancelled
                inherited = task.inherited_loaded
                should_unload_inherited = (
                    _handoff_or_should_unload_locked(task, key)
                    if cancelled_before_load and inherited
                    else False
                )
            if cancelled_before_load:
                if should_unload_inherited:
                    generate(model=task.name, prompt="", keep_alive=0)
                return

            generate(
                model=task.name,
                prompt="",
                keep_alive=get_keep_alive(),
                options={"num_ctx": get_context_tokens()},
            )

            with _PRELOAD_LOCK:
                should_unload = (
                    _handoff_or_should_unload_locked(task, key)
                    if task.cancelled
                    else False
                )
            if should_unload:
                generate(model=task.name, prompt="", keep_alive=0)
    except Exception as e:
        if not task.cancelled:
            task.error = e
        else:
            logging.getLogger("w1x").warning("Cancelled preload cleanup failed for %s: %s", task.name, e)
    finally:
        task.event.set()
        with _PRELOAD_LOCK:
            if task in _ACTIVE_PRELOADS:
                _ACTIVE_PRELOADS.remove(task)


def start_background_preload(name: str) -> None:
    """Запустить фоновый прогрев указанной модели в отдельном потоке."""
    global _CURRENT_PRELOAD
    norm_name = _normalize_model_tag(name)
    with _PRELOAD_LOCK:
        if (
            _CURRENT_PRELOAD is not None
            and _normalize_model_tag(_CURRENT_PRELOAD.name) == norm_name
            and not _CURRENT_PRELOAD.event.is_set()
        ):
            return
        if _CURRENT_PRELOAD is not None and not _CURRENT_PRELOAD.event.is_set():
            _CURRENT_PRELOAD.cancelled = True
        task = PreloadTask(name)
        worker = threading.Thread(
            target=_background_preload_worker,
            args=(task,),
            daemon=True,
            name=f"Preload-{name}",
        )
        task.thread = worker
        _CURRENT_PRELOAD = task
        _ACTIVE_PRELOADS.append(task)
        worker.start()


def wait_for_model_ready(name: str | None = None) -> None:
    """Подождать готовность модели перед отправкой первого запроса."""
    global _CURRENT_PRELOAD
    with _PRELOAD_LOCK:
        task = _CURRENT_PRELOAD
    if task is None:
        return
    if name and _normalize_model_tag(task.name) != _normalize_model_tag(name):
        return

    if task.event.is_set():
        if task.error:
            with _PRELOAD_LOCK:
                if _CURRENT_PRELOAD is task:
                    _CURRENT_PRELOAD = None
            raise task.error
        return

    run_with_spinner(
        f"Догружаю {name or task.name or 'модель'} в память...",
        task.event.wait,
    )
    if task.error:
        with _PRELOAD_LOCK:
            if _CURRENT_PRELOAD is task:
                _CURRENT_PRELOAD = None
        raise task.error


def _normalize_model_tag(name: str) -> str:
    return name if ":" in name else f"{name}:latest"


def get_last_model(models: Sequence[str]) -> str | None:
    """Получить уже загруженную в VRAM модель, либо модель из настроек."""
    if not models:
        return None

    try:
        active = running_models()
        if active:
            for act in active:
                for m in models:
                    if act == m:
                        return m
            for act in active:
                act_norm = _normalize_model_tag(act)
                for m in models:
                    if _normalize_model_tag(m) == act_norm:
                        return m
            for act in active:
                base = act.split(":")[0]
                for m in models:
                    if m.split(":")[0] == base:
                        return m
    except Exception:
        pass

    cfg = load_user_config()
    saved = cfg.get("default_model")
    if isinstance(saved, str) and saved in models:
        return saved

    for pref in ("qwen3.5:4b", "qwen2.5:7b", "qwen2.5:3b", "llama3.2:3b"):
        for m in models:
            if pref in m:
                return m
    return models[0]


def save_last_model(name: str) -> bool:
    """Сохранить выбранную модель в пользовательский конфиг."""
    loaded, ok = load_user_config_with_status()
    if not ok:
        logging.getLogger("w1x").warning("Skipping save_last_model because existing config.json could not be read")
        return False
    cfg = dict(loaded)
    cfg["default_model"] = name
    return save_user_config(cfg)

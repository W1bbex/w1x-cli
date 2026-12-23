"""Ollama model management, background preload, and VRAM unloading."""
from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Callable, Sequence
from typing import Any

from ..config import (
    get_context_tokens,
    get_keep_alive,
    load_user_config,
    load_user_config_with_status,
    save_user_config,
    update_user_config,
)


class PreloadTask:
    """State of an asynchronous model preload task."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.event = threading.Event()
        self.error: Exception | None = None
        self.thread: threading.Thread | None = None
        self.cancelled: bool = False
        self.inherited_loaded: bool = False


class _ModelRuntimeState:
    """Synchronized owner for Ollama model listing errors and preload tasks."""

    def __init__(self) -> None:
        self.list_lock = threading.Lock()
        self.preload_lock = threading.Lock()
        self.last_list_error: Exception | None = None
        self.current_preload: PreloadTask | None = None
        self.active_preloads: list[PreloadTask] = []
        self.model_preload_locks: dict[str, threading.Lock] = {}
        self.console_ctrl_handler_ref: Any = None

    def cancel_active_preloads_locked(self) -> list[PreloadTask]:
        cancelled_tasks: list[PreloadTask] = []
        if self.current_preload is not None:
            self.current_preload.cancelled = True
            if not self.current_preload.event.is_set() and self.current_preload not in self.active_preloads:
                self.active_preloads.append(self.current_preload)
            self.current_preload = None
        for pending in list(self.active_preloads):
            if not pending.event.is_set():
                pending.cancelled = True
                cancelled_tasks.append(pending)
        self.active_preloads[:] = [t for t in self.active_preloads if not t.event.is_set()]
        return cancelled_tasks

    def reset(self) -> None:
        with self.list_lock:
            self.last_list_error = None
        with self.preload_lock:
            self.current_preload = None
            self.active_preloads.clear()
            self.model_preload_locks.clear()


_RUNTIME = _ModelRuntimeState()


def get_last_list_error() -> Exception | None:
    """Return the last error encountered when listing Ollama models."""
    with _RUNTIME.list_lock:
        return _RUNTIME.last_list_error


def set_last_list_error(error: Exception | None) -> None:
    """Update the last recorded error from listing Ollama models."""
    with _RUNTIME.list_lock:
        _RUNTIME.last_list_error = error


def reset_runtime_state() -> None:
    """Reset model listing errors and tracked preload state."""
    _RUNTIME.reset()


def generate(*args: Any, **kwargs: Any) -> Any:
    """Lazy wrapper around ollama.generate with explicit timeout."""
    from .ollama_client import generate as _ollama_generate

    return _ollama_generate(*args, **kwargs)


def ps(*args: Any, **kwargs: Any) -> Any:
    """Lazy wrapper around ollama.ps with explicit timeout."""
    from .ollama_client import ps as _ollama_ps

    return _ollama_ps(*args, **kwargs)


def ollama_list(*args: Any, **kwargs: Any) -> Any:
    """Lazy wrapper around ollama.list with explicit timeout."""
    from .ollama_client import list_models as _ollama_list

    return _ollama_list(*args, **kwargs)


def model_name(item: Any) -> str | None:
    """Extract the string model name from an Ollama response item."""
    if isinstance(item, dict):
        raw = item.get("model") or item.get("name")
    else:
        raw = getattr(item, "model", None) or getattr(item, "name", None)
    return str(raw) if raw else None


def _fetch_installed_models_unlocked(
    *,
    show_error: bool = True,
    on_error: Callable[[Exception], None] | None = None,
) -> tuple[list[str], Exception | None]:
    try:
        names = [model_name(item) for item in ollama_list().models]
        clean_names = [name for name in names if name]
        set_last_list_error(None)
        return clean_names, None
    except Exception as error:
        set_last_list_error(error)
        if show_error and on_error is not None:
            on_error(error)
        return [], error


def installed_models(
    *,
    show_error: bool = True,
    on_error: Callable[[Exception], None] | None = None,
) -> list[str]:
    """Return installed Ollama model names or an empty list on error."""
    names, _ = _fetch_installed_models_unlocked(show_error=show_error, on_error=on_error)
    return names


def get_installed_models_with_status(
    *,
    show_error: bool = True,
    on_error: Callable[[Exception], None] | None = None,
) -> tuple[list[str], Exception | None]:
    """Return installed Ollama model names alongside any error encountered."""
    return _fetch_installed_models_unlocked(show_error=show_error, on_error=on_error)


def running_models_with_status(*, gpu_only: bool = False) -> tuple[list[str], Exception | None]:
    """Return loaded models (VRAM-only if gpu_only=True) and any error."""
    try:
        names: list[str] = []
        for item in ps().models:
            name = model_name(item)
            if not name:
                continue
            if gpu_only:
                size_vram = (
                    item.get("size_vram")
                    if isinstance(item, dict)
                    else getattr(item, "size_vram", None)
                )
                if size_vram is None or int(size_vram) <= 0:
                    continue
            names.append(name)
        return names, None
    except Exception as error:
        logging.getLogger("w1x").warning("Failed to query running models: %s", error)
        return [], error


def vram_models() -> set[str]:
    """Return the set of models currently occupying VRAM (size_vram > 0)."""
    names, _ = running_models_with_status(gpu_only=True)
    return set(names)


def running_models() -> list[str]:
    """Return models currently loaded in Ollama memory."""
    names, _ = running_models_with_status()
    return names


def unload_all_models_with_status() -> tuple[list[str], Exception | None]:
    """Unload active models from VRAM and return unloaded names and error."""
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


def register_console_ctrl_handler() -> None:
    """Register a Windows console close handler to unload VRAM."""
    if os.name != "nt" or _RUNTIME.console_ctrl_handler_ref is not None:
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
            _RUNTIME.console_ctrl_handler_ref = handler
    except Exception as exc:
        logging.getLogger("w1x").debug("Failed to register console ctrl handler: %s", exc)


def cancel_own_preload(*, wait_timeout: float = 0.0) -> None:
    """Cancel only this process's background preload without unloading others."""
    with _RUNTIME.preload_lock:
        cancelled_tasks = _RUNTIME.cancel_active_preloads_locked()
    if wait_timeout > 0 and cancelled_tasks:
        deadline = time.monotonic() + wait_timeout
        for pending in cancelled_tasks:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            pending.event.wait(timeout=remaining)


def _await_tasks_until(tasks: list[PreloadTask], deadline: float | None) -> None:
    if deadline is None or not tasks:
        return
    for pending in tasks:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        pending.event.wait(timeout=remaining)


def _unload_with_deadline(deadline: float | None, wait_timeout: float) -> tuple[list[str], Exception | None]:
    if deadline is None:
        return unload_all_models_with_status()
    remaining_io = max(0.05, deadline - time.monotonic())
    result_box: list[tuple[list[str], Exception | None]] = []
    done_ev = threading.Event()

    def _unload_worker() -> None:
        try:
            result_box.append(unload_all_models_with_status())
        except Exception as exc:
            result_box.append(([], exc))
        finally:
            done_ev.set()

    threading.Thread(target=_unload_worker, daemon=True).start()
    if done_ev.wait(timeout=remaining_io) and result_box:
        return result_box[0]
    return [], TimeoutError(f"Выгрузка моделей превысила общий лимит времени ({wait_timeout:.1f} с)")


def reset_all_models_with_status(
    *, wait_timeout: float = 0.0
) -> tuple[list[str], Exception | None, bool]:
    """Unload active models with a shared deadline and report pending preload cancellations."""
    deadline = time.monotonic() + wait_timeout if wait_timeout > 0 else None
    with _RUNTIME.preload_lock:
        cancelled_tasks = _RUNTIME.cancel_active_preloads_locked()
    _await_tasks_until(cancelled_tasks, deadline)
    unloaded, error = _unload_with_deadline(deadline, wait_timeout)
    has_pending = any(not t.event.is_set() for t in cancelled_tasks)
    return unloaded, error, has_pending


def reset_all_models(
    show_message: bool = False,
    *,
    wait_timeout: float = 0.0,
    on_report: Callable[[list[str], Exception | None, bool], None] | None = None,
) -> list[str]:
    """Unload active models from memory and optionally report the outcome via callback."""
    unloaded, error, has_pending = reset_all_models_with_status(wait_timeout=wait_timeout)
    if show_message and on_report is not None:
        on_report(unloaded, error, has_pending)
    return unloaded


def _handoff_or_should_unload_locked(task: PreloadTask, key: str) -> bool:
    """Under _RUNTIME.preload_lock, transfer loaded ownership to an active replacement or request unload."""
    replacement = _RUNTIME.current_preload
    if (
        replacement is not None
        and replacement is not task
        and not replacement.cancelled
        and normalize_model_tag(replacement.name) == key
    ):
        replacement.inherited_loaded = True
        return False
    return True


def _get_or_create_model_lock_locked(key: str) -> threading.Lock:
    existing = _RUNTIME.model_preload_locks.get(key)
    if existing is not None:
        return existing
    if len(_RUNTIME.model_preload_locks) >= 128:
        stale = [k for k, lk in _RUNTIME.model_preload_locks.items() if not lk.locked()]
        for k in stale[: len(_RUNTIME.model_preload_locks) - 127]:
            _RUNTIME.model_preload_locks.pop(k, None)
    lock = threading.Lock()
    _RUNTIME.model_preload_locks[key] = lock
    return lock


def _background_preload_worker(task: PreloadTask) -> None:
    try:
        key = normalize_model_tag(task.name)
        with _RUNTIME.preload_lock:
            model_lock = _get_or_create_model_lock_locked(key)
        with model_lock:
            with _RUNTIME.preload_lock:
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

            with _RUNTIME.preload_lock:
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
        with _RUNTIME.preload_lock:
            if task in _RUNTIME.active_preloads:
                _RUNTIME.active_preloads.remove(task)


def start_background_preload(name: str) -> None:
    """Start preloading the specified model on a background daemon thread."""
    norm_name = normalize_model_tag(name)
    with _RUNTIME.preload_lock:
        current = _RUNTIME.current_preload
        if (
            current is not None
            and normalize_model_tag(current.name) == norm_name
            and not current.event.is_set()
        ):
            return
        if current is not None and not current.event.is_set():
            current.cancelled = True
        task = PreloadTask(name)
        worker = threading.Thread(
            target=_background_preload_worker,
            args=(task,),
            daemon=True,
            name=f"Preload-{name}",
        )
        task.thread = worker
        _RUNTIME.current_preload = task
        _RUNTIME.active_preloads.append(task)
        worker.start()


def wait_for_model_ready(
    name: str | None = None,
    *,
    spinner_fn: Callable[[str, Callable[[], Any]], Any] | None = None,
) -> None:
    """Wait until the requested model preload finishes before sending a turn."""
    with _RUNTIME.preload_lock:
        task = _RUNTIME.current_preload
    if task is None:
        return
    if name and normalize_model_tag(task.name) != normalize_model_tag(name):
        return

    if task.event.is_set():
        if task.error:
            with _RUNTIME.preload_lock:
                if _RUNTIME.current_preload is task:
                    _RUNTIME.current_preload = None
            raise task.error
        return

    if spinner_fn is not None:
        spinner_fn(
            f"Догружаю {name or task.name or 'модель'} в память...",
            task.event.wait,
        )
    else:
        task.event.wait()
    if task.error:
        with _RUNTIME.preload_lock:
            if _RUNTIME.current_preload is task:
                _RUNTIME.current_preload = None
        raise task.error


def normalize_model_tag(name: str) -> str:
    return name if ":" in name else f"{name}:latest"


def resolve_installed_model(target: str | None, models: Sequence[str]) -> str | None:
    """Resolve a model name against installed models considering `:latest`."""
    if not isinstance(target, str):
        return None
    clean = target.strip()
    if not clean:
        return None
    if clean in models:
        return clean
    norm_target = normalize_model_tag(clean)
    for model in models:
        if normalize_model_tag(model) == norm_target:
            return model
    return None


def _match_active_vram_model(models: Sequence[str]) -> str | None:
    try:
        active = running_models()
    except Exception as err:
        logging.getLogger("w1x").debug("Failed to query running models: %s", err)
        return None
    for act in active:
        if act in models:
            return act
    for act in active:
        act_norm = normalize_model_tag(act)
        for m in models:
            if normalize_model_tag(m) == act_norm:
                return m
    return None


def get_last_model(models: Sequence[str]) -> str | None:
    """Return a model already loaded in VRAM, or the saved default model."""
    if not models:
        return None
    active_match = _match_active_vram_model(models)
    if active_match is not None:
        return active_match
    saved = load_user_config().get("default_model")
    resolved_saved = resolve_installed_model(saved if isinstance(saved, str) else None, models)
    if resolved_saved is not None:
        return resolved_saved
    by_norm = {normalize_model_tag(m): m for m in reversed(models)}
    for pref in ("qwen3.5:4b", "qwen2.5:7b", "qwen2.5:3b", "llama3.2:3b"):
        if (match := by_norm.get(normalize_model_tag(pref))) is not None:
            return match
    return models[0]


def save_last_model(name: str) -> bool:
    """Persist the selected default model into user config."""
    return update_user_config(
        {"default_model": name},
        load_fn=load_user_config_with_status,
        save_fn=save_user_config,
    )

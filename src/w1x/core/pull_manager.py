"""Unified Ollama model download manager and queue."""
from __future__ import annotations

import copy
import threading
import time
from typing import Any

from ..types import PullTaskSnapshot
from .pull_helpers import (
    CANCELLED_ERROR_MSG as _CANCELLED_ERROR_MSG,
)
from .pull_helpers import (
    CANCELLED_STATUS_MSG as _CANCELLED_STATUS_MSG,
)
from .pull_helpers import (
    DownloadTask,
    dedupe_model_names,
)
from .pull_helpers import close_stream_quietly as _close_stream_quietly
from .pull_helpers import extract_pull_chunk as _extract_pull_chunk
from .pull_helpers import normalize_tag as _normalize_tag

__all__ = [
    "AsyncPullManager",
    "DownloadTask",
    "GLOBAL_PULL_MANAGER",
    "dedupe_model_names",
    "pull",
]


def pull(*args: Any, **kwargs: Any) -> Any:
    """Lazy wrapper around ollama.pull with explicit timeout."""
    from .ollama_client import pull as _ollama_pull

    return _ollama_pull(*args, **kwargs)


class AsyncPullManager:
    """Thread-safe manager for background and CLI model downloads."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.tasks: dict[str, DownloadTask] = {}
        self.queue: list[str] = []
        self._worker_thread: threading.Thread | None = None
        self._worker_stop_event: threading.Event | None = None
        self._session_enqueued: list[str] = []
        self._installed_cache: set[str] | None = None
        self._last_fetch_failed: bool = False
        self._last_fetch_time: float = 0.0
        self._aborted: bool = False
        self._active_stream: Any = None

    def _is_run_cancelled_locked(
        self, task: DownloadTask, stop_event: threading.Event | None
    ) -> bool:
        return bool(
            self._aborted
            or task.cancelled
            or (stop_event is not None and stop_event.is_set())
        )

    @staticmethod
    def _mark_task_cancelled_locked(task: DownloadTask) -> None:
        task.cancelled = True
        task.status = "error"
        task.error_msg = _CANCELLED_ERROR_MSG
        task.status_msg = _CANCELLED_STATUS_MSG

    def _fetch_installed_set(self) -> set[str] | None:
        from . import models

        names, err = models.get_installed_models_with_status(show_error=False)
        if err is not None:
            return None
        return set(names)

    def refresh_installed_with_status(self, force: bool = False) -> tuple[set[str], bool]:
        """Refresh cached installed models and return (names_set, failed)."""
        now = time.monotonic()
        with self._lock:
            if not force and self._last_fetch_failed and (now - self._last_fetch_time < 3.0):
                cached = set(self._installed_cache) if self._installed_cache is not None else set()
                return cached, True
            pre_fetch_completed = {
                name: t for name, t in self.tasks.items() if t.status == "completed"
            }

        fetched = self._fetch_installed_set()
        now = time.monotonic()
        with self._lock:
            self._last_fetch_time = now
            if fetched is not None:
                norm_fetched = {_normalize_tag(m) for m in fetched}
                for name, task in list(self.tasks.items()):
                    if (
                        pre_fetch_completed.get(name) is task
                        and task.status == "completed"
                        and _normalize_tag(name) not in norm_fetched
                    ):
                        del self.tasks[name]
                self._installed_cache = fetched.union(
                    name for name, t in self.tasks.items() if t.status == "completed"
                )
                self._last_fetch_failed = False
                return set(self._installed_cache), False
            self._last_fetch_failed = True
            cached = set(self._installed_cache) if self._installed_cache is not None else set()
            return cached, True

    def refresh_installed(self, force: bool = False) -> set[str]:
        """Refresh cached installed models from Ollama outside the lock."""
        names, _ = self.refresh_installed_with_status(force=force)
        return names

    def get_installed(self) -> set[str]:
        """Return a copy of the cached installed model set."""
        with self._lock:
            if self._installed_cache is not None:
                return set(self._installed_cache)
        return self.refresh_installed()

    def begin_tracking_session(self) -> None:
        """Reset the list of models enqueued in the current catalog session."""
        with self._lock:
            self._session_enqueued.clear()

    def get_session_enqueued(self) -> list[str]:
        """Return a copy of models enqueued in the current catalog session."""
        with self._lock:
            return list(self._session_enqueued)

    def has_session_errors(self) -> bool:
        """Return True if any task in the current session ended in error."""
        with self._lock:
            for name in self._session_enqueued:
                _, task = self._resolve_task_entry_locked(name)
                if task is not None and task.status == "error":
                    return True
            return False

    def _installed_for_enqueue(self) -> set[str] | None:
        with self._lock:
            has_cache = self._installed_cache is not None
        if has_cache:
            return self.get_installed()
        installed, fetch_failed = self.refresh_installed_with_status()
        return None if fetch_failed else installed

    def _find_existing_task_status_locked(self, norm_clean: str) -> str | None:
        stale_keys = []
        for t_name, existing in self.tasks.items():
            if _normalize_tag(t_name) != norm_clean:
                continue
            if existing.status in ("queued", "downloading"):
                return "already_in_progress"
            if existing.status == "completed":
                return "already_completed"
            stale_keys.append(t_name)
        for k in stale_keys:
            self.tasks.pop(k, None)
        return None

    def enqueue(self, model_name: str) -> str:
        """Enqueue a model download if it is not already installed."""
        clean = model_name.strip()
        if not clean:
            return "empty"

        norm_clean = _normalize_tag(clean)
        installed = self._installed_for_enqueue()
        if installed is None:
            return "check_failed"
        with self._lock:
            norm_installed = {_normalize_tag(m) for m in installed}
            if norm_clean in norm_installed or (
                self._installed_cache is not None
                and norm_clean in {_normalize_tag(m) for m in self._installed_cache}
            ):
                return "already_installed"

            existing_status = self._find_existing_task_status_locked(norm_clean)
            if existing_status is not None:
                return existing_status

            self._aborted = False
            task = DownloadTask(clean)
            self.tasks[clean] = task
            self.queue.append(clean)
            if clean not in self._session_enqueued:
                self._session_enqueued.append(clean)

            if self._worker_thread is None or not self._worker_thread.is_alive():
                stop_ev = threading.Event()
                self._worker_stop_event = stop_ev
                self._worker_thread = threading.Thread(
                    target=self._worker_loop,
                    args=(stop_ev,),
                    daemon=True,
                    name="W1xPullWorker",
                )
                self._worker_thread.start()
            return "enqueued"

    def _resolve_task_entry_locked(self, model_name: str) -> tuple[str | None, DownloadTask | None]:
        clean = (model_name or "").strip()
        if not clean:
            return None, None
        task = self.tasks.get(clean)
        if task is not None:
            return clean, task
        norm_target = _normalize_tag(clean)
        for key, existing in self.tasks.items():
            if _normalize_tag(key) == norm_target:
                return key, existing
        return None, None

    def get_task(self, model_name: str) -> DownloadTask | None:
        with self._lock:
            _, task = self._resolve_task_entry_locked(model_name)
            return copy.copy(task) if task is not None else None

    def get_task_snapshot(self, model_name: str) -> PullTaskSnapshot | None:
        """Return a consistent snapshot of a download task under lock."""
        with self._lock:
            _, task = self._resolve_task_entry_locked(model_name)
            if task is None:
                return None
            return {
                "status": task.status,
                "percentage": task.percentage,
                "speed": task.speed,
                "status_msg": task.status_msg,
                "error_msg": task.error_msg,
                "completed_bytes": task.completed_bytes,
                "total_bytes": task.total_bytes,
            }

    def get_queue_position(self, model_name: str) -> int:
        with self._lock:
            resolved_key, _ = self._resolve_task_entry_locked(model_name)
            lookup_key = resolved_key or model_name.strip()
            try:
                return self.queue.index(lookup_key) + 1
            except ValueError:
                norm_target = _normalize_tag(model_name)
                for idx, item in enumerate(self.queue):
                    if _normalize_tag(item) == norm_target:
                        return idx + 1
                return 0

    def active_and_pending_count(self) -> tuple[int, int]:
        with self._lock:
            downloading = sum(1 for t in self.tasks.values() if t.status == "downloading")
            queued = len(self.queue)
            return downloading, queued

    def get_queued_models(self) -> list[str]:
        """Return a thread-safe snapshot of queued model names."""
        with self._lock:
            return list(self.queue)

    def get_active_snapshots(self) -> list[tuple[str, PullTaskSnapshot]]:
        """Return a thread-safe snapshot of all active downloading tasks."""
        with self._lock:
            return [
                (
                    name,
                    {
                        "status": task.status,
                        "percentage": task.percentage,
                        "speed": task.speed,
                        "status_msg": task.status_msg,
                        "error_msg": task.error_msg,
                        "completed_bytes": task.completed_bytes,
                        "total_bytes": task.total_bytes,
                    },
                )
                for name, task in self.tasks.items()
                if task.status == "downloading"
            ]

    def abort(self) -> None:
        """Stop the queue, detach any stalled worker, and mark tasks cancelled."""
        active_stream: Any = None
        with self._lock:
            self._aborted = True
            if self._worker_stop_event is not None:
                self._worker_stop_event.set()
            self._worker_stop_event = None
            self._worker_thread = None
            active_stream = self._active_stream
            for active_task in self.tasks.values():
                if active_task.status == "downloading":
                    self._mark_task_cancelled_locked(active_task)
            for model_name in self.queue:
                queued_task = self.tasks.get(model_name)
                if queued_task and queued_task.status == "queued":
                    self._mark_task_cancelled_locked(queued_task)
            self.queue.clear()
        _close_stream_quietly(active_stream)

    def _claim_next_task(
        self, stop_event: threading.Event | None
    ) -> tuple[str, DownloadTask] | None:
        while True:
            with self._lock:
                if (stop_event is not None and stop_event.is_set()) or not self.queue:
                    if self._worker_stop_event is stop_event:
                        self._worker_thread = None
                    return None
                current_model = self.queue.pop(0)
                task = self.tasks.get(current_model)
                if not task or self._is_run_cancelled_locked(task, stop_event):
                    if task and (task.cancelled or self._aborted):
                        self._mark_task_cancelled_locked(task)
                    continue
                task.status = "downloading"
                task.status_msg = "Подключение..."
                return current_model, task

    def _consume_pull_stream(
        self,
        task: DownloadTask,
        stream: Any,
        stop_event: threading.Event | None,
    ) -> tuple[bool, bool]:
        last_calc_time = time.monotonic()
        last_bytes = 0
        saw_success_status = False
        incomplete_progress = False
        for chunk in stream:
            with self._lock:
                if self._is_run_cancelled_locked(task, stop_event):
                    self._mark_task_cancelled_locked(task)
                    break
            status, completed, total = _extract_pull_chunk(chunk)
            if status.strip().casefold() == "success":
                saw_success_status = True
                incomplete_progress = False
            elif total > 0:
                incomplete_progress = completed < total

            now = time.monotonic()
            if completed < last_bytes:
                last_bytes = completed
                last_calc_time = now
            dt = now - last_calc_time
            if dt >= 0.4:
                speed_bps = max(0.0, (completed - last_bytes) / dt) if dt > 0 else 0.0
                speed_mb = speed_bps / (1024 * 1024)
                with self._lock:
                    task.speed = f"{speed_mb:.1f} MB/s"
                last_calc_time = now
                last_bytes = completed

            with self._lock:
                if task.cancelled or self._aborted:
                    break
                if total > 0:
                    task.completed_bytes = completed
                    task.total_bytes = total
                    task.percentage = min(100.0, (completed / total) * 100.0)
                if status:
                    task.status_msg = status
        return saw_success_status, incomplete_progress

    def _finalize_task_outcome(
        self,
        current_model: str,
        task: DownloadTask,
        *,
        saw_success_status: bool,
        incomplete_progress: bool,
        stop_event: threading.Event | None,
    ) -> None:
        with self._lock:
            need_server_check = (
                not self._is_run_cancelled_locked(task, stop_event)
                and not saw_success_status
            )
        server_confirmed = False
        if need_server_check:
            fetched_after = self._fetch_installed_set()
            if fetched_after is not None:
                norm_target = _normalize_tag(current_model)
                server_confirmed = any(
                    _normalize_tag(m) == norm_target for m in fetched_after
                )

        with self._lock:
            is_cancelled_run = self._is_run_cancelled_locked(task, stop_event)
            if is_cancelled_run:
                if task.status == "downloading":
                    self._mark_task_cancelled_locked(task)
                return
            if task.status == "error":
                return
            if (saw_success_status or server_confirmed) and not incomplete_progress:
                task.status = "completed"
                task.percentage = 100.0
                task.status_msg = "Установлена"
                if self._installed_cache is not None:
                    self._installed_cache.add(current_model)
            else:
                task.status = "error"
                task.error_msg = "Поток загрузки завершился без подтверждения успеха"
                task.status_msg = "Ошибка: не завершена"

    def _pull_single_model(
        self,
        current_model: str,
        task: DownloadTask,
        stop_event: threading.Event | None,
    ) -> None:
        stream: Any = None
        try:
            stream = pull(current_model, stream=True)
            with self._lock:
                if self._is_run_cancelled_locked(task, stop_event):
                    self._mark_task_cancelled_locked(task)
                    return
                self._active_stream = stream
            saw_success_status, incomplete_progress = self._consume_pull_stream(
                task, stream, stop_event
            )
            self._finalize_task_outcome(
                current_model,
                task,
                saw_success_status=saw_success_status,
                incomplete_progress=incomplete_progress,
                stop_event=stop_event,
            )
        except Exception as err:
            with self._lock:
                if task.cancelled or self._aborted:
                    self._mark_task_cancelled_locked(task)
                else:
                    task.status = "error"
                    task.error_msg = str(err)
                    task.status_msg = f"Ошибка: {err}"
        finally:
            with self._lock:
                if self._active_stream is stream:
                    self._active_stream = None
            _close_stream_quietly(stream)

    def _worker_loop(self, stop_event: threading.Event | None = None) -> None:
        while True:
            claimed = self._claim_next_task(stop_event)
            if claimed is None:
                break
            current_model, task = claimed
            self._pull_single_model(current_model, task, stop_event)


GLOBAL_PULL_MANAGER = AsyncPullManager()

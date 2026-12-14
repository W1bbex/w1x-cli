"""Единый менеджер загрузки и очереди моделей Ollama."""
import copy
import threading
import time
from typing import Any

from rich.markup import escape as escape_markup
from rich.progress import (
    BarColumn,
    DownloadColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeRemainingColumn,
    TransferSpeedColumn,
)

from .terminal import console
from .types import PullTaskSnapshot


def pull(*args: Any, **kwargs: Any) -> Any:
    """Ленивый вызов ollama.pull без сетевой инициализации при импорте модуля."""
    from ollama import pull as _ollama_pull

    return _ollama_pull(*args, **kwargs)


class DownloadTask:
    """Состояние загрузки одной модели Ollama."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self.status = "queued"
        self.completed_bytes = 0
        self.total_bytes = 0
        self.percentage = 0.0
        self.speed = "0.0 MB/s"
        self.status_msg = "В очереди"
        self.error_msg = ""
        self.cancelled = False

    @property
    def error(self) -> str:
        return self.error_msg


def _extract_pull_chunk(chunk: Any) -> tuple[str, int, int]:
    """Безопасно извлечь (status, completed, total) из чанка ollama.pull."""
    raw_status = getattr(chunk, "status", None)
    if raw_status is None and isinstance(chunk, dict):
        raw_status = chunk.get("status")
    status = str(raw_status or "")

    raw_completed = getattr(chunk, "completed", None)
    if raw_completed is None and isinstance(chunk, dict):
        raw_completed = chunk.get("completed")
    try:
        completed = max(0, int(raw_completed or 0))
    except (TypeError, ValueError):
        completed = 0

    raw_total = getattr(chunk, "total", None)
    if raw_total is None and isinstance(chunk, dict):
        raw_total = chunk.get("total")
    try:
        total = max(0, int(raw_total or 0))
    except (TypeError, ValueError):
        total = 0

    return status, completed, total


def _normalize_tag(name: str) -> str:
    name = name.strip()
    return name if ":" in name else f"{name}:latest"


class AsyncPullManager:
    """Единый потокобезопасный менеджер фоновой и CLI-загрузки моделей."""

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

    def _fetch_installed_set(self) -> set[str] | None:
        from . import models

        if hasattr(models, "get_installed_models_with_status"):
            try:
                names, err = models.get_installed_models_with_status(show_error=False)
                if err is not None:
                    return None
                return set(names)
            except TypeError:
                pass
        with getattr(models, "_LIST_LOCK", threading.Lock()):
            models.LAST_LIST_ERROR = None
        try:
            names = models.installed_models(show_error=False)
        except TypeError:
            names = models.installed_models()
        with getattr(models, "_LIST_LOCK", threading.Lock()):
            list_err = getattr(models, "LAST_LIST_ERROR", None)
        if list_err is not None:
            return None
        return set(names)

    def refresh_installed_with_status(self, force: bool = False) -> tuple[set[str], bool]:
        """Обновить кэш установленных моделей и вернуть (набор, флаг_ошибки)."""
        now = time.monotonic()
        with self._lock:
            if not force and self._last_fetch_failed and (now - self._last_fetch_time < 3.0):
                cached = set(self._installed_cache) if self._installed_cache is not None else set()
                return cached, True
            pre_fetch_completed = {
                name for name, t in self.tasks.items() if t.status == "completed"
            }

        fetched = self._fetch_installed_set()
        now = time.monotonic()
        with self._lock:
            self._last_fetch_time = now
            if fetched is not None:
                norm_fetched = {_normalize_tag(m) for m in fetched}
                for name, task in list(self.tasks.items()):
                    if (
                        name in pre_fetch_completed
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
        """Обновить кэш установленных моделей из Ollama вне мьютекса."""
        names, _ = self.refresh_installed_with_status(force=force)
        return names

    def get_installed(self) -> set[str]:
        """Вернуть копию набора установленных моделей."""
        with self._lock:
            if self._installed_cache is not None:
                return set(self._installed_cache)
        return self.refresh_installed()

    def begin_tracking_session(self) -> None:
        """Сбросить список задач, поставленных в текущем сеансе каталога."""
        with self._lock:
            self._session_enqueued.clear()

    def get_session_enqueued(self) -> list[str]:
        """Вернуть копию списка моделей, поставленных в текущем сеансе каталога."""
        with self._lock:
            return list(self._session_enqueued)

    def has_session_errors(self) -> bool:
        """Проверить, завершилась ли ошибкой хотя бы одна задача текущего сеанса."""
        with self._lock:
            for name in self._session_enqueued:
                _, task = self._resolve_task_entry_locked(name)
                if task is not None and task.status == "error":
                    return True
            return False

    def enqueue(self, model_name: str) -> str:
        """Поставить модель в общую очередь загрузки, если она ещё не установлена."""
        clean = model_name.strip()
        if not clean:
            return "empty"

        norm_clean = _normalize_tag(clean)
        installed = self.get_installed()
        with self._lock:
            self._aborted = False
            norm_installed = {_normalize_tag(m) for m in installed}
            if norm_clean in norm_installed or (
                self._installed_cache is not None
                and norm_clean in {_normalize_tag(m) for m in self._installed_cache}
            ):
                return "already_installed"

            stale_keys = []
            for t_name, existing in self.tasks.items():
                if _normalize_tag(t_name) == norm_clean:
                    if existing.status in ("queued", "downloading"):
                        return "already_in_progress"
                    if existing.status == "completed":
                        return "already_completed"
                    stale_keys.append(t_name)
            for k in stale_keys:
                self.tasks.pop(k, None)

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
        """Получить согласованный снимок состояния задачи под блокировкой."""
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

    def get_active_snapshots(self) -> list[tuple[str, PullTaskSnapshot]]:
        """Вернуть потокобезопасный снимок всех активных (downloading) задач."""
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

    def run_cli_pull(self, model_names: list[str]) -> bool:
        """Скачать список моделей последовательно в одной общей очереди с прогресс-баром."""
        ordered_names: list[str] = []
        seen_tags: set[str] = set()
        for raw in model_names:
            clean = raw.strip()
            if not clean:
                continue
            norm = _normalize_tag(clean)
            if norm not in seen_tags:
                seen_tags.add(norm)
                ordered_names.append(clean)

        if not ordered_names:
            console.print("[yellow]Очередь загрузки пуста.[/yellow]")
            return False

        _, list_failed = self.refresh_installed_with_status(force=True)
        if list_failed:
            from . import models as models_mod

            err = getattr(models_mod, "LAST_LIST_ERROR", None)
            details = f": {escape_markup(str(err))}" if err else "."
            console.print(f"[red]Не удалось подключиться к Ollama для проверки моделей{details}[/red]")
            return False
        console.print(f"\n[cyan]Очередь загрузки:[/cyan] {len(ordered_names)} моделей")
        tracked: list[str] = []
        already_ok = 0

        for name in ordered_names:
            res = self.enqueue(name)
            if res in ("already_installed", "already_completed"):
                console.print(f"  [green]✓ {escape_markup(name)} уже установлена.[/green]")
                already_ok += 1
            elif res in ("enqueued", "already_in_progress"):
                console.print(f"  ▶ {escape_markup(name)} — в очереди")
                tracked.append(name)

        if not tracked:
            return True

        try:
            with Progress(
                SpinnerColumn(),
                TextColumn("[bold cyan]{task.fields[model_name]}[/bold cyan]"),
                BarColumn(bar_width=36),
                TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
                DownloadColumn(),
                TransferSpeedColumn(),
                TimeRemainingColumn(),
                TextColumn("[dim]{task.description}[/dim]"),
                console=console,
            ) as progress:
                bar_ids = {
                    name: progress.add_task(
                        description="В очереди...",
                        total=100,
                        completed=0,
                        model_name=escape_markup(name),
                    )
                    for name in tracked
                }
                while True:
                    all_finished = True
                    for name in tracked:
                        snap = self.get_task_snapshot(name)
                        if snap is None:
                            continue
                        status = snap["status"]
                        bar_id = bar_ids[name]
                        if status in ("queued", "downloading"):
                            all_finished = False
                            if snap["total_bytes"] > 0:
                                progress.update(
                                    bar_id,
                                    total=snap["total_bytes"],
                                    completed=snap["completed_bytes"],
                                    description=escape_markup(snap["status_msg"]),
                                )
                            else:
                                progress.update(bar_id, description=escape_markup(snap["status_msg"]))
                        elif status == "completed":
                            total_val = snap["total_bytes"] or 100
                            progress.update(bar_id, total=total_val, completed=total_val, description="Готово")
                        elif status == "error":
                            progress.update(
                                bar_id,
                                description=f"Ошибка: {escape_markup(snap['error_msg'])}",
                            )
                    if all_finished:
                        break
                    time.sleep(0.15)
        except KeyboardInterrupt:
            self.abort()
            console.print("\n[yellow]Ожидание загрузки прервано пользователем.[/yellow]")
            return False

        self.refresh_installed()
        failed: list[str] = []
        missing: list[str] = []
        for name in tracked:
            snap = self.get_task_snapshot(name)
            if snap is None:
                missing.append(name)
            elif snap["status"] != "completed":
                failed.append(name)

        succeeded = already_ok + (len(tracked) - len(failed) - len(missing))
        for name in failed:
            snap = self.get_task_snapshot(name)
            err = snap["error_msg"] if snap and snap["error_msg"] else f"неожиданный статус: {snap['status'] if snap else 'unknown'}"
            console.print(f"[red]✗ Ошибка загрузки {escape_markup(name)}: {escape_markup(err)}[/red]")
        for name in missing:
            console.print(f"[red]✗ Задача загрузки {escape_markup(name)} потеряна или не найдена.[/red]")
        console.print(f"[bold green]Готово: {succeeded}/{len(ordered_names)} моделей доступно[/bold green]\n")
        return not failed and not missing

    def abort(self) -> None:
        """Остановить очередь загрузок, отсоединить зависший поток и пометить задачи отменёнными."""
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
                    active_task.cancelled = True
                    active_task.status = "error"
                    active_task.error_msg = "Загрузка отменена пользователем"
                    active_task.status_msg = "Отменено"
            for model_name in self.queue:
                queued_task = self.tasks.get(model_name)
                if queued_task and queued_task.status == "queued":
                    queued_task.cancelled = True
                    queued_task.status = "error"
                    queued_task.error_msg = "Загрузка отменена пользователем"
                    queued_task.status_msg = "Отменено"
            self.queue.clear()
        if active_stream is not None:
            close = getattr(active_stream, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass

    def _worker_loop(self, stop_event: threading.Event | None = None) -> None:
        while True:
            with self._lock:
                if stop_event is not None and stop_event.is_set():
                    if self._worker_stop_event is stop_event:
                        self._worker_thread = None
                    break
                if not self.queue:
                    if self._worker_stop_event is stop_event:
                        self._worker_thread = None
                    break
                current_model = self.queue.pop(0)
                task = self.tasks.get(current_model)
                if not task or task.cancelled or self._aborted or (stop_event is not None and stop_event.is_set()):
                    if task and (task.cancelled or self._aborted):
                        task.cancelled = True
                        task.status = "error"
                        task.error_msg = "Загрузка отменена пользователем"
                        task.status_msg = "Отменено"
                    continue
                task.status = "downloading"
                task.status_msg = "Подключение..."

            last_calc_time = time.monotonic()
            last_bytes = 0
            stream: Any = None
            saw_success_status = False
            incomplete_progress = False

            try:
                stream = pull(current_model, stream=True)
                with self._lock:
                    if (
                        self._aborted
                        or task.cancelled
                        or (stop_event is not None and stop_event.is_set())
                    ):
                        task.cancelled = True
                        task.status = "error"
                        task.error_msg = "Загрузка отменена пользователем"
                        task.status_msg = "Отменено"
                        continue
                    self._active_stream = stream
                for chunk in stream:
                    with self._lock:
                        if (
                            self._aborted
                            or task.cancelled
                            or (stop_event is not None and stop_event.is_set())
                        ):
                            task.cancelled = True
                            task.status = "error"
                            task.error_msg = "Загрузка отменена пользователем"
                            task.status_msg = "Отменено"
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

                server_confirmed = False
                if not self._aborted and not task.cancelled and not saw_success_status:
                    fetched_after = self._fetch_installed_set()
                    if fetched_after is not None:
                        norm_target = _normalize_tag(current_model)
                        server_confirmed = any(
                            _normalize_tag(m) == norm_target for m in fetched_after
                        )

                with self._lock:
                    is_cancelled_run = (
                        self._aborted
                        or task.cancelled
                        or (stop_event is not None and stop_event.is_set())
                    )
                    if not is_cancelled_run and task.status != "error":
                        if saw_success_status and not incomplete_progress:
                            task.status = "completed"
                            task.percentage = 100.0
                            task.status_msg = "Установлена"
                            if self._installed_cache is not None:
                                self._installed_cache.add(current_model)
                        elif server_confirmed and not incomplete_progress:
                            task.status = "completed"
                            task.percentage = 100.0
                            task.status_msg = "Установлена"
                            if self._installed_cache is not None:
                                self._installed_cache.add(current_model)
                        else:
                            task.status = "error"
                            task.error_msg = "Поток загрузки завершился без подтверждения успеха"
                            task.status_msg = "Ошибка: не завершена"
                    elif is_cancelled_run and task.status == "downloading":
                        task.cancelled = True
                        task.status = "error"
                        task.error_msg = "Загрузка отменена пользователем"
                        task.status_msg = "Отменено"

            except Exception as err:
                with self._lock:
                    if task.cancelled or self._aborted:
                        task.cancelled = True
                        task.status = "error"
                        task.error_msg = "Загрузка отменена пользователем"
                        task.status_msg = "Отменено"
                    else:
                        task.status = "error"
                        task.error_msg = str(err)
                        task.status_msg = f"Ошибка: {err}"
            finally:
                with self._lock:
                    if self._active_stream is stream:
                        self._active_stream = None
                if stream is not None:
                    close = getattr(stream, "close", None)
                    if callable(close):
                        try:
                            close()
                        except Exception:
                            pass


GLOBAL_PULL_MANAGER = AsyncPullManager()

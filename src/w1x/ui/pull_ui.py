"""Terminal UI progress bar and summary output for batch model pulls."""
from __future__ import annotations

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

from ..core import models as models_mod
from ..core.pull_manager import AsyncPullManager, dedupe_model_names
from .terminal import console


def track_cli_progress(
    manager: AsyncPullManager,
    tracked: list[str],
    *,
    console_obj: Any | None = None,
) -> bool:
    """Render a Rich progress bar for the download queue until completion."""
    target_console = console if console_obj is None else console_obj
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
            console=target_console,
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
                    snap = manager.get_task_snapshot(name)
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
        manager.abort()
        target_console.print("\n[yellow]Ожидание загрузки прервано пользователем.[/yellow]")
        return False
    return True


def report_cli_pull_summary(
    manager: AsyncPullManager,
    ordered_names: list[str],
    tracked: list[str],
    already_ok: int,
    *,
    console_obj: Any | None = None,
) -> bool:
    """Print final CLI pull summary and return True if all succeeded."""
    target_console = console if console_obj is None else console_obj
    failed: list[str] = []
    missing: list[str] = []
    for name in tracked:
        snap = manager.get_task_snapshot(name)
        if snap is None:
            missing.append(name)
        elif snap["status"] != "completed":
            failed.append(name)

    succeeded = already_ok + (len(tracked) - len(failed) - len(missing))
    for name in failed:
        snap = manager.get_task_snapshot(name)
        err = (
            snap["error_msg"]
            if snap and snap["error_msg"]
            else f"неожиданный статус: {snap['status'] if snap else 'unknown'}"
        )
        target_console.print(f"[red]✗ Ошибка загрузки {escape_markup(name)}: {escape_markup(err)}[/red]")
    for name in missing:
        target_console.print(f"[red]✗ Задача загрузки {escape_markup(name)} потеряна или не найдена.[/red]")
    summary_style = "bold green" if not failed and not missing and succeeded > 0 else ("bold yellow" if succeeded > 0 else "bold red")
    target_console.print(f"[{summary_style}]Готово: {succeeded}/{len(ordered_names)} моделей доступно[/{summary_style}]\n")
    return not failed and not missing


def run_cli_pull(
    manager: AsyncPullManager,
    model_names: list[str],
    *,
    console_obj: Any | None = None,
) -> bool:
    """Download a list of models sequentially through the shared queue."""
    target_console = console if console_obj is None else console_obj
    ordered_names = dedupe_model_names(model_names)
    if not ordered_names:
        target_console.print("[yellow]Очередь загрузки пуста.[/yellow]")
        return False

    _, list_failed = manager.refresh_installed_with_status(force=True)
    if list_failed:
        err = models_mod.get_last_list_error()
        details = f": {escape_markup(str(err))}" if err else "."
        target_console.print(f"[red]Не удалось подключиться к Ollama для проверки моделей{details}[/red]")
        return False

    target_console.print(f"\n[cyan]Очередь загрузки:[/cyan] {len(ordered_names)} моделей")
    tracked: list[str] = []
    already_ok = 0
    enqueue_failed = False
    for name in ordered_names:
        res = manager.enqueue(name)
        if res in ("already_installed", "already_completed"):
            target_console.print(f"  [green]✓ {escape_markup(name)} уже установлена.[/green]")
            already_ok += 1
        elif res in ("enqueued", "already_in_progress"):
            target_console.print(f"  ▶ {escape_markup(name)} — в очереди")
            tracked.append(name)
        else:
            enqueue_failed = True
            target_console.print(
                f"  [red]✗ Не удалось поставить {escape_markup(name)} в очередь ({escape_markup(res)}).[/red]"
            )

    if not tracked:
        return not enqueue_failed
    if not track_cli_progress(manager, tracked, console_obj=target_console):
        return False
    ok = report_cli_pull_summary(
        manager, ordered_names, tracked, already_ok, console_obj=target_console
    )
    manager.refresh_installed()
    return ok and not enqueue_failed

"""Interactive Ollama model catalog and first-run setup wizard."""
from __future__ import annotations

import os
import shutil
import time
from collections.abc import Sequence
from typing import Any

from prompt_toolkit.formatted_text import HTML
from rich.live import Live
from rich.markup import escape as escape_markup
from rich.panel import Panel
from rich.text import Text

from ..config import load_user_config_with_status, save_user_config, update_user_config
from ..core.catalog import MODEL_CATALOG, CatalogItem
from ..core.hardware import classify_model_fit, detect_hardware
from ..core.pull_manager import GLOBAL_PULL_MANAGER
from ..types import HardwareInfo
from .catalog_render import (
    append_cursor_hints as _append_cursor_hints,
)
from .catalog_render import (
    apply_catalog_nav as _apply_catalog_nav,
)
from .catalog_render import (
    render_catalog_header as _render_catalog_header,
)
from .key_input import (
    cooked_terminal_mode,
    poll_key_crossplatform,
    raw_terminal_mode,
)
from .prompts import secondary_session
from .terminal import console


def _resolve_catalog_item_status(
    item: CatalogItem,
    fit: str,
    installed_set: set[str],
    norm_installed: set[str],
    is_apple_silicon: bool,
) -> tuple[str, str, bool, bool, bool]:
    """Return (status_text, style, installed, downloading, queued)."""
    name = item["name"]
    is_custom = item.get("category") == "custom"
    norm_name = name if ":" in name else f"{name}:latest"
    snap = GLOBAL_PULL_MANAGER.get_task_snapshot(name)
    is_installed = (
        name in installed_set
        or norm_name in norm_installed
        or (snap is not None and snap["status"] == "completed")
    )
    is_downloading = snap is not None and snap["status"] == "downloading"
    is_queued = snap is not None and snap["status"] == "queued"

    if snap is not None and is_downloading:
        return f"Загрузка {snap['percentage']:>2.0f}% ({snap['speed']})", "bold cyan", is_installed, True, False
    if is_queued:
        pos = GLOBAL_PULL_MANAGER.get_queue_position(name)
        label = f"В очереди #{pos}" if pos > 0 else "В очереди"
        return label, "bold yellow", is_installed, False, True
    if snap is not None and snap["status"] == "error":
        err_hint = (snap["error_msg"] or "сбой").splitlines()[0][:18]
        return f"Ошибка: {err_hint}", "bold red", is_installed, False, False
    if is_installed:
        return "Установлена", "bold green", True, False, False
    if is_custom:
        return "Ввести тег", "dim", False, False, False
    if fit == "green":
        return ("Легко (Memory)" if is_apple_silicon else "Легко (VRAM)"), "green", False, False, False
    if fit == "orange":
        return "В RAM (медленнее)", "rgb(255,170,0)", False, False, False
    return "Не потянет", "bold red", False, False, False


def _render_catalog_row(
    t: Text,
    index: int,
    item: CatalogItem,
    *,
    is_selected: bool,
    hw: HardwareInfo,
    installed_set: set[str],
    norm_installed: set[str],
    is_apple_silicon: bool,
    effective_vram: float,
    ram_gb: float,
    name_col_w: int,
    mem_col_w: int,
) -> None:
    name = item["name"]
    size = item["size_gb"]
    vram_min = item["vram_min"]
    fit = classify_model_fit(vram_min, size, hw)
    status_text, status_style, is_installed, is_downloading, is_queued = (
        _resolve_catalog_item_status(item, fit, installed_set, norm_installed, is_apple_silicon)
    )
    disp_name = name if len(name) <= name_col_w else (name[: name_col_w - 3] + "...")
    size_str = f"{size:.1f} GB" if size > 0 else "   --   "
    vram_str = f"~{vram_min:.1f} GB" if vram_min > 0 else "    --    "
    row_content = f"  {index+1:>2}. {disp_name:<{name_col_w}} {size_str:>8}   {vram_str:>{mem_col_w}}   "
    if not is_selected:
        t.append(row_content)
        t.append(f"{status_text:<18}\n", style=status_style)
        return
    t.append(row_content, style="bold black on bright_white")
    t.append(f"{status_text:<18}\n", style=f"{status_style} on bright_white")
    _append_cursor_hints(
        t,
        item,
        fit,
        is_installed=is_installed,
        is_downloading=is_downloading,
        is_queued=is_queued,
        is_apple_silicon=is_apple_silicon,
        effective_vram=effective_vram,
        ram_gb=ram_gb,
    )


def _render_catalog(
    items: Sequence[CatalogItem],
    cursor: int,
    scroll_offset: int,
    page_size: int,
    hw: HardwareInfo,
    notification: str = "",
) -> Text:
    vram_gb = hw["vram_gb"]
    gpu_name = hw["gpu_name"]
    ram_gb = hw["ram_gb"]
    is_apple_silicon = "Apple Silicon" in gpu_name
    effective_vram = max(0.0, vram_gb - 1.0) if not is_apple_silicon else vram_gb
    installed_set = GLOBAL_PULL_MANAGER.get_installed()
    norm_installed = {
        inst_name if ":" in inst_name else f"{inst_name}:latest"
        for inst_name in installed_set
    }
    total = len(items)

    term_cols = shutil.get_terminal_size(fallback=(80, 24)).columns
    is_narrow = term_cols < 96
    name_col_w = 18 if term_cols < 65 else (26 if is_narrow else 38)
    mem_header = "Память" if is_narrow else "Потребление памяти"
    mem_col_w = 10 if is_narrow else 18
    divider_len = max(20, min(86, term_cols - 2))

    t = Text()
    _render_catalog_header(
        t,
        is_apple_silicon=is_apple_silicon,
        gpu_name=gpu_name,
        vram_gb=vram_gb,
        effective_vram=effective_vram,
        ram_gb=ram_gb,
        name_col_w=name_col_w,
        mem_header=mem_header,
        mem_col_w=mem_col_w,
        divider_len=divider_len,
        cursor=cursor,
        total=total,
    )

    if scroll_offset > 0:
        t.append(f"      ▲  ... еще {scroll_offset} выше (листайте ↑) ...\n", style="dim cyan")

    visible_end = min(total, scroll_offset + page_size)
    for i in range(scroll_offset, visible_end):
        _render_catalog_row(
            t,
            i,
            items[i],
            is_selected=(i == cursor),
            hw=hw,
            installed_set=installed_set,
            norm_installed=norm_installed,
            is_apple_silicon=is_apple_silicon,
            effective_vram=effective_vram,
            ram_gb=ram_gb,
            name_col_w=name_col_w,
            mem_col_w=mem_col_w,
        )

    if visible_end < total:
        t.append(f"      ▼  ... еще {total - visible_end} ниже (листайте ↓) ...\n", style="dim cyan")

    t.append(" " + chr(0x2500) * divider_len + "\n", style="dim")
    active_cnt, pending_cnt = GLOBAL_PULL_MANAGER.active_and_pending_count()
    if active_cnt > 0 or pending_cnt > 0:
        t.append(f" ▶ Загрузка: {active_cnt} качается  |  В очереди: {pending_cnt}   ", style="bold cyan")
    t.append(f" {notification}\n" if notification else "\n", style="bold yellow" if notification else None)

    hint_line = (
        " ↑↓/PgUp/PgDn — выбор   Enter — скачать   q/Esc — выход\n"
        if is_narrow
        else " Стрелки ↑↓ / PgUp PgDn — выбор       Enter — скачать / в очередь       q / Esc — выход\n"
    )
    t.append(hint_line, style="dim")
    return t


def _enqueue_status_message(res: str, model_name: str) -> str:
    if res == "already_installed":
        return f"✓ {model_name} уже установлена"
    if res == "already_in_progress":
        return f"⏳ {model_name} уже качается или в очереди"
    if res == "already_completed":
        return f"✓ {model_name} уже скачана"
    if res == "enqueued":
        return f"▶ {model_name} добавлена в очередь загрузки"
    if res == "check_failed":
        return "✗ Не удалось проверить установленные модели в Ollama"
    return ""


def _confirm_red_fit_download(live: Live, chosen: CatalogItem, hw: HardwareInfo) -> bool:
    model_name = chosen["name"]
    live.stop()
    console.print()
    is_apple = "Apple" in hw.get("gpu_name", "")
    hw_desc = (
        f"На вашем Mac доступно ~{hw['ram_gb']:.0f} GB объединённой памяти (Unified Memory).\n"
        if is_apple
        else f"На вашем ПК доступно ~{hw['vram_gb']:.0f} GB VRAM + {hw['ram_gb']:.0f} GB RAM.\n"
    )
    console.print(
        f"[bold red]⚠️ Внимание:[/bold red] Модель [bold]{escape_markup(model_name)}[/bold] требует ~{chosen['vram_min']:.1f} GB памяти.\n"
        f"{hw_desc}"
        "[yellow]Модель может вызвать зависание системы или не запуститься.[/yellow]"
    )
    with cooked_terminal_mode():
        try:
            ans = secondary_session.prompt(
                HTML("<b><ansired>Всё равно скачать? (y/n) › </ansired></b>")
            ).strip().lower()
        except (KeyboardInterrupt, EOFError):
            ans = "n"
    live.start()
    return ans in ("y", "yes", "д", "да")


def _handle_catalog_enter(
    live: Live,
    chosen: CatalogItem,
    hw: HardwareInfo,
) -> tuple[str | None, str]:
    if chosen.get("category") == "custom":
        live.stop()
        with cooked_terminal_mode():
            try:
                raw = secondary_session.prompt(
                    HTML("<b><ansigreen>Тег модели из Ollama › </ansigreen></b>")
                ).strip()
            except (KeyboardInterrupt, EOFError):
                raw = ""
        live.start()
        if not raw:
            return None, ""
        res = GLOBAL_PULL_MANAGER.enqueue(raw)
        return (raw if res not in ("empty", "check_failed") else None), _enqueue_status_message(res, raw)

    model_name = chosen["name"]
    if classify_model_fit(chosen["vram_min"], chosen["size_gb"], hw) == "red":
        if not _confirm_red_fit_download(live, chosen, hw):
            return None, f"Загрузка {model_name} отменена"

    res = GLOBAL_PULL_MANAGER.enqueue(model_name)
    return (model_name if res != "check_failed" else None), _enqueue_status_message(res, model_name)


def _compute_catalog_page_size() -> int:
    term_height = shutil.get_terminal_size((80, 25)).lines
    return max(2, min(12, term_height - 12))


def _adjust_scroll_offset(cursor: int, scroll_offset: int, page_size: int) -> int:
    if cursor < scroll_offset:
        return cursor
    if cursor >= scroll_offset + page_size:
        return cursor - page_size + 1
    return scroll_offset


def _run_catalog_loop(live: Live, items: Sequence[CatalogItem], hw: HardwareInfo, *, manager: Any | None = None) -> str | None:
    if not items:
        return None
    active_mgr = GLOBAL_PULL_MANAGER if manager is None else manager
    cursor = 0
    scroll_offset = 0
    total = len(items)
    notification = ""
    last_selected_model: str | None = None
    page_size = _compute_catalog_page_size()
    last_render = time.monotonic()
    init_active, init_pending = active_mgr.active_and_pending_count()
    was_queue_active = init_active > 0 or init_pending > 0

    with raw_terminal_mode():
        while True:
            new_page_size = _compute_catalog_page_size()
            needs_render = new_page_size != page_size
            page_size = new_page_size
            action = poll_key_crossplatform()
            if action:
                notification = ""
                needs_render = True
                if action == "EXIT":
                    break
                if action == "ENTER":
                    selected, notification = _handle_catalog_enter(live, items[cursor], hw)
                    if selected is not None:
                        last_selected_model = selected
                else:
                    next_cursor = _apply_catalog_nav(action, cursor, total, page_size)
                    if next_cursor is not None:
                        cursor = next_cursor

            scroll_offset = _adjust_scroll_offset(cursor, scroll_offset, page_size)
            now = time.monotonic()
            active_cnt, pending_cnt = active_mgr.active_and_pending_count()
            has_active = active_cnt > 0 or pending_cnt > 0
            if needs_render or (was_queue_active and not has_active) or (has_active and (now - last_render) >= 0.25):
                live.update(_render_catalog(items, cursor, scroll_offset, page_size, hw, notification), refresh=True)
                last_render = now
            was_queue_active = has_active
            if os.name == "nt":
                time.sleep(0.04)
    return last_selected_model


def interactive_model_catalog(*, pull_manager: Any | None = None) -> str | None:
    """Display the interactive model catalog with scrolling and download queue."""
    active_mgr = GLOBAL_PULL_MANAGER if pull_manager is None else pull_manager
    hw = detect_hardware()
    if hasattr(active_mgr, "begin_tracking_session"):
        active_mgr.begin_tracking_session()
    active_mgr.refresh_installed()
    items = MODEL_CATALOG
    page_size = _compute_catalog_page_size()
    console.print()
    try:
        with Live(_render_catalog(items, 0, 0, page_size, hw, ""), console=console, auto_refresh=False, transient=True) as live:
            return _run_catalog_loop(live, items, hw, manager=active_mgr)
    except KeyboardInterrupt:
        return None


def _report_failed_downloads(watched_models: set[str], *, manager: Any | None = None) -> bool:
    active_mgr = GLOBAL_PULL_MANAGER if manager is None else manager
    failed_models: list[tuple[str, str]] = []
    for model_name in sorted(watched_models):
        snap = active_mgr.get_task_snapshot(model_name)
        if snap is not None and snap["status"] == "error":
            failed_models.append((model_name, snap["error_msg"] or "Сбой загрузки"))
    for model_name, err_msg in failed_models:
        console.print(
            f"[red]✗ Ошибка загрузки {escape_markup(model_name)}: {escape_markup(err_msg)}[/red]"
        )
    return not failed_models


def wait_for_download_queue(*, pull_manager: Any | None = None) -> bool:
    """Wait until all active and queued model downloads complete."""
    active_mgr = GLOBAL_PULL_MANAGER if pull_manager is None else pull_manager
    session_models = active_mgr.get_session_enqueued() if hasattr(active_mgr, "get_session_enqueued") else []
    watched_models: set[str] = set(session_models)
    active_cnt, pending_cnt = active_mgr.active_and_pending_count()
    if active_cnt == 0 and pending_cnt == 0:
        return _report_failed_downloads(watched_models, manager=active_mgr)

    console.print(
        "\n[cyan]Ожидание завершения загрузок из каталога... (Ctrl+C — отменить ожидание фоновых задач)[/cyan]"
    )
    watched_models.update(
        name for name, _ in active_mgr.get_active_snapshots()
    )
    watched_models.update(active_mgr.get_queued_models())

    interrupted = False
    try:
        with Live(console=console, auto_refresh=False, transient=True) as live:
            while True:
                active_cnt, pending_cnt = active_mgr.active_and_pending_count()
                if active_cnt == 0 and pending_cnt == 0:
                    break
                active_snapshots = active_mgr.get_active_snapshots()
                for name, _ in active_snapshots:
                    watched_models.add(name)
                active_str_parts = [
                    f"{name}: {snap['percentage']:>2.0f}% ({snap['speed']})"
                    for name, snap in active_snapshots
                ]
                line_text = " | ".join(active_str_parts) if active_str_parts else "Подготовка..."
                if pending_cnt > 0:
                    line_text += f" (+{pending_cnt} в очереди)"
                live.update(Text(f"  ▶ {line_text}", style="cyan"), refresh=True)
                time.sleep(0.25)
    except KeyboardInterrupt:
        interrupted = True
        console.print("\n[yellow]Ожидание завершения загрузок прервано. Загрузки продолжаются в фоне.[/yellow]")
    finally:
        active_mgr.refresh_installed(force=True)

    if interrupted:
        return False
    return _report_failed_downloads(watched_models, manager=active_mgr)


def first_time_setup_wizard() -> str | None:
    """First-run wizard for downloading a starter model."""
    console.print()
    console.print(
        Panel(
            "[bold]Добро пожаловать в W1x![/bold]\n"
            "В вашей Ollama пока нет моделей.\n"
            "Выберите стартовую модель -- W1x скачает её и сохранит как модель по умолчанию.",
            title="Первый запуск W1x",
            border_style="green",
            padding=(1, 2),
        )
    )

    selected = interactive_model_catalog()
    if not selected:
        return None

    snap = GLOBAL_PULL_MANAGER.get_task_snapshot(selected)
    if snap and snap["status"] in ("queued", "downloading"):
        console.print(
            f"\n[cyan]Ожидание завершения загрузки {escape_markup(selected)}... (Ctrl+C — отменить ожидание)[/cyan]"
        )
        try:
            with Live(console=console, auto_refresh=False, transient=True) as live:
                while True:
                    snap = GLOBAL_PULL_MANAGER.get_task_snapshot(selected)
                    if snap is None or snap["status"] not in ("queued", "downloading"):
                        break
                    live.update(
                        Text(
                            f"  ▶ {selected}: {snap['percentage']:>3.0f}% ({snap['speed']}) — {snap['status_msg']}",
                            style="cyan",
                        ),
                        refresh=True,
                    )
                    time.sleep(0.25)
        except KeyboardInterrupt:
            console.print("\n[yellow]Ожидание загрузки прервано пользователем.[/yellow]")
            return None

    snap = GLOBAL_PULL_MANAGER.get_task_snapshot(selected)
    if snap and snap["status"] == "error":
        wait_for_download_queue()
        norm_selected = selected if ":" in selected else f"{selected}:latest"
        completed_other = [
            name
            for name in GLOBAL_PULL_MANAGER.get_installed()
            if (name if ":" in name else f"{name}:latest") != norm_selected
        ]
        if completed_other:
            failed_name = selected
            selected = sorted(completed_other)[0]
            console.print(
                f"[yellow]⚠ Не удалось скачать {escape_markup(failed_name)} "
                f"({escape_markup(snap['error_msg'] or 'Сбой соединения')}). "
                f"В качестве стартовой выбрана установленная модель {escape_markup(selected)}.[/yellow]"
            )
        else:
            console.print(
                Panel(
                    f"[bold red]Ошибка загрузки {escape_markup(selected)}: {escape_markup(snap['error_msg'] or 'Сбой соединения')}[/bold red]\n"
                    "Модель не была установлена как модель по умолчанию.\n"
                    "[dim]Попробуйте скачать повторно через /pull[/dim]",
                    title="Ошибка загрузки",
                    border_style="red",
                    padding=(1, 2),
                )
            )
            return None
    else:
        if wait_for_download_queue() is False:
            console.print(
                f"[yellow]Загрузка {escape_markup(selected)} не завершена; "
                "модель по умолчанию не изменена.[/yellow]"
            )
            return None

    if not update_user_config({"default_model": selected}, load_fn=load_user_config_with_status, save_fn=save_user_config):
        console.print("[yellow]Предупреждение: модель скачана, но не удалось сохранить её как модель по умолчанию.[/yellow]")
    console.print(f"[bold green]✓ Стартовая модель {escape_markup(selected)} готова к работе![/bold green]")
    return selected

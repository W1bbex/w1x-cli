"""Интерактивные меню выбора модели и конфигурации W1x CLI."""
import os
import shutil
import time
from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from typing import Any

from prompt_toolkit.formatted_text import HTML
from rich.live import Live
from rich.markup import escape as escape_markup
from rich.panel import Panel

from . import models as models_mod
from .catalog_ui import (
    first_time_setup_wizard,
    interactive_model_catalog,
    wait_for_download_queue,
)
from .config import (
    is_stats_enabled,
    load_user_config_with_status,
    save_user_config,
    update_user_config,
)
from .key_input import poll_key_crossplatform, raw_terminal_mode
from .models import (
    _normalize_model_tag,
    get_last_model,
    reset_all_models,
    resolve_installed_model,
    running_models,
    save_last_model,
    unload_all_models,
    vram_models,
)
from .prompts import secondary_session
from .pull_manager import GLOBAL_PULL_MANAGER
from .terminal import console


def installed_models() -> list[str]:
    """Вернуть установленные модели через текущую ссылку модуля models."""
    return models_mod.installed_models()


_DEFAULT_UI_INSTALLED_MODELS = installed_models
_DEFAULT_UI_RUNNING_MODELS = running_models


def _get_active_vram_models() -> set[str]:
    """Вернуть активные в VRAM модели с поддержкой подмены running_models в тестах."""
    try:
        if running_models is _DEFAULT_UI_RUNNING_MODELS:
            return vram_models()
        return set(running_models())
    except Exception:
        return set()


def render_models_panel(
    models: Sequence[str],
    selected_idx: int,
    active_in_vram: AbstractSet[str],
    page_size: int = 10,
    *,
    interactive: bool = True,
) -> Panel:
    """Отрисовать панель моделей с подсветкой текущего курсора и пагинацией при длинном списке."""
    lines: list[str] = []
    total_items = len(models) + (1 if interactive else 0)
    active_exact = set(active_in_vram)
    active_norm = {_normalize_model_tag(act) for act in active_in_vram}

    effective_page_size = max(1, page_size)
    if total_items == 0:
        lines.append("   [dim]Нет установленных моделей.[/dim]")
        scroll_offset = 0
        visible_end = 0
    elif interactive and total_items > effective_page_size:
        scroll_offset = max(0, min(selected_idx - effective_page_size // 2, total_items - effective_page_size))
        visible_end = min(total_items, scroll_offset + effective_page_size)
    else:
        scroll_offset = 0
        visible_end = total_items

    if scroll_offset > 0:
        lines.append(f"   [dim cyan]▲  ... еще {scroll_offset} выше (листайте ↑) ...[/dim cyan]")

    for i in range(scroll_offset, visible_end):
        is_cursor = interactive and i == selected_idx
        if i < len(models):
            name = models[i]
            safe_name = escape_markup(name)
            padded_name = f"{safe_name}{' ' * max(0, 35 - len(name))}"
            is_warm = (name in active_exact) or (_normalize_model_tag(name) in active_norm)
            num_str = f"{i+1:2d}."
            tag_str = "  [VRAM]" if is_warm else ""

            if is_cursor:
                raw_len = len(f" > {num_str} {name:<35} {tag_str}  [ВЫБРАНА - Enter]")
                line_content = f" > {num_str} {padded_name} {tag_str}  [ВЫБРАНА - Enter]{' ' * max(0, 78 - raw_len)}"
                lines.append(f"[bold black on bright_white]{line_content}[/bold black on bright_white]")
            else:
                lines.append(f"   [cyan]{num_str}[/cyan] [white]{padded_name}[/white] [dim magenta]{tag_str}[/dim magenta]")
        else:
            num_str = " +."
            label = "+ Скачать новую модель из библиотеки Ollama (Тир-Лист)"
            if is_cursor:
                line_content = f" > {num_str} {label}"
                lines.append(f"\n[bold black on bright_cyan]{line_content:<78}[/bold black on bright_cyan]")
            else:
                lines.append(f"\n   [cyan]{num_str}[/cyan] [dim cyan]{label}[/dim cyan]")

    if visible_end < total_items:
        lines.append(f"   [dim cyan]▼  ... еще {total_items - visible_end} ниже (листайте ↓) ...[/dim cyan]")

    return Panel(
        "\n".join(lines),
        title="[bold]Установленные модели Ollama[/bold]",
        subtitle="[dim]↑ / ↓ — выбор стрелками  •  Enter — подтвердить  •  q — выход[/dim]" if interactive else None,
        border_style="green",
        padding=(0, 1),
    )


def _find_model_index(models: Sequence[str], target: str | None) -> int:
    resolved = resolve_installed_model(target, models)
    if resolved is not None:
        return list(models).index(resolved)
    return 0


def print_models(models: Sequence[str], default_model: str | None = None) -> None:
    """Вывести список установленных моделей и пометить модели в VRAM."""
    active_in_vram = _get_active_vram_models()
    idx = _find_model_index(models, default_model)
    console.print(render_models_panel(models, idx, active_in_vram, interactive=False))


def choose_model(current: str | None = None) -> str | None:
    """Интерактивно выбрать активную модель или запустить загрузку новой."""
    if models_mod.installed_models is models_mod._DEFAULT_INSTALLED_MODELS and installed_models is _DEFAULT_UI_INSTALLED_MODELS:
        models, list_err = models_mod.get_installed_models_with_status()
    else:
        models = installed_models()
        list_err = None if models else models_mod.LAST_LIST_ERROR

    if not models:
        if list_err is not None:
            return None
        new_model = first_time_setup_wizard()
        if new_model:
            models = installed_models()
        if not models:
            console.print("[yellow]Модель не выбрана.[/yellow]")
            return None

    valid_current = current if current and current not in {"не выбрана", "None"} else None
    default_model = resolve_installed_model(valid_current, models) or get_last_model(models)
    selected_idx = _find_model_index(models, default_model)
    total_items = len(models) + 1

    active_in_vram = _get_active_vram_models()

    console.print()
    term_height = shutil.get_terminal_size((80, 25)).lines
    page_size = max(4, min(12, term_height - 10))
    try:
        with Live(
            render_models_panel(models, selected_idx, active_in_vram, page_size=page_size),
            console=console,
            auto_refresh=False,
            transient=True,
        ) as live:
            with raw_terminal_mode():
                while True:
                    term_height = shutil.get_terminal_size((80, 25)).lines
                    page_size = max(4, min(12, term_height - 10))
                    action = poll_key_crossplatform()
                    if action:
                        prev_idx = selected_idx
                        if action == "UP":
                            selected_idx = (selected_idx - 1) % total_items
                        elif action == "DOWN":
                            selected_idx = (selected_idx + 1) % total_items
                        elif action == "PGUP":
                            selected_idx = max(0, selected_idx - page_size)
                        elif action == "PGDN":
                            selected_idx = min(total_items - 1, selected_idx + page_size)
                        elif action == "HOME":
                            selected_idx = 0
                        elif action == "END":
                            selected_idx = total_items - 1
                        elif action == "ENTER":
                            break
                        elif action == "EXIT":
                            return None
                        elif action.isascii() and action.isdigit():
                            num = int(action)
                            if 1 <= num <= len(models):
                                selected_idx = num - 1
                                break
                        if selected_idx != prev_idx:
                            live.update(
                                render_models_panel(models, selected_idx, active_in_vram, page_size=page_size),
                                refresh=True,
                            )
                    if os.name == "nt":
                        time.sleep(0.04)
    except KeyboardInterrupt:
        return None

    if selected_idx == len(models):
        if not models:
            downloaded = first_time_setup_wizard()
        else:
            selected_from_catalog = interactive_model_catalog()
            session_enqueued = (
                list(GLOBAL_PULL_MANAGER.get_session_enqueued())
                if hasattr(GLOBAL_PULL_MANAGER, "get_session_enqueued")
                else []
            )
            wait_for_download_queue()
            new_models = installed_models()
            diff = [m for m in new_models if resolve_installed_model(m, models) is None]
            candidates: list[str] = []
            for item in ([selected_from_catalog] if selected_from_catalog else []) + list(reversed(session_enqueued)):
                if item and item not in candidates:
                    candidates.append(item)
            downloaded = None
            for cand in candidates:
                resolved = resolve_installed_model(cand, diff) or resolve_installed_model(cand, new_models)
                if resolved is not None:
                    downloaded = resolved
                    break
            if downloaded is None and not candidates:
                downloaded = diff[0] if diff else None

        if downloaded:
            save_last_model(downloaded)
            return downloaded
        resolved_default = resolve_installed_model(default_model, models)
        return resolved_default if resolved_default is not None else (models[0] if models else None)

    chosen = models[selected_idx]
    save_last_model(chosen)
    console.print(
        render_models_panel(
            models, selected_idx, active_in_vram, page_size=page_size, interactive=False
        )
    )
    return chosen


def _safe_config_int(raw: Any, default: int) -> int:
    if isinstance(raw, bool):
        return default
    try:
        return int(raw)
    except (TypeError, ValueError):
        return default


def interactive_config_menu() -> bool:
    """Интерактивное меню настройки W1x CLI. Возвращает True, если модель по умолчанию менялась."""
    def _persist_setting(updates: dict[str, Any]) -> bool:
        if update_user_config(
            updates,
            load_fn=load_user_config_with_status,
            save_fn=save_user_config,
        ):
            return True
        console.print("[red]Ошибка: не удалось сохранить настройки на диск (config.json не перезаписан).[/red]")
        return False

    model_changed = False
    while True:
        loaded_cfg, cfg_ok = load_user_config_with_status()
        cfg: dict[str, Any] = dict(loaded_cfg)
        raw_default = cfg.get("default_model")
        current_m = (
            str(raw_default)
            if isinstance(raw_default, str) and raw_default.strip() and raw_default not in {"не выбрана", "None"}
            else "не выбрана"
        )
        keep_mins = _safe_config_int(cfg.get("keep_alive_minutes", 30), 30)
        ctx_tokens = _safe_config_int(cfg.get("context_tokens", 8192), 8192)
        stats = is_stats_enabled(cfg)
        if not cfg_ok:
            console.print("[yellow]Предупреждение: не удалось прочитать config.json — показаны значения по умолчанию, сохранение заблокировано.[/yellow]")

        console.print()
        console.print(
            Panel(
                f"[bold cyan]1.[/bold cyan] Модель по умолчанию: [bold green]{escape_markup(current_m)}[/bold green]\n"
                f"[bold cyan]2.[/bold cyan] Удержание в VRAM (Keep-Alive): [bold yellow]{keep_mins} мин[/bold yellow] [dim](0 = мгновенная выгрузка)[/dim]\n"
                f"[bold cyan]3.[/bold cyan] Размер контекста (num_ctx): [bold magenta]{ctx_tokens} токенов[/bold magenta] (~{int(ctx_tokens*3.5)} симв.)\n"
                f"[bold cyan]4.[/bold cyan] Статистика скорости ответов: [bold]{'Включена' if stats else 'Выключена'}[/bold]\n"
                "[bold cyan]5.[/bold cyan] Скачать новую модель из библиотеки Ollama\n"
                "[bold cyan]6.[/bold cyan] Выгрузить все модели из VRAM прямо сейчас\n"
                "[bold cyan]0.[/bold cyan] Выйти из настроек (Enter)",
                title="[bold]⚙️ Настройки W1x CLI[/bold]",
                border_style="cyan",
                padding=(0, 1),
            )
        )

        try:
            choice = secondary_session.prompt(
                HTML("<b><ansigreen>Настройка [0] › </ansigreen></b>")
            ).strip()
        except (KeyboardInterrupt, EOFError):
            break

        if not choice or choice in ("0", "q", "exit"):
            break

        if choice == "1":
            console.print()
            new_m = choose_model(current=current_m if current_m != "не выбрана" else None)
            if new_m:
                if models_mod.installed_models is models_mod._DEFAULT_INSTALLED_MODELS:
                    inst_list, inst_err = models_mod.get_installed_models_with_status(show_error=False)
                else:
                    inst_list = models_mod.installed_models()
                    inst_err = None if inst_list else models_mod.LAST_LIST_ERROR
                if resolve_installed_model(new_m, inst_list) is not None or (inst_err is not None and new_m != current_m):
                    if _persist_setting({"default_model": new_m}):
                        model_changed = True
                        console.print(f"[green]✓ Модель по умолчанию изменена на {escape_markup(new_m)}[/green]")

        elif choice == "2":
            console.print()
            try:
                val = secondary_session.prompt(
                    HTML(f"<b><ansigreen>Минут удержания в VRAM [{keep_mins}] › </ansigreen></b>")
                ).strip()
            except (KeyboardInterrupt, EOFError):
                continue
            if val.isascii() and val.isdigit():
                if _persist_setting({"keep_alive_minutes": int(val)}):
                    console.print(f"[green]✓ Удержание в VRAM установлено: {val} мин.[/green]")
            elif val:
                console.print("[yellow]Введите целое неотрицательное число минут.[/yellow]")

        elif choice == "3":
            console.print()
            console.print("[dim]Популярные размеры: 2048 (минимум), 4096, 8192 (базовый), 16384 (большой), 32768 (макс)[/dim]")
            try:
                val = secondary_session.prompt(
                    HTML(f"<b><ansigreen>Размер контекста (токенов) [{ctx_tokens}] › </ansigreen></b>")
                ).strip()
            except (KeyboardInterrupt, EOFError):
                continue
            if val.isascii() and val.isdigit() and int(val) >= 512:
                if _persist_setting({"context_tokens": int(val)}):
                    console.print(f"[green]✓ Размер контекста установлен: {val} токенов (~{int(int(val)*3.5)} симв.)[/green]")
            elif val:
                console.print("[yellow]Размер контекста должен быть числом не менее 512 токенов.[/yellow]")

        elif choice == "4":
            if _persist_setting({"stats_enabled": not stats}):
                state = "включена" if not stats else "выключена"
                console.print(f"[green]✓ Статистика {state}.[/green]")

        elif choice == "5":
            if models_mod.installed_models is models_mod._DEFAULT_INSTALLED_MODELS:
                installed, list_err = models_mod.get_installed_models_with_status()
            else:
                installed = models_mod.installed_models()
                list_err = None if installed else models_mod.LAST_LIST_ERROR
            if not installed:
                if list_err is not None:
                    continue
                downloaded = first_time_setup_wizard()
                if downloaded:
                    model_changed = True
            else:
                interactive_model_catalog()
                wait_for_download_queue()

        elif choice == "6":
            if unload_all_models is models_mod._DEFAULT_UNLOAD_ALL_MODELS:
                reset_all_models(show_message=True, wait_timeout=5.0)
            else:
                unloaded = unload_all_models()
                msg = escape_markup(", ".join(unloaded)) if unloaded else "нет активных моделей"
                console.print(f"[green]✓ Модели выгружены из VRAM ({msg}).[/green]")

    return model_changed

"""Rich text formatting helpers for the interactive model catalog."""
from __future__ import annotations

from rich.text import Text

from ..core.catalog import CatalogItem


def append_cursor_hints(
    t: Text,
    item: CatalogItem,
    fit: str,
    *,
    is_installed: bool,
    is_downloading: bool,
    is_queued: bool,
    is_apple_silicon: bool,
    effective_vram: float,
    ram_gb: float,
) -> None:
    """Append contextual description and hardware fit guidance under the selected row."""
    t.append(f"       ▸ {item['note']}\n", style="cyan")
    if is_installed or is_downloading or is_queued:
        return
    vram_min = item["vram_min"]
    if fit == "orange":
        t.append(
            f"       • Потребует ~{vram_min:.1f} GB (VRAM доступно ~{effective_vram:.0f} GB) — часть уйдет в оперативную память (RAM)\n",
            style="rgb(255,170,0)",
        )
    elif fit == "red":
        target_hw_label = (
            f"на Mac доступно ~{ram_gb:.0f} GB объединённой памяти"
            if is_apple_silicon
            else f"на ПК доступно ~{ram_gb:.0f} GB памяти"
        )
        t.append(
            f"       ! Не рекомендуется: модели нужно ~{vram_min:.1f} GB, {target_hw_label}\n",
            style="bold red",
        )


def render_catalog_header(
    t: Text,
    *,
    is_apple_silicon: bool,
    gpu_name: str,
    vram_gb: float,
    effective_vram: float,
    ram_gb: float,
    name_col_w: int,
    mem_header: str,
    mem_col_w: int,
    divider_len: int,
    cursor: int,
    total: int,
) -> None:
    """Render hardware summary banner and table column headers."""
    if is_apple_silicon:
        t.append(f" Платформа: {gpu_name}   Память (Unified): {ram_gb} GB\n", style="dim")
    else:
        vram_scope = "на 1 GPU, " if "x " in gpu_name else ""
        t.append(
            f" Видеокарта: {gpu_name}   VRAM: {vram_gb} GB ({vram_scope}доступно ~{effective_vram:.0f} GB)   RAM: {ram_gb} GB\n",
            style="dim",
        )
    t.append(" " + chr(0x2500) * divider_len + "\n", style="dim")
    t.append(
        f"  {'№':>2}  {'Модель':<{name_col_w}}  {'Вес':>8}   {mem_header:>{mem_col_w}}   {'Статус':<15} [{cursor+1}/{total}]\n",
        style="dim",
    )
    t.append(" " + chr(0x2500) * divider_len + "\n", style="dim")


def apply_catalog_nav(action: str, cursor: int, total: int, page_size: int) -> int | None:
    """Return updated cursor index for a navigation key action, or None if ignored."""
    if total <= 0:
        return None
    if action == "UP":
        return (cursor - 1) % total
    if action == "DOWN":
        return (cursor + 1) % total
    if action == "PGUP":
        return max(0, cursor - page_size)
    if action == "PGDN":
        return min(total - 1, cursor + page_size)
    if action == "HOME":
        return 0
    if action == "END":
        return total - 1
    if action.isascii() and action.isdigit():
        n = int(action)
        if 1 <= n <= total:
            return n - 1
    return None

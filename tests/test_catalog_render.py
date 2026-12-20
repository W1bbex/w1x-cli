"""Unit tests for pure catalog header, cursor hint, and navigation helpers."""
from __future__ import annotations

from rich.text import Text

from w1x.core.catalog import CatalogItem
from w1x.ui.catalog_render import append_cursor_hints, apply_catalog_nav, render_catalog_header


def test_append_cursor_hints_states() -> None:
    item: CatalogItem = {
        "name": "demo:7b",
        "size": "4.5 GB",
        "vram_min": 8.0,
        "ram_min": 16.0,
        "note": "Универсальная модель",
    }
    t_installed = Text()
    append_cursor_hints(
        t_installed, item, "red",
        is_installed=True, is_downloading=False, is_queued=False,
        is_apple_silicon=False, effective_vram=6.0, ram_gb=16.0,
    )
    assert "Универсальная модель" in t_installed.plain
    assert "Не рекомендуется" not in t_installed.plain

    t_orange = Text()
    append_cursor_hints(
        t_orange, item, "orange",
        is_installed=False, is_downloading=False, is_queued=False,
        is_apple_silicon=False, effective_vram=6.0, ram_gb=16.0,
    )
    assert "RAM" in t_orange.plain

    t_red_mac = Text()
    append_cursor_hints(
        t_red_mac, item, "red",
        is_installed=False, is_downloading=False, is_queued=False,
        is_apple_silicon=True, effective_vram=6.0, ram_gb=8.0,
    )
    assert "на Mac" in t_red_mac.plain

    t_red_pc = Text()
    append_cursor_hints(
        t_red_pc, item, "red",
        is_installed=False, is_downloading=False, is_queued=False,
        is_apple_silicon=False, effective_vram=6.0, ram_gb=8.0,
    )
    assert "на ПК" in t_red_pc.plain


def test_render_catalog_header_apple_and_pc() -> None:
    t_mac = Text()
    render_catalog_header(
        t_mac,
        is_apple_silicon=True,
        gpu_name="Apple M3",
        vram_gb=0.0,
        effective_vram=12.0,
        ram_gb=16.0,
        name_col_w=20,
        mem_header="Память",
        mem_col_w=10,
        divider_len=50,
        cursor=1,
        total=5,
    )
    assert "Unified" in t_mac.plain
    assert "[2/5]" in t_mac.plain

    t_pc = Text()
    render_catalog_header(
        t_pc,
        is_apple_silicon=False,
        gpu_name="2x RTX 3090",
        vram_gb=24.0,
        effective_vram=22.0,
        ram_gb=64.0,
        name_col_w=20,
        mem_header="VRAM",
        mem_col_w=10,
        divider_len=50,
        cursor=0,
        total=3,
    )
    assert "на 1 GPU" in t_pc.plain
    assert "[1/3]" in t_pc.plain


def test_apply_catalog_nav_actions() -> None:
    assert apply_catalog_nav("UP", 0, 10, 5) == 9
    assert apply_catalog_nav("DOWN", 9, 10, 5) == 0
    assert apply_catalog_nav("PGUP", 2, 10, 5) == 0
    assert apply_catalog_nav("PGDN", 8, 10, 5) == 9
    assert apply_catalog_nav("HOME", 7, 10, 5) == 0
    assert apply_catalog_nav("END", 2, 10, 5) == 9
    assert apply_catalog_nav("3", 0, 10, 5) == 2
    assert apply_catalog_nav("99", 0, 10, 5) is None
    assert apply_catalog_nav("X", 0, 10, 5) is None

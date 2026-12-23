"""Тесты для компонентов пользовательского интерфейса, пагинации и разрешения CLI-команд."""
import io
import json
import shutil
from collections import namedtuple
from unittest.mock import MagicMock

import pytest
from rich.console import Console

from w1x import config
from w1x.tools import search
from w1x.ui import app as w1x_app
from w1x.ui import catalog_ui, cli, commands, models_ui, presenter


def test_render_models_panel_pagination_threshold():
    """Проверка переключения между монолитным списком и пагинацией."""
    few_models = [f"model_{i}:latest" for i in range(5)]
    panel_few = models_ui.render_models_panel(few_models, 0, set())
    text_few = str(panel_few.renderable)
    assert "▲" not in text_few
    assert "▼" not in text_few
    assert "model_0" in text_few
    assert "model_4" in text_few

    many_models = [f"model_{i:02d}:latest" for i in range(25)]
    panel_many_top = models_ui.render_models_panel(many_models, 0, set())
    text_top = str(panel_many_top.renderable)
    assert "▲" not in text_top
    assert "▼" in text_top
    assert "model_00" in text_top

    panel_many_mid = models_ui.render_models_panel(many_models, 15, set())
    text_mid = str(panel_many_mid.renderable)
    assert "▲" in text_mid
    assert "▼" in text_mid


def test_interactive_config_context_tokens_invalid_warning(monkeypatch):
    """Проверка валидации и уведомления при вводе некорректного размера контекста."""
    prompts = iter(["3", "256", "0"])
    monkeypatch.setattr(models_ui.secondary_session, "prompt", lambda *a, **kw: next(prompts))
    monkeypatch.setattr(models_ui, "load_user_config_with_status", lambda: ({"context_tokens": 8192}, True))

    saved_cfgs = []
    monkeypatch.setattr(models_ui, "save_user_config", lambda cfg: saved_cfgs.append(cfg) or True)

    captured = []
    fake_console = MagicMock()
    fake_console.print = lambda *a, **kw: captured.append(" ".join(str(x) for x in a))
    monkeypatch.setattr(models_ui, "console", fake_console)

    models_ui.interactive_config_menu()
    assert not any("context_tokens" in cfg and cfg["context_tokens"] == 256 for cfg in saved_cfgs)
    assert any("от 512 до 262144" in msg for msg in captured)


def test_handle_pull_cmd_variant_a_when_models_exist(monkeypatch):
    """Команда /pull при наличии моделей открывает каталог без перезаписи default_model."""
    catalog_called = False
    wait_called = False
    wizard_called = False

    def fake_catalog(**_kw):
        nonlocal catalog_called
        catalog_called = True
        return "downloaded:7b"

    def fake_wait(**_kw):
        nonlocal wait_called
        wait_called = True

    def fake_wizard():
        nonlocal wizard_called
        wizard_called = True
        return "wizard:4b"

    monkeypatch.setattr(commands.models_mod, "get_installed_models_with_status", lambda **_kw: (["existing:4b"], None))
    monkeypatch.setattr(catalog_ui, "interactive_model_catalog", fake_catalog)
    monkeypatch.setattr(catalog_ui, "wait_for_download_queue", fake_wait)
    monkeypatch.setattr(commands, "first_time_setup_wizard", fake_wizard)

    res_model = commands.handle_pull_cmd("", "existing:4b")
    assert catalog_called is True
    assert wait_called is True
    assert wizard_called is False
    assert res_model == "existing:4b"


def test_handle_pull_cmd_first_time_when_no_models(monkeypatch):
    """Команда /pull при 0 моделей запускает мастер первого запуска."""
    wizard_called = False

    def fake_wizard():
        nonlocal wizard_called
        wizard_called = True
        return "fresh:4b"

    monkeypatch.setattr(commands.models_mod, "get_installed_models_with_status", lambda **_kw: ([], None))
    monkeypatch.setattr(commands, "first_time_setup_wizard", fake_wizard)
    monkeypatch.setattr(commands, "start_background_preload", lambda _: None)
    monkeypatch.setattr(commands, "print_header", lambda _: None)

    res_model = commands.handle_pull_cmd("", "old:4b")
    assert wizard_called is True
    assert res_model == "fresh:4b"


def test_run_cli_oneshot_pull_routes_to_catalog_when_models_exist(monkeypatch):
    """w1x pull без аргументов при установленных моделях запускает каталог."""
    catalog_called = []
    wait_called = []

    def fake_catalog(**_kw):
        catalog_called.append(True)
        return "m:4b"

    def fake_wait(**_kw):
        wait_called.append(True)

    monkeypatch.setattr(catalog_ui, "interactive_model_catalog", fake_catalog)
    monkeypatch.setattr(catalog_ui, "wait_for_download_queue", fake_wait)

    code = cli.run_cli_oneshot(
        ["pull"],
        installed_models_fn=lambda: ["installed:4b"],
    )
    assert code == 0
    assert len(catalog_called) == 1
    assert len(wait_called) == 1


def test_run_cli_oneshot_multiword_commands_treated_as_llm_queries():
    """Команды 'config ...' и 'unload ...' из нескольких слов перенаправляются в модель."""
    generated_prompts = []

    def fake_generate(model, messages, think_mode, allow_antigravity=False):
        generated_prompts.append(messages[-1]["content"])
        return "answer", None, False

    code = cli.run_cli_oneshot(
        ["config", "file", "location"],
        installed_models_fn=lambda: ["qwen:4b"],
        wait_for_model_ready_fn=lambda _: None,
        generate_answer_fn=fake_generate,
    )
    assert code == 0
    assert "config file location" in generated_prompts

    code2 = cli.run_cli_oneshot(
        ["unload", "memory", "query"],
        installed_models_fn=lambda: ["qwen:4b"],
        wait_for_model_ready_fn=lambda _: None,
        generate_answer_fn=fake_generate,
    )
    assert code2 == 0
    assert "unload memory query" in generated_prompts


def test_run_cli_oneshot_negative_number_expressions():
    """Отрицательные числа не вызывают ошибку неизвестного флага CLI."""
    generated_prompts = []

    def fake_generate(model, messages, think_mode, allow_antigravity=False):
        generated_prompts.append(messages[-1]["content"])
        return "5", None, False

    code = cli.run_cli_oneshot(
        ["-5", "+", "10"],
        installed_models_fn=lambda: ["qwen:4b"],
        wait_for_model_ready_fn=lambda _: None,
        generate_answer_fn=fake_generate,
    )
    assert code == 0
    assert "-5 + 10" in generated_prompts



def test_render_models_panel_escapes_markup_when_rendered():
    panel = models_ui.render_models_panel(["model[custom_tag]:4b"], 0, set())
    buf = io.StringIO()
    Console(file=buf, force_terminal=False, color_system=None, width=120).print(panel)
    assert "model[custom_tag]:4b" in buf.getvalue()


def test_search_web_escapes_markup_when_rendering_tree(monkeypatch):
    class FakeDDGS:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def text(self, *args, **kwargs):
            return [
                {
                    "title": "Title with [bold] unclosed [tag]",
                    "href": "https://example.com/item[1]",
                    "body": "Body snippet with [/close] and [dim] tags",
                }
            ]

    buf = io.StringIO()
    monkeypatch.setattr(search, "DDGS", FakeDDGS)
    monkeypatch.setattr(presenter, "console", Console(file=buf, force_terminal=False, color_system=None, width=120))
    result = search.perform_web_search("query [with] brackets", on_results=presenter.render_search_tree)
    assert "Title with [bold] unclosed [tag]" in result
    assert "Title with [bold] unclosed [tag]" in buf.getvalue()


def test_print_status_displays_session_totals():
    captured = []
    dummy_console = MagicMock()
    dummy_console.print = lambda p: captured.append(p)

    totals = {
        "requests": 3,
        "prompt_tokens": 120,
        "output_tokens": 80,
        "total_tokens": 200,
        "total_duration": 1500000000,
    }
    w1x_app.print_status("test-model", False, True, [], totals, console=dummy_console)

    assert len(captured) == 1
    panel_text = str(captured[0].renderable)
    assert "Токенов за сессию:" in panel_text
    assert "[bold]200[/bold]" in panel_text
    assert "в [bold]3[/bold] ответах" in panel_text


def test_choose_model_filters_placeholder_current(monkeypatch):
    fake_models = ["qwen3.5:4b", "llama3.2:3b"]
    monkeypatch.setattr(models_ui.models_mod, "get_installed_models_with_status", lambda **_kw: (fake_models, None))
    monkeypatch.setattr(models_ui, "vram_models", lambda: set())
    monkeypatch.setattr(models_ui, "poll_key_crossplatform", lambda: "ENTER")

    # If current is placeholder, should default to first installed or get_last_model, not the placeholder
    chosen = models_ui.choose_model(current="не выбрана")
    assert chosen in fake_models
    assert chosen != "не выбрана"

    # If user cancels catalog at custom/new model item, choose_model returns None (does not silently pick default)
    catalog_called: list[bool] = []
    actions = iter(["DOWN", "DOWN", "ENTER"])
    monkeypatch.setattr(models_ui, "first_time_setup_wizard", lambda: None)
    monkeypatch.setattr(models_ui, "interactive_model_catalog", lambda **_kw: catalog_called.append(True) or None)
    monkeypatch.setattr(models_ui, "wait_for_download_queue", lambda **_kw: True)
    monkeypatch.setattr(models_ui, "poll_key_crossplatform", lambda: next(actions, "EXIT"))
    monkeypatch.setattr(models_ui.models_mod, "get_installed_models_with_status", lambda **_kw: (fake_models, None))
    fallback = models_ui.choose_model(current="не выбрана")
    assert catalog_called == [True]
    assert fallback is None


def test_rich_markup_escaping_prevents_markup_error(monkeypatch, tmp_path):
    # Fact containing unclosed/malformed Rich markup tags
    tricky_fact = "[bold red]unclosed and [invalid_tag] with [/orphan]"
    facts_file = tmp_path / "facts.json"
    facts_file.write_text(json.dumps([{"fact": tricky_fact}], ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(config, "FACTS_PATH", facts_file)
    monkeypatch.setattr(config, "CURRENT_CHAT_PATH", tmp_path / "chat.json")

    from w1x.tools import workspace as workspace_mod

    # Should not raise MarkupError
    commands.handle_memory_cmd([])

    # Testpy command with bracketed first line
    monkeypatch.setattr(commands, "run_interactive_python_test", lambda code: (0, "output"))
    code_with_brackets = "[[1, 2], [3, 4]]\nx = 10"
    last_resp = commands.handle_testpy_cmd(code_with_brackets, [], "system", "")
    assert "Лог тестирования получен" in last_resp

    # Workspace command with bracketed directory path
    tricky_dir = tmp_path / "[brackets_folder]"
    tricky_dir.mkdir()
    commands.handle_workspace_cmd(str(tricky_dir))
    assert workspace_mod.get_file_workspace() == tricky_dir
    workspace_mod.clear_file_workspace()

    # System prompt display with markup brackets
    state = w1x_app.SessionState(
        model="test",
        system_prompt="[system_tag] Prompt with [bold] unclosed",
        messages=[],
        think_mode=False,
        stats_enabled=False,
        last_response="",
    )
    # /system without args prints Panel with escaped prompt
    res = commands.dispatch_slash_command("/system", "", state)
    assert res is True


def test_render_catalog_responsive_width_and_apple_silicon(monkeypatch):
    TerminalSize = namedtuple("TerminalSize", ["columns", "lines"])
    monkeypatch.setattr(shutil, "get_terminal_size", lambda fallback=(80, 24): TerminalSize(80, 24))

    apple_hw = {
        "gpu_name": "Apple Silicon M3 Max",
        "vram_gb": 36.0,
        "ram_gb": 36.0,
    }
    sample_items = [
        {"category": "general", "name": "qwen2.5:7b-instruct-q4_K_M", "size_gb": 4.5, "vram_min": 6.0, "note": "Быстрая модель"}
    ]

    rendered_text = catalog_ui._render_catalog(sample_items, 0, 0, 10, apple_hw, "OK")
    plain = str(rendered_text)

    # Must contain unified memory notice and not exceed 80 chars per table line
    assert "Unified" in plain
    for line in plain.splitlines():
        # Header divider and content should fit narrow width
        assert len(line) <= 85


def test_render_catalog_displays_error_status_from_pull_manager(monkeypatch):
    monkeypatch.setattr(catalog_ui.GLOBAL_PULL_MANAGER, "get_installed", lambda: set())
    monkeypatch.setattr(
        catalog_ui.GLOBAL_PULL_MANAGER,
        "get_task_snapshot",
        lambda name: (
            {"status": "error", "percentage": 0.0, "speed": "", "status_msg": "Отменено", "error_msg": "timeout", "completed_bytes": 0, "total_bytes": 0}
            if name == "qwen3.5:4b"
            else None
        ),
    )
    hw = {"gpu_name": "RTX", "vram_gb": 8.0, "ram_gb": 16.0}
    sample_items = [{"category": "light", "name": "qwen3.5:4b", "size_gb": 3.2, "vram_min": 3.5, "note": "note"}]
    rendered = str(catalog_ui._render_catalog(sample_items, 0, 0, 10, hw))
    assert "Ошибка: timeout" in rendered


def test_interactive_config_menu_reports_model_changed_on_transient_list_error(monkeypatch):
    prompts = iter(["1", "0"])
    monkeypatch.setattr(models_ui.secondary_session, "prompt", lambda *a, **kw: next(prompts))
    monkeypatch.setattr(models_ui, "load_user_config_with_status", lambda: ({"default_model": "old:4b", "keep_alive_minutes": 30, "context_tokens": 8192, "stats_enabled": False}, True))
    monkeypatch.setattr(models_ui, "save_user_config", lambda _cfg: True)
    monkeypatch.setattr(models_ui, "choose_model", lambda current=None: "new:7b")
    monkeypatch.setattr(models_ui.models_mod, "installed_models", list)
    models_ui.models_mod.set_last_list_error(ConnectionRefusedError("offline"))

    assert models_ui.interactive_config_menu() is True


def test_choose_model_prints_non_interactive_final_panel(monkeypatch):
    printed = []
    monkeypatch.setattr(models_ui.models_mod, "get_installed_models_with_status", lambda **_kw: (["qwen3.5:4b"], None))
    monkeypatch.setattr(models_ui, "vram_models", lambda: set())
    monkeypatch.setattr(models_ui, "poll_key_crossplatform", lambda: "ENTER")
    monkeypatch.setattr(models_ui, "save_last_model", lambda _: True)
    monkeypatch.setattr(models_ui.console, "print", lambda *a, **kw: printed.extend(a))

    assert models_ui.choose_model() == "qwen3.5:4b"
    panels = [p for p in printed if hasattr(p, "subtitle")]
    assert panels and panels[-1].subtitle is None


def test_render_models_panel_paginates_against_small_page_size():
    models = [f"model_{i}:latest" for i in range(9)]
    panel = models_ui.render_models_panel(models, selected_idx=0, active_in_vram=set(), page_size=5, interactive=True)
    rendered = str(panel.renderable)

    assert "▼" in rendered
    assert "model_0" in rendered
    assert "model_8" not in rendered


def test_render_models_panel_non_interactive_shows_all_models_without_pagination():
    models = [f"model_{i:02d}:latest" for i in range(15)]
    panel = models_ui.render_models_panel(models, selected_idx=0, active_in_vram=set(), page_size=10, interactive=False)
    rendered = str(panel.renderable)

    assert "▲" not in rendered
    assert "▼" not in rendered
    assert "model_00" in rendered
    assert "model_14" in rendered


def test_render_catalog_marks_latest_alias_as_installed(monkeypatch):
    monkeypatch.setattr(catalog_ui.GLOBAL_PULL_MANAGER, "get_installed", lambda: {"llama3.2:latest"})
    monkeypatch.setattr(catalog_ui.GLOBAL_PULL_MANAGER, "get_task_snapshot", lambda _name: None)
    hw = {"gpu_name": "RTX", "vram_gb": 8.0, "ram_gb": 16.0}
    sample_items = [{"category": "light", "name": "llama3.2", "size_gb": 2.0, "vram_min": 2.5, "note": "note"}]

    rendered = str(catalog_ui._render_catalog(sample_items, 0, 0, 10, hw))
    assert "Установлена" in rendered


def test_interactive_model_catalog_renders_once_after_queue_finishes(monkeypatch):
    from contextlib import contextmanager

    @contextmanager
    def _noop_raw():
        yield

    monkeypatch.setattr(catalog_ui, "detect_hardware", lambda: {"gpu_name": "RTX", "vram_gb": 8.0, "ram_gb": 16.0})
    monkeypatch.setattr(catalog_ui, "raw_terminal_mode", _noop_raw)
    monkeypatch.setattr(catalog_ui.GLOBAL_PULL_MANAGER, "refresh_installed", lambda force=False: set())
    monkeypatch.setattr(catalog_ui.GLOBAL_PULL_MANAGER, "get_installed", lambda: set())
    monkeypatch.setattr(catalog_ui.GLOBAL_PULL_MANAGER, "get_task_snapshot", lambda _n: None)

    active_flag = {"active": True}

    def fake_counts():
        return (1, 0) if active_flag["active"] else (0, 0)

    monkeypatch.setattr(catalog_ui.GLOBAL_PULL_MANAGER, "active_and_pending_count", fake_counts)

    step = {"i": 0}

    def fake_poll():
        i = step["i"]
        step["i"] += 1
        if i == 0:
            return None
        if i == 1:
            active_flag["active"] = False
            return None
        return "EXIT"

    monkeypatch.setattr(catalog_ui, "poll_key_crossplatform", fake_poll)
    monkeypatch.setattr(catalog_ui.time, "sleep", lambda _s: None)

    updates: list[str] = []

    class FakeLive:
        def __init__(self, initial, **_kw):
            updates.append(str(initial))

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def update(self, renderable, **_kw):
            updates.append(str(renderable))

    monkeypatch.setattr(catalog_ui, "Live", FakeLive)
    catalog_ui.interactive_model_catalog()
    # Must update when active -> idle transition happens without user keypress
    assert len(updates) >= 2
    assert "▶ Загрузка:" in updates[0]
    assert "▶ Загрузка:" not in updates[-1]


def test_interactive_config_menu_option_6_calls_reset_all_models(monkeypatch):
    prompts = iter(["6", "0"])
    calls: list[dict[str, object]] = []

    monkeypatch.setattr(models_ui.secondary_session, "prompt", lambda *_a, **_kw: next(prompts))
    monkeypatch.setattr(
        models_ui,
        "load_user_config_with_status",
        lambda: ({"default_model": "qwen3.5:4b"}, True),
    )
    monkeypatch.setattr(
        models_ui,
        "reset_all_models",
        lambda show_message=False, wait_timeout=0.0, on_report=None: calls.append(
            {"show_message": show_message, "wait_timeout": wait_timeout}
        )
        or ["qwen3.5:4b"],
    )

    models_ui.interactive_config_menu()
    assert calls
    assert calls[0]["show_message"] is True


def test_choose_model_prefers_catalog_selection_over_unrelated_diff(monkeypatch):
    installed_seq = iter([["a:4b"], ["a:4b", "unrelated:7b", "target:7b"]])
    actions = iter(["DOWN", "ENTER"])

    monkeypatch.setattr(models_ui.models_mod, "get_installed_models_with_status", lambda **_kw: (next(installed_seq), None))
    monkeypatch.setattr(models_ui, "installed_models", lambda: next(installed_seq))
    monkeypatch.setattr(models_ui, "vram_models", lambda: set())
    monkeypatch.setattr(models_ui, "get_last_model", lambda _m: "a:4b")
    monkeypatch.setattr(models_ui, "save_last_model", lambda _m: True)
    monkeypatch.setattr(models_ui, "poll_key_crossplatform", lambda: next(actions))
    monkeypatch.setattr(models_ui, "interactive_model_catalog", lambda: "target:7b")
    monkeypatch.setattr(models_ui, "wait_for_download_queue", lambda: True)
    monkeypatch.setattr(models_ui.GLOBAL_PULL_MANAGER, "get_session_enqueued", lambda: ["target:7b"])

    assert models_ui.choose_model(current="a:4b") == "target:7b"


def test_wait_for_download_queue_reports_early_session_failure_and_app_exits_1(monkeypatch):
    import sys

    from w1x.core import models as w1x_models
    from w1x.core.pull_manager import AsyncPullManager, DownloadTask
    from w1x.ui import app as w1x_app

    mgr = AsyncPullManager()
    mgr.begin_tracking_session()
    with mgr._lock:
        mgr._session_enqueued.append("missing:4b")
        task = DownloadTask(model_name="missing:4b")
        task.status = "error"
        task.error_msg = "404 not found"
        mgr.tasks["missing:4b"] = task

    printed: list[str] = []
    monkeypatch.setattr(catalog_ui, "GLOBAL_PULL_MANAGER", mgr)
    monkeypatch.setattr(catalog_ui.console, "print", lambda msg="", *_a, **_kw: printed.append(str(msg)))

    assert catalog_ui.wait_for_download_queue() is False
    assert any("404 not found" in line for line in printed)
    assert mgr.has_session_errors() is True

    monkeypatch.setattr(w1x_app, "GLOBAL_PULL_MANAGER", mgr)
    monkeypatch.setattr(w1x_app, "choose_model", lambda: None)
    monkeypatch.setattr(w1x_app, "cancel_own_preload", lambda wait_timeout=0.0: None)
    w1x_models.set_last_list_error(None)
    monkeypatch.setattr(sys, "argv", ["w1x"])

    with pytest.raises(SystemExit) as exc:
        w1x_app.main()
    assert exc.value.code == 1


def test_catalog_enqueue_status_and_red_fit_and_custom_enter(monkeypatch):
    from contextlib import nullcontext
    from unittest.mock import MagicMock

    assert "уже установлена" in catalog_ui._enqueue_status_message("already_installed", "m")
    assert "уже качается" in catalog_ui._enqueue_status_message("already_in_progress", "m")
    assert "уже скачана" in catalog_ui._enqueue_status_message("already_completed", "m")
    assert "добавлена в очередь" in catalog_ui._enqueue_status_message("enqueued", "m")
    assert catalog_ui._enqueue_status_message("other", "m") == ""

    fake_live = MagicMock()
    monkeypatch.setattr(catalog_ui, "cooked_terminal_mode", nullcontext)
    monkeypatch.setattr(catalog_ui, "console", Console(file=io.StringIO(), force_terminal=False, color_system=None))
    chosen = {"name": "big:70b", "size": "40 GB", "vram_min": 48.0, "ram_min": 64.0, "note": "huge"}

    monkeypatch.setattr(catalog_ui.secondary_session, "prompt", lambda *_a, **_kw: "y")
    assert catalog_ui._confirm_red_fit_download(fake_live, chosen, {"gpu_name": "Apple M3", "vram_gb": 0.0, "ram_gb": 16.0}) is True
    assert fake_live.stop.called and fake_live.start.called

    def raise_eof(*_a, **_kw):
        raise EOFError

    monkeypatch.setattr(catalog_ui.secondary_session, "prompt", raise_eof)
    assert catalog_ui._confirm_red_fit_download(fake_live, chosen, {"gpu_name": "RTX 3060", "vram_gb": 12.0, "ram_gb": 16.0}) is False

    custom_item = {"name": "custom", "category": "custom", "size": "", "vram_min": 0.0, "ram_min": 0.0, "note": ""}
    monkeypatch.setattr(catalog_ui.secondary_session, "prompt", lambda *_a, **_kw: "   ")
    assert catalog_ui._handle_catalog_enter(fake_live, custom_item, {"gpu_name": "RTX", "vram_gb": 8.0, "ram_gb": 16.0}) == (None, "")

    enqueued: list[str] = []
    monkeypatch.setattr(catalog_ui.secondary_session, "prompt", lambda *_a, **_kw: "llama3.2:3b")
    monkeypatch.setattr(catalog_ui.GLOBAL_PULL_MANAGER, "enqueue", lambda tag: enqueued.append(tag) or "enqueued")
    res_tag, res_msg = catalog_ui._handle_catalog_enter(fake_live, custom_item, {"gpu_name": "RTX", "vram_gb": 8.0, "ram_gb": 16.0})
    assert enqueued == ["llama3.2:3b"]
    assert res_tag == "llama3.2:3b"
    assert "добавлена в очередь" in res_msg


def test_first_time_setup_wizard_error_without_fallback_and_cancel(monkeypatch):
    saved: list[dict] = []
    monkeypatch.setattr(catalog_ui, "interactive_model_catalog", lambda: "demo:4b")
    monkeypatch.setattr(catalog_ui, "wait_for_download_queue", lambda: True)
    monkeypatch.setattr(catalog_ui.GLOBAL_PULL_MANAGER, "get_installed", list)
    monkeypatch.setattr(catalog_ui, "save_user_config", lambda cfg: saved.append(dict(cfg)) or True)
    monkeypatch.setattr(
        catalog_ui.GLOBAL_PULL_MANAGER,
        "get_task_snapshot",
        lambda _name: {"status": "error", "percentage": 0.0, "speed": "", "status_msg": "", "error_msg": "timeout"},
    )
    assert catalog_ui.first_time_setup_wizard() is None
    assert saved == []

    monkeypatch.setattr(
        catalog_ui.GLOBAL_PULL_MANAGER,
        "get_task_snapshot",
        lambda _name: {"status": "downloading", "percentage": 12.0, "speed": "1 MB/s", "status_msg": "pull", "error_msg": ""},
    )

    def raise_interrupt(_sec: float) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(catalog_ui.time, "sleep", raise_interrupt)
    assert catalog_ui.first_time_setup_wizard() is None
    assert saved == []

    # Cancelled/failed wait_for_download_queue in the non-error branch must NOT mark default_model
    monkeypatch.setattr(
        catalog_ui.GLOBAL_PULL_MANAGER,
        "get_task_snapshot",
        lambda _name: {"status": "completed", "percentage": 100.0, "speed": "", "status_msg": "done", "error_msg": ""},
    )
    monkeypatch.setattr(catalog_ui, "wait_for_download_queue", lambda: False)
    assert catalog_ui.first_time_setup_wizard() is None
    assert saved == []


def test_interactive_config_menu_saves_valid_int_and_skips_catalog_offline(monkeypatch):
    saved: list[dict] = []
    wizard_called: list[bool] = []
    prompts = iter(["2", "15", "5", "0"])
    monkeypatch.setattr(models_ui.secondary_session, "prompt", lambda *_a, **_kw: next(prompts))
    monkeypatch.setattr(
        models_ui,
        "load_user_config_with_status",
        lambda: ({"default_model": "demo:4b", "keep_alive_minutes": 30, "context_tokens": 8192, "stats_enabled": False}, True),
    )
    monkeypatch.setattr(models_ui, "save_user_config", lambda cfg: saved.append(dict(cfg)) or True)
    monkeypatch.setattr(
        models_ui.models_mod,
        "get_installed_models_with_status",
        lambda **_kw: ([], ConnectionRefusedError("offline")),
    )
    monkeypatch.setattr(models_ui, "first_time_setup_wizard", lambda: wizard_called.append(True))

    assert models_ui.interactive_config_menu() is False
    assert any(cfg.get("keep_alive_minutes") == 15 for cfg in saved)
    assert wizard_called == []

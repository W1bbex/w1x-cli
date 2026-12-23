"""Slash command dispatcher and handlers for interactive W1x chat."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from rich.markup import escape as escape_markup
from rich.panel import Panel

from ..config import load_user_config
from ..core import models as models_mod
from ..core.models import (
    reset_all_models,
    start_background_preload,
)
from ..core.pull_manager import GLOBAL_PULL_MANAGER
from ..core.session import SessionState, persist_session_chat
from ..storage import chat_store
from ..storage.chat_store import (
    SaveChatResult,
    get_active_chat_path,
)
from ..storage.memory import (
    forget_facts,
    load_facts_with_status,
)
from ..tools.antigravity import redact_secrets
from ..tools.workspace import clear_file_workspace, get_file_workspace, set_file_workspace
from ..types import ChatMessage
from .catalog_ui import first_time_setup_wizard
from .clipboard import copy_to_clipboard
from .commands_handlers import (
    build_memory_panel_text,
    format_testpy_report,
    handle_agy_cmd,
    handle_copy_cmd,
    handle_model_cmd,
    handle_save_cmd,
    handle_stats_cmd,
    handle_undo_cmd,
    run_config_and_sync,
)
from .models_ui import choose_model, interactive_config_menu, print_models
from .presenter import render_model_list_error, render_reset_outcome
from .pull_ui import run_cli_pull
from .session_views import print_header, print_help, print_persist_warnings, print_status
from .terminal import console
from .testpy import inspect_latest_python_code, run_interactive_python_test


@dataclass(frozen=True, slots=True)
class CommandDeps:
    """Explicit dependencies for slash handlers (None resolves to module defaults)."""

    console: Any | None = None
    save_chat_fn: Callable[[str, Sequence[ChatMessage]], bool | SaveChatResult] | None = None
    load_user_config_fn: Callable[[], Any] | None = None
    interactive_config_menu_fn: Callable[[], Any] | None = None
    installed_models_fn: Callable[[], list[str]] | None = None
    reset_all_models_fn: Callable[..., Any] | None = None
    start_background_preload_fn: Callable[[str], Any] | None = None
    print_header_fn: Callable[[str], Any] | None = None
    print_help_fn: Callable[[], Any] | None = None
    print_models_fn: Callable[[Sequence[str]], Any] | None = None
    print_status_fn: Callable[..., Any] | None = None
    print_tools_panel_fn: Callable[[], Any] | None = None
    copy_to_clipboard_fn: Callable[[str], Any] | None = None
    run_testpy_fn: Callable[[str], tuple[int, str]] | None = None
    wizard_fn: Callable[[], str | None] | None = None
    pull_manager: Any | None = None
    run_cli_pull_fn: Callable[[list[str]], bool] | None = None
    choose_model_fn: Callable[..., str | None] | None = None


def _persist_chat_in_cmd(
    system_prompt: str,
    messages: Sequence[ChatMessage],
    save_chat_fn: Callable[[str, Sequence[ChatMessage]], bool | SaveChatResult] | None = None,
    *,
    target_console: Any | None = None,
) -> bool:
    return persist_session_chat(
        system_prompt,
        messages,
        save_fn=save_chat_fn,
        consume_notice_fn=chat_store.consume_conflict_notice,
        on_result=lambda saved, conflict: print_persist_warnings(
            saved,
            conflict,
            console=console if target_console is None else target_console,
        ),
    )


def looks_like_launch_command(text: str) -> bool:
    """Detect a shell launch command pasted into the chat prompt by mistake."""
    if "\n" in text or "?" in text:
        return False
    normalized = text.strip().lower().replace('"', "")
    if any(q in normalized for q in ("почему", "как ", "ошибка", " fails", " error", "why ", "how ", "what ")):
        return False
    return (
        ".py" in normalized
        and (
            "python.exe" in normalized
            or normalized.startswith(("python ", "py ", "& "))
        )
    )


def print_tools_panel(*, console_obj: Any | None = None) -> None:
    """Render the available tools reference panel."""
    out = console if console_obj is None else console_obj
    out.print(
        Panel(
            "[bold]search_web[/bold] — поиск свежей информации\n"
            "[bold]calculate_datetime[/bold] — дата, время и точные смещения\n"
            "[bold]calculate_expression[/bold] — точная арифметика\n"
            "[bold]run_python_code[/bold] — проверка Python, только после подтверждения\n"
            "[bold]remember/recall/forget[/bold] — постоянная память фактов\n"
            "[bold]list/read_project[/bold] — безопасное чтение выбранной папки\n"
            "[bold]ask_antigravity[/bold] — старшая модель для сложных задач\n\n"
            "[dim]Просто сформулируй задачу: модель сама выберет инструмент.[/dim]",
            title="Инструменты",
            border_style="magenta",
        )
    )


def handle_workspace_cmd(argument: str, *, console_obj: Any | None = None) -> None:
    out = console if console_obj is None else console_obj
    current_root = get_file_workspace()
    if not argument:
        out.print(
            f"[dim]Текущая папка: {escape_markup(str(current_root)) if current_root else 'не выбрана'}[/dim]\n"
            "Используй: [cyan]/workspace C:\\путь\\к\\проекту[/cyan] "
            "или [cyan]/workspace off[/cyan]"
        )
        return
    if argument.casefold() in {"off", "none", "выкл"}:
        clear_file_workspace()
        out.print("[green]Доступ к папке проекта отключён.[/green]")
        return
    try:
        selected_root = set_file_workspace(argument.strip('"'))
        out.print(
            f"[green]Папка проекта выбрана только для чтения:[/green] {escape_markup(str(selected_root))}"
        )
    except Exception as error:
        out.print(f"[red]Не удалось выбрать папку: {escape_markup(str(error))}[/red]")


def handle_think_cmd(argument: str, think_mode: bool | str, *, console_obj: Any | None = None) -> bool | str:
    out = console if console_obj is None else console_obj
    value = argument.lower()
    if not value:
        think_mode = False if think_mode else True
    elif value in {"off", "false", "0"}:
        think_mode = False
    elif value in {"on", "true", "1"}:
        think_mode = True
    elif value in {"low", "medium", "high"}:
        think_mode = value
    else:
        out.print("[red]Используй: /think off|on|low|medium|high[/red]")
        return think_mode
    label = "выключен" if not think_mode else str(think_mode)
    out.print(f"[green]Thinking: {label}.[/green]")
    return think_mode


def handle_memory_cmd(messages: Sequence[ChatMessage], argument: str = "", *, console_obj: Any | None = None) -> None:
    out = console if console_obj is None else console_obj
    normalized_arg = ("" if argument is None else str(argument)).strip().casefold()
    if normalized_arg and normalized_arg not in {"all", "все"}:
        out.print("[red]Используй: /memory или /memory all[/red]")
        return

    facts, facts_ok = load_facts_with_status()
    body = build_memory_panel_text(
        messages,
        facts,
        facts_ok=facts_ok,
        show_all=normalized_arg in {"all", "все"},
        active_chat_path=get_active_chat_path(),
    )
    out.print(Panel(body, title="Постоянная память", border_style="cyan"))


def handle_testpy_cmd(
    argument: str,
    messages: list[ChatMessage],
    system_prompt: str,
    last_response: str,
    *,
    can_persist: bool = True,
    save_chat_fn: Callable[[str, Sequence[ChatMessage]], bool | SaveChatResult] | None = None,
    run_testpy_fn: Callable[[str], tuple[int, str]] | None = None,
    console_obj: Any | None = None,
) -> str:
    out = console if console_obj is None else console_obj
    cleaned_arg = argument.strip()
    if cleaned_arg:
        code_to_test = cleaned_arg
        syntax_error: str | None = None
    else:
        code_to_test, syntax_error = inspect_latest_python_code(messages)
    if not code_to_test:
        if syntax_error:
            out.print(
                "[yellow]Последний Python-блок содержит синтаксическую ошибку "
                f"({escape_markup(syntax_error)}) и не был запущен.[/yellow]"
            )
            return last_response
        out.print("[yellow]В диалоге не найдено исполняемого Python-кода для тестирования.[/yellow]")
        out.print("[dim]Подсказка: вы можете передать код напрямую: /testpy print('hello')[/dim]")
        return last_response

    lines_count = len(code_to_test.splitlines())
    first_line = code_to_test.splitlines()[0][:60]
    out.print(f"[dim]Тестирую Python-код ({lines_count} строк: '{escape_markup(first_line)}')...[/dim]")

    test_runner = run_testpy_fn or run_interactive_python_test
    exit_code, log_content = test_runner(code_to_test)
    clean_log = redact_secrets(log_content) if log_content else ""
    user_report, ack = format_testpy_report(exit_code, clean_log)
    messages.append({"role": "user", "content": user_report})
    messages.append({"role": "assistant", "content": ack})
    persisted = False
    if can_persist:
        persisted = _persist_chat_in_cmd(system_prompt, messages, save_chat_fn=save_chat_fn, target_console=out)
    status_tail = "Результат сохранён в диалог." if persisted else "Результат добавлен только в память сессии."
    if exit_code == 0:
        out.print(f"[green]✓ Тестирование завершено (код 0). {status_tail}[/green]")
    else:
        out.print(f"[yellow]⚠ Тестирование завершилось с кодом {exit_code}. {status_tail}[/yellow]")
    return messages[-1]["content"]


def handle_pull_cmd(
    argument: str,
    model: str,
    *,
    installed_models_fn: Callable[[], list[str]] | None = None,
    wizard_fn: Callable[[], str | None] | None = None,
    start_background_preload_fn: Callable[[str], Any] | None = None,
    print_header_fn: Callable[[str], Any] | None = None,
    pull_manager: Any | None = None,
    run_cli_pull_fn: Callable[[list[str]], bool] | None = None,
    console_obj: Any | None = None,
) -> str:
    out = console if console_obj is None else console_obj
    models_to_pull = argument.split()
    pull_mgr = pull_manager if pull_manager is not None else GLOBAL_PULL_MANAGER
    if not models_to_pull:
        if installed_models_fn is not None:
            installed = installed_models_fn()
            list_err = None
        else:
            installed, list_err = models_mod.get_installed_models_with_status(on_error=render_model_list_error)
        if not installed:
            if list_err is not None:
                return model
            downloaded = (wizard_fn or first_time_setup_wizard)()
            if downloaded:
                model = downloaded
                (start_background_preload_fn or start_background_preload)(model)
                (print_header_fn or print_header)(model)
        else:
            from .catalog_ui import interactive_model_catalog, wait_for_download_queue
            interactive_model_catalog(pull_manager=pull_mgr)
            wait_for_download_queue(pull_manager=pull_mgr)
    else:
        if run_cli_pull_fn is not None:
            run_cli_pull_fn(models_to_pull)
        else:
            run_cli_pull(pull_mgr, models_to_pull, console_obj=out)
    return model


def _switch_active_model(
    state: SessionState,
    new_model: str,
    *,
    reset_fn: Callable[..., Any],
    preload_fn: Callable[[str], Any],
    header_fn: Callable[[str], Any],
) -> None:
    reset_fn()
    state.model = new_model
    preload_fn(state.model)
    header_fn(state.model)


def _persist_and_report(
    state: SessionState,
    save_chat_fn: Callable[[str, Sequence[ChatMessage]], bool | SaveChatResult] | None,
    out: Any,
    *,
    ok_msg: str,
    mem_only_msg: str,
) -> None:
    saved = False
    if state.chat_loaded_ok:
        saved = _persist_chat_in_cmd(state.system_prompt, state.messages, save_chat_fn, target_console=out)
    out.print(ok_msg if saved else mem_only_msg)


def _handle_system_cmd(
    argument: str,
    state: SessionState,
    save_chat_fn: Callable[[str, Sequence[ChatMessage]], bool | SaveChatResult] | None,
    out: Any,
) -> None:
    if not argument:
        out.print(Panel(escape_markup(state.system_prompt), title="Системная инструкция"))
        return
    state.system_prompt = argument
    if state.messages and state.messages[0].get("role") == "system":
        state.messages[0] = {"role": "system", "content": state.system_prompt}
    else:
        state.messages.insert(0, {"role": "system", "content": state.system_prompt})
    _persist_and_report(
        state,
        save_chat_fn,
        out,
        ok_msg="[green]Системная инструкция обновлена.[/green]",
        mem_only_msg="[yellow]Системная инструкция обновлена только в памяти сессии.[/yellow]",
    )


def _resolve_command_deps(d: CommandDeps, out: Any) -> dict[str, Any]:
    return {
        "load_cfg": d.load_user_config_fn or load_user_config,
        "cfg_menu": d.interactive_config_menu_fn or interactive_config_menu,
        "installed": d.installed_models_fn or (lambda: models_mod.installed_models(on_error=render_model_list_error)),
        "reset_models": d.reset_all_models_fn or (
            lambda show_message=False, wait_timeout=0.0: reset_all_models(
                show_message=show_message,
                wait_timeout=wait_timeout,
                on_report=render_reset_outcome,
            )
        ),
        "preload": d.start_background_preload_fn or start_background_preload,
        "header": d.print_header_fn or print_header,
        "help": d.print_help_fn or (lambda: print_help(console=out)),
        "print_models": d.print_models_fn or print_models,
        "print_status": d.print_status_fn or (
            lambda model, think, stats, msgs, totals: print_status(model, think, stats, msgs, totals, console=out)
        ),
        "tools_panel": d.print_tools_panel_fn or (lambda: print_tools_panel(console_obj=out)),
        "copy": d.copy_to_clipboard_fn or copy_to_clipboard,
        "choose_model": d.choose_model_fn or choose_model,
    }


def _build_slash_handlers(
    argument: str,
    state: SessionState,
    run_agy_turn_fn: Callable[[str, str, SessionState], None] | None,
    d: CommandDeps,
    out: Any,
    eff_save_chat: Callable[[str, Sequence[ChatMessage]], bool | SaveChatResult] | None,
) -> dict[str, Callable[[], object]]:
    eff = _resolve_command_deps(d, out)

    def _on_config() -> None:
        run_config_and_sync(
            state, load_cfg_fn=eff["load_cfg"], cfg_menu_fn=eff["cfg_menu"], reset_models_fn=eff["reset_models"],
            preload_fn=eff["preload"], header_fn=eff["header"], switch_model_fn=_switch_active_model,
        )

    def _on_pull() -> None:
        state.model = handle_pull_cmd(
            argument,
            state.model,
            installed_models_fn=d.installed_models_fn,
            wizard_fn=d.wizard_fn,
            start_background_preload_fn=d.start_background_preload_fn,
            print_header_fn=d.print_header_fn,
            pull_manager=d.pull_manager,
            run_cli_pull_fn=d.run_cli_pull_fn,
            console_obj=out,
        )

    def _on_new() -> None:
        state.reset_context()
        _persist_and_report(
            state, eff_save_chat, out,
            ok_msg="[green]Новый диалог начат.[/green]",
            mem_only_msg="[yellow]Новый диалог начат только в памяти текущей сессии.[/yellow]",
        )

    def _on_forget() -> None:
        result = forget_facts(argument)
        is_notice = result.startswith(("Ошибка", "Найдено несколько", "Подходящий факт"))
        out.print(escape_markup(result), style="yellow" if is_notice else "")

    def _on_testpy() -> None:
        state.last_response = handle_testpy_cmd(
            argument, state.messages, state.system_prompt, state.last_response,
            can_persist=state.chat_loaded_ok, save_chat_fn=eff_save_chat, run_testpy_fn=d.run_testpy_fn,
            console_obj=out,
        )

    def _on_model() -> None:
        handle_model_cmd(
            state, choose_model_fn=eff["choose_model"], reset_models_fn=eff["reset_models"],
            preload_fn=eff["preload"], header_fn=eff["header"], switch_model_fn=_switch_active_model,
        )

    return {
        "/help": eff["help"], "/?": eff["help"],
        "/config": _on_config, "/settings": _on_config, "/настройки": _on_config,
        "/unload": lambda: eff["reset_models"](show_message=True, wait_timeout=5.0),
        "/free": lambda: eff["reset_models"](show_message=True, wait_timeout=5.0),
        "/models": lambda: eff["print_models"](eff["installed"]()),
        "/tools": eff["tools_panel"],
        "/workspace": lambda: handle_workspace_cmd(argument, console_obj=out),
        "/memory": lambda: handle_memory_cmd(state.messages, argument, console_obj=out),
        "/status": lambda: eff["print_status"](state.model, state.think_mode, state.stats_enabled, state.messages, state.totals),
        "/pull": _on_pull, "/download": _on_pull, "/скачать": _on_pull,
        "/model": _on_model,
        "/new": _on_new, "/clear": _on_new,
        "/cls": lambda: (out.clear(), eff["header"](state.model)),
        "/stats": lambda: handle_stats_cmd(state, out),
        "/agy": lambda: handle_agy_cmd(argument, state, run_agy_turn_fn, out),
        "/think": lambda: setattr(state, "think_mode", handle_think_cmd(argument, state.think_mode, console_obj=out)),
        "/forget": _on_forget,
        "/system": lambda: _handle_system_cmd(argument, state, eff_save_chat, out),
        "/copy": lambda: handle_copy_cmd(state, eff["copy"], out),
        "/testpy": _on_testpy,
        "/save": lambda: handle_save_cmd(argument, state, out),
        "/undo": lambda: handle_undo_cmd(state, eff_save_chat, out, _persist_and_report),
    }


def dispatch_slash_command(
    command: str,
    argument: str,
    state: SessionState,
    run_agy_turn_fn: Callable[[str, str, SessionState], None] | None = None,
    *,
    save_chat_fn: Callable[[str, Sequence[ChatMessage]], bool | SaveChatResult] | None = None,
    deps: CommandDeps | None = None,
) -> bool:
    """Handle a built-in slash command and return True if consumed."""
    d = deps or CommandDeps()
    out = d.console if d.console is not None else console
    eff_save_chat = save_chat_fn if save_chat_fn is not None else d.save_chat_fn
    handlers = _build_slash_handlers(argument, state, run_agy_turn_fn, d, out, eff_save_chat)
    handler = handlers.get(command)
    if handler is None:
        return False
    handler()
    return True

"""Диспетчер и обработчики слэш-команд интерактивного чата W1x."""
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from rich.markup import escape as escape_markup
from rich.panel import Panel

from . import chat_store, config
from . import models as models_mod
from .catalog_ui import first_time_setup_wizard
from .chat_store import (
    SaveChatResult,
    get_active_chat_path,
    save_chat,
)
from .clipboard import copy_to_clipboard
from .config import is_stats_enabled, load_user_config
from .memory import (
    forget_facts,
    load_facts_with_status,
)
from .models import (
    reset_all_models,
    start_background_preload,
)
from .models_ui import choose_model, interactive_config_menu, print_models
from .pull_manager import GLOBAL_PULL_MANAGER
from .pull_ui import run_cli_pull
from .session import (
    SessionState,
    persist_session_chat,
    print_header,
    print_help,
    print_status,
)
from .terminal import console, print_stats, render_message
from .testpy import inspect_latest_python_code, run_interactive_python_test
from .tools.antigravity import redact_secrets
from .tools.workspace import clear_file_workspace, get_file_workspace, set_file_workspace
from .types import ChatMessage


@dataclass(frozen=True)
class CommandDeps:
    """Явные зависимости обработчиков слэш-команд (None берётся из модуля-владельца)."""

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
        console=console if target_console is None else target_console,
    )


def looks_like_launch_command(text: str) -> bool:
    """Определить ошибочный ввод команды запуска скрипта в окно чата."""
    if "\n" in text or "?" in text:
        return False
    normalized = text.strip().lower().replace('"', "")
    if any(q in normalized for q in ("почему", "как ", "ошибка", " fails", " error", "why ", "how ", "what ")):
        return False
    return (
        ".py" in normalized
        and (
            "python.exe" in normalized
            or normalized.startswith("python ")
            or normalized.startswith("py ")
            or normalized.startswith("& ")
        )
    )


def print_tools_panel() -> None:
    """Вывести справочную панель доступных инструментов."""
    console.print(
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


def handle_workspace_cmd(argument: str) -> None:
    current_root = get_file_workspace()
    if not argument:
        console.print(
            f"[dim]Текущая папка: {escape_markup(str(current_root)) if current_root else 'не выбрана'}[/dim]\n"
            "Используй: [cyan]/workspace C:\\путь\\к\\проекту[/cyan] "
            "или [cyan]/workspace off[/cyan]"
        )
        return
    if argument.casefold() in {"off", "none", "выкл"}:
        clear_file_workspace()
        console.print("[green]Доступ к папке проекта отключён.[/green]")
        return
    try:
        selected_root = set_file_workspace(argument.strip('"'))
        console.print(
            f"[green]Папка проекта выбрана только для чтения:[/green] {escape_markup(str(selected_root))}"
        )
    except Exception as error:
        console.print(f"[red]Не удалось выбрать папку: {escape_markup(str(error))}[/red]")


def handle_think_cmd(argument: str, think_mode: bool | str) -> bool | str:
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
        console.print("[red]Используй: /think off|on|low|medium|high[/red]")
        return think_mode
    label = "выключен" if not think_mode else str(think_mode)
    console.print(f"[green]Thinking: {label}.[/green]")
    return think_mode


def handle_memory_cmd(messages: Sequence[ChatMessage], argument: str = "") -> None:
    normalized_arg = ("" if argument is None else str(argument)).strip().casefold()
    if normalized_arg and normalized_arg not in {"all", "все"}:
        console.print("[red]Используй: /memory или /memory all[/red]")
        return

    show_all = normalized_arg in {"all", "все"}
    session_turns = sum(item.get("role") == "user" for item in messages)
    stored_candidates = [
        item for item in messages if item.get("role") in {"user", "assistant"}
    ][-config.MAX_SAVED_MESSAGES:]
    saved_turns = sum(item.get("role") == "user" for item in stored_candidates)
    active_chat_path = get_active_chat_path()
    facts, facts_ok = load_facts_with_status()
    if not facts_ok:
        fact_block = "[yellow]⚠ Не удалось прочитать файл постоянной памяти (показано 0 фактов, файл не изменён).[/yellow]"
    elif not facts:
        fact_block = "Постоянных фактов пока нет."
    elif show_all:
        fact_block = "\n".join(
            f"{idx}. {escape_markup(item['fact'])}"
            for idx, item in enumerate(facts, start=1)
        )
    else:
        fact_lines = "\n".join(
            f"• {escape_markup(item['fact'])}" for item in facts[-10:]
        )
        if len(facts) > 10:
            fact_block = (
                f"{fact_lines}\n\n"
                f"[dim]Показаны последние 10 из {len(facts)} — используй /memory all[/dim]"
            )
        else:
            fact_block = fact_lines

    console.print(
        Panel(
            f"Сообщений пользователя в сессии: [bold]{session_turns}[/bold] "
            f"(сохраняется до {config.MAX_SAVED_MESSAGES} записей диалога, в снимке: [bold]{saved_turns}[/bold])\n"
            f"Постоянных фактов: [bold]{len(facts)}[/bold]\n"
            f"Файл диалога: {escape_markup(str(active_chat_path))}\n"
            f"Файл фактов: {escape_markup(str(config.FACTS_PATH))}\n\n"
            f"{fact_block}\n\n"
            "[dim]/new очищает диалог, но не постоянные факты; "
            "/forget текст удаляет факт[/dim]",
            title="Постоянная память",
            border_style="cyan",
        )
    )


def handle_testpy_cmd(
    argument: str,
    messages: list[ChatMessage],
    system_prompt: str,
    last_response: str,
    *,
    can_persist: bool = True,
    save_chat_fn: Callable[[str, Sequence[ChatMessage]], bool | SaveChatResult] | None = None,
    run_testpy_fn: Callable[[str], tuple[int, str]] | None = None,
) -> str:
    if argument:
        code_to_test = argument
        syntax_error: str | None = None
    else:
        code_to_test, syntax_error = inspect_latest_python_code(messages)
    if not code_to_test:
        if syntax_error:
            console.print(
                "[yellow]Последний Python-блок содержит синтаксическую ошибку "
                f"({escape_markup(syntax_error)}) и не был запущен.[/yellow]"
            )
            return last_response
        console.print("[yellow]В диалоге не найдено исполняемого Python-кода для тестирования.[/yellow]")
        console.print("[dim]Подсказка: вы можете передать код напрямую: /testpy print('hello')[/dim]")
        return last_response

    lines_count = len(code_to_test.splitlines())
    first_line = code_to_test.splitlines()[0][:60]
    console.print(f"[dim]Тестирую Python-код ({lines_count} строк: '{escape_markup(first_line)}')...[/dim]")

    test_runner = run_testpy_fn or run_interactive_python_test
    exit_code, log_content = test_runner(code_to_test)
    if exit_code == 0:
        console.print("[green]✓ Тестирование завершено (код 0). Результат сохранён в диалог.[/green]")
    else:
        console.print(f"[yellow]⚠ Тестирование завершилось с кодом {exit_code}. Результат сохранён в диалог.[/yellow]")

    clean_log = redact_secrets(log_content) if log_content else ""
    if not clean_log:
        session_snippet = "Скрипт выполнился без вывода в консоль"
    elif len(clean_log) > 6000:
        session_snippet = "[... ранний лог запусков сокращён ...]\n" + clean_log[-5900:]
    else:
        session_snippet = clean_log
    messages.append({
        "role": "user",
        "content": (
            "[Системный отчёт: пользователь запустил /testpy в отдельной консоли для проверки последнего кода]\n"
            f"Код завершения: {exit_code}\n"
            f"Лог взаимодействия в консоли:\n```\n{session_snippet}\n```\n"
            "(Если в логе ошибка или неверный результат — разбери причину и предложи исправление; если всё прошло успешно — подтверди)."
        )
    })
    messages.append({
        "role": "assistant",
        "content": f"Лог тестирования получен (код {exit_code}). Если нужно исправить логику или ошибки ввода — напиши!"
    })
    if can_persist:
        _persist_chat_in_cmd(system_prompt, messages, save_chat_fn=save_chat_fn)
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
) -> str:
    models_to_pull = argument.split()
    if not models_to_pull:
        if installed_models_fn is not None:
            installed = installed_models_fn()
            list_err = None if installed else models_mod.LAST_LIST_ERROR
        else:
            installed, list_err = models_mod.get_installed_models_with_status()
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
            interactive_model_catalog()
            wait_for_download_queue()
    else:
        if run_cli_pull_fn is not None:
            run_cli_pull_fn(models_to_pull)
        else:
            pull_mgr = pull_manager if pull_manager is not None else GLOBAL_PULL_MANAGER
            run_cli_pull(pull_mgr, models_to_pull, console_obj=console)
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
    saved = True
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
        out.print(Panel(escape_markup(state.system_prompt), title="System prompt"))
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


def _handle_copy_cmd(
    state: SessionState,
    copy_fn: Callable[[str], Any],
    out: Any,
) -> None:
    resp_to_copy = next(
        (item["content"] for item in reversed(state.messages) if item.get("role") == "assistant"),
        state.last_response,
    )
    if not resp_to_copy:
        out.print("[dim]Ответа для копирования пока нет.[/dim]")
        return
    try:
        copy_fn(resp_to_copy)
        out.print("[green]Последний ответ скопирован.[/green]")
    except Exception as error:
        out.print(f"[red]Не удалось скопировать: {escape_markup(str(error))}[/red]")


def _handle_save_cmd(argument: str, state: SessionState, out: Any) -> None:
    try:
        path = save_chat(state.messages, argument)
        out.print(f"[green]Диалог сохранён:[/green] {escape_markup(str(path))}")
    except Exception as error:
        out.print(f"[red]Не удалось сохранить: {escape_markup(str(error))}[/red]")


def _handle_undo_cmd(
    state: SessionState,
    save_chat_fn: Callable[[str, Sequence[ChatMessage]], bool | SaveChatResult] | None,
    out: Any,
) -> None:
    if not state.undo_turn():
        out.print("[dim]Удалять нечего.[/dim]")
        return
    _persist_and_report(
        state,
        save_chat_fn,
        out,
        ok_msg="[green]Последний ход удалён.[/green]",
        mem_only_msg="[yellow]Последний ход удалён только в памяти сессии.[/yellow]",
    )


def _handle_agy_cmd(
    argument: str,
    state: SessionState,
    run_agy_turn_fn: Callable[[str, str, SessionState], None] | None,
    out: Any,
) -> None:
    if not argument:
        out.print("[dim]Используй: /agy задача для старшей модели[/dim]")
    elif run_agy_turn_fn is not None:
        run_agy_turn_fn(argument, argument, state)
    else:
        out.print("[yellow]Эскалация Antigravity недоступна в текущем контексте.[/yellow]")


def _handle_stats_cmd(state: SessionState, out: Any) -> None:
    state.stats_enabled = not state.stats_enabled
    state.stats_session_override = True
    out.print(f"[green]Статистика {'включена' if state.stats_enabled else 'выключена'}.[/green]")
    if state.stats_enabled:
        print_stats(state.last_stats)


def dispatch_slash_command(
    command: str,
    argument: str,
    state: SessionState,
    run_agy_turn_fn: Callable[[str, str, SessionState], None] | None = None,
    *,
    save_chat_fn: Callable[[str, Sequence[ChatMessage]], bool | SaveChatResult] | None = None,
    deps: CommandDeps | None = None,
) -> bool:
    """Обработать встроенную слэш-команду и вернуть True, если ход завершён."""
    d = deps or CommandDeps()
    out = d.console if d.console is not None else console
    eff_save_chat = save_chat_fn if save_chat_fn is not None else d.save_chat_fn
    eff_load_cfg = d.load_user_config_fn or load_user_config
    eff_cfg_menu = d.interactive_config_menu_fn or interactive_config_menu
    eff_installed = d.installed_models_fn or models_mod.installed_models
    eff_reset_models = d.reset_all_models_fn or reset_all_models
    eff_preload = d.start_background_preload_fn or start_background_preload
    eff_header = d.print_header_fn or print_header
    eff_help = d.print_help_fn or (lambda: print_help(console=out))
    eff_print_models = d.print_models_fn or print_models
    eff_print_status = d.print_status_fn or (
        lambda model, think, stats, msgs, totals: print_status(
            model, think, stats, msgs, totals, console=out
        )
    )
    eff_tools_panel = d.print_tools_panel_fn or print_tools_panel
    eff_copy = d.copy_to_clipboard_fn or copy_to_clipboard
    eff_choose_model = d.choose_model_fn or choose_model

    def _run_config_and_sync() -> None:
        before_stats = is_stats_enabled(eff_load_cfg())
        model_explicitly_changed = eff_cfg_menu()
        updated_cfg = eff_load_cfg()
        after_stats = is_stats_enabled(updated_cfg)
        if after_stats != before_stats or not state.stats_session_override:
            state.stats_enabled = after_stats
            if after_stats != before_stats:
                state.stats_session_override = False
        configured_model = updated_cfg.get("default_model")
        if configured_model and configured_model != state.model and model_explicitly_changed is not False:
            _switch_active_model(
                state,
                configured_model,
                reset_fn=eff_reset_models,
                preload_fn=eff_preload,
                header_fn=eff_header,
            )

    def _handle_model() -> None:
        selected = eff_choose_model(current=state.model)
        if selected is not None and selected != state.model:
            _switch_active_model(
                state,
                selected,
                reset_fn=eff_reset_models,
                preload_fn=eff_preload,
                header_fn=eff_header,
            )

    def _handle_pull() -> None:
        state.model = handle_pull_cmd(
            argument,
            state.model,
            installed_models_fn=d.installed_models_fn,
            wizard_fn=d.wizard_fn,
            start_background_preload_fn=d.start_background_preload_fn,
            print_header_fn=d.print_header_fn,
            pull_manager=d.pull_manager,
            run_cli_pull_fn=d.run_cli_pull_fn,
        )

    def _handle_new() -> None:
        state.reset_context()
        _persist_and_report(
            state,
            eff_save_chat,
            out,
            ok_msg="[green]Новый диалог начат.[/green]",
            mem_only_msg="[yellow]Новый диалог начат только в памяти текущей сессии.[/yellow]",
        )

    def _handle_forget() -> None:
        result = forget_facts(argument)
        render_message(result, role="notice" if result.startswith("Ошибка") else "assistant")

    def _handle_testpy() -> None:
        state.last_response = handle_testpy_cmd(
            argument,
            state.messages,
            state.system_prompt,
            state.last_response,
            can_persist=state.chat_loaded_ok,
            save_chat_fn=eff_save_chat,
            run_testpy_fn=d.run_testpy_fn,
        )

    handlers: dict[str, Callable[[], object]] = {
        "/help": eff_help,
        "/?": eff_help,
        "/config": _run_config_and_sync,
        "/settings": _run_config_and_sync,
        "/настройки": _run_config_and_sync,
        "/unload": lambda: eff_reset_models(show_message=True),
        "/free": lambda: eff_reset_models(show_message=True),
        "/models": lambda: eff_print_models(eff_installed()),
        "/tools": eff_tools_panel,
        "/workspace": lambda: handle_workspace_cmd(argument),
        "/memory": lambda: handle_memory_cmd(state.messages, argument),
        "/status": lambda: eff_print_status(
            state.model, state.think_mode, state.stats_enabled, state.messages, state.totals
        ),
        "/pull": _handle_pull,
        "/download": _handle_pull,
        "/скачать": _handle_pull,
        "/model": _handle_model,
        "/new": _handle_new,
        "/clear": _handle_new,
        "/cls": lambda: (out.clear(), eff_header(state.model)),
        "/stats": lambda: _handle_stats_cmd(state, out),
        "/agy": lambda: _handle_agy_cmd(argument, state, run_agy_turn_fn, out),
        "/think": lambda: setattr(state, "think_mode", handle_think_cmd(argument, state.think_mode)),
        "/forget": _handle_forget,
        "/system": lambda: _handle_system_cmd(argument, state, eff_save_chat, out),
        "/copy": lambda: _handle_copy_cmd(state, eff_copy, out),
        "/testpy": _handle_testpy,
        "/save": lambda: _handle_save_cmd(argument, state, out),
        "/undo": lambda: _handle_undo_cmd(state, eff_save_chat, out),
    }
    handler = handlers.get(command)
    if handler is None:
        return False
    handler()
    return True

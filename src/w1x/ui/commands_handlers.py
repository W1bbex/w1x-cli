"""Pure text formatting and report builders for slash command handlers."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from rich.markup import escape as escape_markup

from .. import config
from ..config import is_stats_enabled
from ..core.session import SessionState
from ..storage.chat_store import SaveChatResult, save_chat
from ..types import ChatMessage, MemoryFact
from .terminal import print_stats


def build_memory_panel_text(
    messages: Sequence[ChatMessage],
    facts: Sequence[MemoryFact],
    *,
    facts_ok: bool,
    show_all: bool,
    active_chat_path: Path,
) -> str:
    """Format the body text for the /memory Rich panel."""
    session_turns = sum(item.get("role") == "user" for item in messages)
    stored_candidates = [
        item for item in messages if item.get("role") in {"user", "assistant"}
    ][-config.MAX_SAVED_MESSAGES:]
    saved_turns = sum(item.get("role") == "user" for item in stored_candidates)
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
        fact_lines = "\n".join(f"• {escape_markup(item['fact'])}" for item in facts[-10:])
        fact_block = (
            f"{fact_lines}\n\n[dim]Показаны последние 10 из {len(facts)} — используй /memory all[/dim]"
            if len(facts) > 10
            else fact_lines
        )
    facts_count_label = str(len(facts)) if facts_ok else "недоступно"
    return (
        f"Сообщений пользователя в сессии: [bold]{session_turns}[/bold] "
        f"(сохраняется до {config.MAX_SAVED_MESSAGES} записей диалога, в снимке: [bold]{saved_turns}[/bold])\n"
        f"Постоянных фактов: [bold]{facts_count_label}[/bold]\n"
        f"Файл диалога: {escape_markup(str(active_chat_path))}\n"
        f"Файл фактов: {escape_markup(str(config.FACTS_PATH))}\n\n"
        f"{fact_block}\n\n"
        "[dim]/new очищает диалог, но не постоянные факты; /forget текст удаляет факт[/dim]"
    )


def format_testpy_report(exit_code: int, clean_log: str) -> tuple[str, str]:
    """Return (user_report_message, assistant_ack_message) for a /testpy run."""
    if not clean_log:
        session_snippet = "Скрипт выполнился без вывода в консоль"
    elif len(clean_log) > 6000:
        session_snippet = "[... ранний лог запусков сокращён ...]\n" + clean_log[-5900:]
    else:
        session_snippet = clean_log
    user_report = (
        "[Системный отчёт: пользователь запустил /testpy в отдельной консоли для проверки последнего кода]\n"
        f"Код завершения: {exit_code}\n"
        f"Лог взаимодействия в консоли:\n```\n{session_snippet}\n```\n"
        "(Если в логе ошибка или неверный результат — разбери причину и предложи исправление; если всё прошло успешно — подтверди)."
    )
    ack = f"Лог тестирования получен (код {exit_code}). Если нужно исправить логику или ошибки ввода — напиши!"
    return user_report, ack


def handle_copy_cmd(state: SessionState, copy_fn: Callable[[str], Any], out: Any) -> None:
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


def handle_save_cmd(argument: str, state: SessionState, out: Any) -> None:
    try:
        path = save_chat(state.messages, argument)
        out.print(f"[green]Диалог сохранён:[/green] {escape_markup(str(path))}")
    except Exception as error:
        out.print(f"[red]Не удалось сохранить: {escape_markup(str(error))}[/red]")


def handle_undo_cmd(
    state: SessionState,
    save_chat_fn: Callable[[str, Sequence[ChatMessage]], bool | SaveChatResult] | None,
    out: Any,
    persist_and_report_fn: Callable[..., None],
) -> None:
    if not state.undo_turn():
        out.print("[dim]Удалять нечего.[/dim]")
        return
    persist_and_report_fn(
        state,
        save_chat_fn,
        out,
        ok_msg="[green]Последний ход удалён.[/green]",
        mem_only_msg="[yellow]Последний ход удалён только в памяти сессии.[/yellow]",
    )


def handle_agy_cmd(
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


def handle_stats_cmd(state: SessionState, out: Any) -> None:
    state.stats_enabled = not state.stats_enabled
    state.stats_session_override = True
    out.print(f"[green]Статистика {'включена' if state.stats_enabled else 'выключена'}.[/green]")
    if state.stats_enabled:
        print_stats(state.last_stats, console_obj=out)


def run_config_and_sync(
    state: SessionState,
    *,
    load_cfg_fn: Callable[[], Any],
    cfg_menu_fn: Callable[[], Any],
    reset_models_fn: Callable[..., Any],
    preload_fn: Callable[[str], Any],
    header_fn: Callable[[str], Any],
    switch_model_fn: Callable[..., None],
) -> None:
    before_stats = is_stats_enabled(load_cfg_fn())
    model_explicitly_changed = cfg_menu_fn()
    updated_cfg = load_cfg_fn()
    after_stats = is_stats_enabled(updated_cfg)
    if after_stats != before_stats or not state.stats_session_override:
        state.stats_enabled = after_stats
        if after_stats != before_stats:
            state.stats_session_override = False
    configured_model = updated_cfg.get("default_model")
    if configured_model and configured_model != state.model and model_explicitly_changed is not False:
        switch_model_fn(
            state, configured_model, reset_fn=reset_models_fn, preload_fn=preload_fn, header_fn=header_fn
        )


def handle_model_cmd(
    state: SessionState,
    *,
    choose_model_fn: Callable[..., str | None],
    reset_models_fn: Callable[..., Any],
    preload_fn: Callable[[str], Any],
    header_fn: Callable[[str], Any],
    switch_model_fn: Callable[..., None],
) -> None:
    selected = choose_model_fn(current=state.model)
    if selected is not None and selected != state.model:
        switch_model_fn(state, selected, reset_fn=reset_models_fn, preload_fn=preload_fn, header_fn=header_fn)

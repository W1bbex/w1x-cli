"""Main W1x application UI and interactive chat REPL loop."""
from __future__ import annotations

import sys
import time
from typing import Literal

from prompt_toolkit.formatted_text import HTML
from rich.markup import escape as escape_markup
from rich.panel import Panel

from .. import config
from ..config import EXIT_COMMANDS, is_stats_enabled, load_user_config
from ..core import models as models_mod
from ..core.engine import generate_answer
from ..core.models import (
    cancel_own_preload,
    register_console_ctrl_handler,
    reset_all_models,
    start_background_preload,
    wait_for_model_ready,
)
from ..core.pull_manager import GLOBAL_PULL_MANAGER
from ..core.session import SessionState, persist_session_chat
from ..core.stats import direct_tool_stats
from ..core.turn_planner import (
    FailureReason,
    TurnPlan,
    apply_turn_failure,
    apply_turn_success,
    plan_chat_turn,
)
from ..logging_setup import setup_logging
from ..storage.chat_store import (
    consume_conflict_notice,
    load_current_chat_with_status,
    save_current_chat_with_result,
)
from ..storage.memory import (
    extract_forget_request,
    extract_remember_request,
    forget_facts,
    looks_like_memory_question,
    migrate_explicit_memory,
    recall_facts,
    remember_fact,
)
from ..tools.antigravity import (
    is_agy_declined_in_text,
    should_auto_escalate,
)
from ..types import ChatMessage
from .catalog_ui import first_time_setup_wizard
from .cli import parse_cli_args, run_cli_oneshot
from .clipboard import copy_to_clipboard
from .commands import (
    dispatch_slash_command,
    looks_like_launch_command,
)
from .models_ui import choose_model, interactive_config_menu, print_models
from .presenter import (
    TerminalEnginePresenter,
    render_model_list_error,
    render_reset_outcome,
    run_agy_for_user,
)
from .prompts import (
    bind_session_state,
    install_win32_key_bindings,
    read_input,
    secondary_session,
)
from .session_views import print_header, print_help, print_persist_warnings, print_status
from .terminal import (
    configure_utf8_console,
    console,
    print_stats,
    render_message,
    run_with_spinner,
    show_terminal_emoji_hint,
)
from .testpy import run_interactive_python_test

__all__ = [
    "GLOBAL_PULL_MANAGER",
    "SessionState",
    "copy_to_clipboard",
    "first_time_setup_wizard",
    "interactive_config_menu",
    "main",
    "print_header",
    "print_help",
    "print_models",
    "print_status",
    "run_interactive_python_test",
]


def installed_models() -> list[str]:
    """Return installed models via the current models module binding."""
    return models_mod.installed_models(on_error=render_model_list_error)


def shutdown() -> None:
    """Unload active models before exiting the CLI."""
    console.print()
    unloaded = reset_all_models(
        show_message=True,
        wait_timeout=5.0,
        on_report=render_reset_outcome,
    )
    if unloaded:
        safe_names = ", ".join(escape_markup(name) for name in unloaded)
        console.print(f"[dim]Модели выгружены из памяти: {safe_names}[/dim]")
    else:
        console.print("[dim]Сессия завершена.[/dim]")


def _persist_session_chat(state: SessionState) -> bool:
    """Persist the current chat only when initial load succeeded."""
    if not state.chat_loaded_ok:
        return False
    return persist_session_chat(
        state.system_prompt,
        state.messages,
        consume_notice_fn=consume_conflict_notice,
        on_result=lambda saved, conflict: print_persist_warnings(saved, conflict, console=console),
    )


def _record_direct_reply(
    prompt_text: str,
    reply_text: str,
    tool_name: str,
    started_ns: int,
    state: SessionState,
) -> None:
    """Record a direct tool or memory reply into history and stats."""
    stats = direct_tool_stats(tool_name, started_ns)
    state.append_user_message(prompt_text)
    state.append_assistant_reply(reply_text, stats)
    _persist_session_chat(state)
    if state.stats_enabled and state.last_stats:
        print_stats(state.last_stats)


def _confirm_agy_transfer(
    task_text: str,
    messages: list[ChatMessage],
) -> Literal["cancel", "task_only", "with_context"]:
    """Show redacted payload preview and ask for explicit Antigravity consent."""
    from ..tools.antigravity import prepare_agy_payload, recent_context_for_agy

    raw_ctx = recent_context_for_agy(messages)
    prepared = prepare_agy_payload(task_text, raw_ctx)
    preview_lines = [
        f"[bold]Задача ({len(prepared.task)} симв.):[/bold]\n{escape_markup(prepared.task)}",
    ]
    if prepared.context:
        preview_lines.append(
            f"[bold]Контекст диалога ({len(prepared.context)} симв., по умолчанию НЕ передаётся):[/bold]\n"
            f"{escape_markup(prepared.context)}"
        )
    else:
        preview_lines.append("[dim]Контекст диалога: не передаётся.[/dim]")
    preview_lines.append(
        "[dim]⚠ Автомаскировка скрывает типовые ключи, но может пропустить нестандартные токены — проверьте текст выше.[/dim]"
    )
    console.print()
    console.print(
        Panel(
            "\n\n".join(preview_lines),
            title="Внешняя передача в Antigravity (agy)",
            border_style="cyan",
        )
    )
    prompt_label = (
        "<b><ansicyan>Отправить в Antigravity? [y — только задача / c — с контекстом / N — отмена] › </ansicyan></b>"
        if prepared.context
        else "<b><ansicyan>Разрешить отправку во внешнюю модель Antigravity? [y/N] › </ansicyan></b>"
    )
    try:
        confirm = secondary_session.prompt(HTML(prompt_label)).strip().lower()
    except (KeyboardInterrupt, EOFError):
        return "cancel"
    if confirm in {"y", "yes", "д", "да"}:
        return "task_only"
    if prepared.context and confirm in {"c", "ctx", "context", "к", "контекст"}:
        return "with_context"
    return "cancel"


def _run_agy_turn(
    user_text: str,
    task_text: str,
    state: SessionState,
    *,
    already_confirmed: bool = False,
    include_context: bool = False,
) -> None:
    """Execute an Antigravity turn with explicit consent and record the result."""
    effective_include_context = include_context
    if not already_confirmed:
        decision = _confirm_agy_transfer(task_text, state.messages)
        if decision == "cancel":
            console.print("[dim]Передача в Antigravity отменена пользователем.[/dim]")
            return
        effective_include_context = decision == "with_context"
    started_ns = time.perf_counter_ns()
    try:
        result = run_agy_for_user(
            task_text,
            state.messages,
            include_context=effective_include_context,
        )
    except KeyboardInterrupt:
        console.print("\n[yellow]Antigravity остановлена пользователем.[/yellow]")
        return
    if not result.ok:
        return
    _record_direct_reply(user_text, result.text, "Antigravity", started_ns, state)


def _emit_memory_reply(prompt: str, reply_text: str, state: SessionState) -> bool:
    started_ns = time.perf_counter_ns()
    console.print()
    render_message("Память ›", role="assistant_label")
    render_message(reply_text, role="assistant")
    _record_direct_reply(prompt, reply_text, "memory", started_ns, state)
    return True


def _try_memory_shortcut(prompt: str, state: SessionState) -> bool:
    """Handle explicit persistent-memory requests without invoking the LLM."""
    fact_to_remember = extract_remember_request(prompt)
    fact_to_forget = extract_forget_request(prompt)
    if fact_to_remember:
        result = remember_fact(fact_to_remember)
    elif fact_to_forget:
        result = forget_facts(fact_to_forget)
    else:
        result = None

    if result is not None:
        return _emit_memory_reply(prompt, result, state)

    if looks_like_memory_question(prompt):
        memory_answer = recall_facts(prompt)
        if (
            not memory_answer.startswith("Ошибка:")
            and "нет подходящего факта" not in memory_answer
            and not memory_answer.endswith("пуста.")
        ):
            return _emit_memory_reply(prompt, memory_answer, state)

    return False


def _finish_turn_failure(
    plan: TurnPlan,
    state: SessionState,
    reason: FailureReason,
    error_text: str = "",
) -> None:
    effect = apply_turn_failure(plan, state, reason=reason, error_text=error_text)
    if effect.persist:
        _persist_session_chat(state)
    for idx, notice in enumerate(effect.notices):
        kind = effect.notice_kinds[idx] if idx < len(effect.notice_kinds) else "warn"
        safe_text = escape_markup(notice)
        if kind == "error":
            console.print(f"\n[bold red]{safe_text}[/bold red]")
        elif kind == "hint":
            console.print(f"[dim]{safe_text}[/dim]")
        else:
            console.print(f"[yellow]{safe_text}[/yellow]")


def _execute_chat_turn(
    prompt: str,
    retrying: bool,
    state: SessionState,
    *,
    allow_antigravity: bool = False,
) -> None:
    """Execute one Ollama chat turn and persist the outcome."""
    plan = plan_chat_turn(
        prompt,
        retrying=retrying,
        state=state,
        allow_antigravity=allow_antigravity,
    )
    if plan is None:
        console.print("[dim]Нет вопроса для повторного ответа.[/dim]")
        return

    try:
        wait_for_model_ready(state.model, spinner_fn=run_with_spinner)
        response, response_stats, interrupted = generate_answer(
            state.model,
            plan.request_messages,
            state.think_mode,
            allow_antigravity=plan.allow_antigravity,
            presenter=TerminalEnginePresenter(),
        )
    except KeyboardInterrupt:
        _finish_turn_failure(plan, state, "interrupt")
        return
    except Exception as error:
        _finish_turn_failure(plan, state, "error", f"{type(error).__name__}: {error}")
        return

    if interrupted:
        _finish_turn_failure(plan, state, "interrupt")
        return
    if isinstance(response_stats, dict) and response_stats.get("failed"):
        _finish_turn_failure(plan, state, "failed_stats")
        return
    if not str(response or "").strip():
        _finish_turn_failure(plan, state, "empty")
        return

    effect = apply_turn_success(plan, state, response, response_stats)
    if effect.persist:
        _persist_session_chat(state)
    if state.stats_enabled and state.last_stats:
        print_stats(state.last_stats)
    if "```" in response and any(kw in response for kw in ("```python", "```py", "def ", "import ")):
        console.print("[dim]💡 Протестировать код в отдельном окне: [cyan]/testpy[/cyan][/dim]")


def _init_interactive_session(model: str) -> SessionState:
    start_background_preload(model)
    system_prompt, messages, chat_loaded_ok = load_current_chat_with_status()
    migrated_facts = migrate_explicit_memory(messages) if chat_loaded_ok else 0
    last_response = next(
        (item["content"] for item in reversed(messages) if item["role"] == "assistant"),
        "",
    )
    state = SessionState(
        model=model,
        system_prompt=system_prompt,
        messages=messages,
        think_mode=False,
        stats_enabled=is_stats_enabled(load_user_config()),
        last_response=last_response,
        chat_loaded_ok=chat_loaded_ok,
    )
    bind_session_state(
        state,
        persist_fn=lambda sys_p, msgs: persist_session_chat(
            sys_p,
            msgs,
            save_fn=save_current_chat_with_result,
            consume_notice_fn=consume_conflict_notice,
            on_result=lambda saved, conflict: print_persist_warnings(saved, conflict, console=console),
        ),
    )
    print_header(state.model)
    if not state.chat_loaded_ok:
        console.print(
            "[yellow]⚠ Не удалось прочитать сохранённый чат с диска; "
            "автосохранение в current-chat.json отключено на эту сессию "
            "(используй /save для ручного экспорта).[/yellow]"
        )
    restored_turns = sum(item["role"] == "user" for item in state.messages)
    if restored_turns:
        console.print(f"[dim]Память восстановлена: {restored_turns} сообщений пользователя.[/dim]")
    if migrated_facts:
        console.print(f"[dim]В постоянную память перенесено фактов: {migrated_facts}.[/dim]")
    return state


def _handle_repl_prompt(prompt: str, state: SessionState) -> bool:
    """Process one non-empty REPL prompt. Return True to exit the chat loop."""
    if prompt.lower() in EXIT_COMMANDS:
        return True

    command_line = prompt.split(maxsplit=1)
    command = command_line[0].lower()
    argument = command_line[1].strip() if len(command_line) > 1 else ""
    if dispatch_slash_command(
        command,
        argument,
        state,
        run_agy_turn_fn=_run_agy_turn,
        save_chat_fn=save_current_chat_with_result,
    ):
        return False
    if looks_like_launch_command(prompt):
        console.print(
            "[yellow]Это команда запуска Python. Сейчас ты внутри чата: "
            "введи q, а затем выполни команду в CMD или PowerShell.[/yellow]"
        )
        return False
    if _try_memory_shortcut(prompt, state):
        return False
    if command != "/retry" and is_agy_declined_in_text(prompt):
        _execute_chat_turn(prompt, retrying=False, state=state, allow_antigravity=False)
        return False
    if command != "/retry" and should_auto_escalate(prompt):
        decision = _confirm_agy_transfer(prompt, state.messages)
        if decision != "cancel":
            _run_agy_turn(
                prompt,
                prompt,
                state,
                already_confirmed=True,
                include_context=(decision == "with_context"),
            )
        else:
            _execute_chat_turn(prompt, retrying=False, state=state, allow_antigravity=False)
        return False
    if command == "/retry" and argument:
        console.print(
            "[yellow]Команда /retry не принимает аргументы — повторяю последний запрос.[/yellow]"
        )
    _execute_chat_turn(prompt, retrying=(command == "/retry"), state=state)
    return False


def _run_interactive_chat(model: str) -> int:
    """Run the main interactive chat loop for the selected model."""
    state = _init_interactive_session(model)
    try:
        while True:
            try:
                prompt = read_input().strip()
            except KeyboardInterrupt:
                console.print("\n[dim]Для выхода введи q или /exit.[/dim]")
                continue
            except EOFError:
                return 0
            if not prompt:
                continue
            try:
                if _handle_repl_prompt(prompt, state):
                    return 0
            except KeyboardInterrupt:
                console.print("\n[dim]Действие прервано. Для выхода введи q или /exit.[/dim]")
                continue
    finally:
        bind_session_state(None)
        shutdown()


def main() -> None:
    """CLI entry point for W1x."""
    config.ensure_data_dirs()
    raw_args = sys.argv[1:]
    parsed = parse_cli_args(raw_args)
    setup_logging(debug=parsed.debug)

    configure_utf8_console()
    install_win32_key_bindings()
    register_console_ctrl_handler()

    if parsed.action != "interactive":
        exit_code = run_cli_oneshot(
            raw_args,
            run_interactive_fn=_run_interactive_chat,
            first_time_setup_wizard_fn=first_time_setup_wizard,
            interactive_config_menu_fn=interactive_config_menu,
            pull_manager=GLOBAL_PULL_MANAGER,
            parsed_args=parsed,
        )
        if exit_code:
            raise SystemExit(exit_code)
        return

    show_terminal_emoji_hint()
    model = choose_model()
    if model is None:
        cancel_own_preload(wait_timeout=2.0)
        if (
            models_mod.get_last_list_error() is not None
            or GLOBAL_PULL_MANAGER.has_session_errors()
        ):
            raise SystemExit(1)
        return

    _run_interactive_chat(model)

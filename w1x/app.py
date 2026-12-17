"""Главный интерфейс приложения W1x и цикл интерактивного диалога."""
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from prompt_toolkit.formatted_text import HTML
from rich.markup import escape as escape_markup
from rich.panel import Panel

from . import config
from . import models as models_mod
from .catalog_ui import first_time_setup_wizard
from .chat_store import (
    SaveChatResult,
    consume_conflict_notice,
    load_current_chat_with_status,
    save_current_chat,
    save_current_chat_with_result,
)
from .cli import parse_cli_args, run_cli_oneshot
from .clipboard import copy_to_clipboard
from .commands import (
    dispatch_slash_command,
    handle_memory_cmd,
    handle_pull_cmd,
    handle_testpy_cmd,
    handle_think_cmd,
    handle_workspace_cmd,
    looks_like_launch_command,
    print_tools_panel,
)
from .config import ACTIVE_SESSION_DATA, EXIT_COMMANDS, is_stats_enabled, load_user_config
from .engine import generate_answer
from .logging_setup import setup_logging
from .memory import (
    extract_forget_request,
    extract_remember_request,
    forget_facts,
    looks_like_memory_question,
    migrate_explicit_memory,
    recall_facts,
    remember_fact,
)
from .models import (
    cancel_own_preload,
    register_console_ctrl_handler,
    reset_all_models,
    start_background_preload,
    wait_for_model_ready,
)
from .models_ui import choose_model, interactive_config_menu, print_models
from .prompts import (
    read_input,
    secondary_session,
    set_undo_persist_callback,
)
from .pull_manager import GLOBAL_PULL_MANAGER
from .session import (
    SessionState,
    print_header,
    print_help,
    print_status,
)
from .stats import direct_tool_stats
from .terminal import (
    configure_utf8_console,
    console,
    print_stats,
    render_message,
    show_terminal_emoji_hint,
)
from .testpy import run_interactive_python_test
from .tools.antigravity import (
    is_agy_declined_in_text,
    run_agy_for_user,
    should_auto_escalate,
)
from .types import ChatMessage, StatsRecord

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

# Обратная совместимость для тестов и внешних вызовов
_SessionState = SessionState
_run_cli_oneshot = run_cli_oneshot
_dispatch_slash_command = dispatch_slash_command
_handle_memory_cmd = handle_memory_cmd
_handle_testpy_cmd = handle_testpy_cmd
_handle_pull_cmd = handle_pull_cmd
_handle_think_cmd = handle_think_cmd
_handle_workspace_cmd = handle_workspace_cmd
_print_tools_panel = print_tools_panel


def installed_models() -> list[str]:
    """Вернуть установленные модели через текущую ссылку модуля models."""
    return models_mod.installed_models()


def shutdown() -> None:
    """Выгрузить активные модели перед завершением CLI."""
    console.print()
    unloaded = reset_all_models(wait_timeout=5.0)
    if unloaded:
        console.print(f"[dim]Модели выгружены из памяти: {', '.join(unloaded)}[/dim]")
    else:
        console.print("[dim]Сессия завершена.[/dim]")


_DEFAULT_SAVE_CURRENT_CHAT = save_current_chat
_DEFAULT_CONSUME_CONFLICT_NOTICE = consume_conflict_notice


def _persist_session_chat(state: SessionState) -> bool:
    """Сохранить текущий диалог на диск только если загрузка сессии прошла без ошибок."""
    if not state.chat_loaded_ok:
        return False
    if (
        save_current_chat is _DEFAULT_SAVE_CURRENT_CHAT
        and consume_conflict_notice is _DEFAULT_CONSUME_CONFLICT_NOTICE
    ):
        result = save_current_chat_with_result(
            state.system_prompt,
            state.messages,
            consume_notice=True,
        )
        saved = result.saved
        conflict_path = result.conflict_path
    else:
        raw_result = save_current_chat(state.system_prompt, state.messages)
        if isinstance(raw_result, SaveChatResult):
            saved = raw_result.saved
            conflict_path = raw_result.conflict_path
        else:
            saved = bool(raw_result)
            conflict_path = consume_conflict_notice()
    if conflict_path is not None:
        console.print(
            "[yellow]⚠ Обнаружена параллельная сессия: чтобы не затереть общий current-chat.json, "
            f"история этого окна сохраняется в {escape_markup(conflict_path.name)}.[/yellow]"
        )
    if not saved:
        console.print(
            "[yellow]⚠ Не удалось сохранить изменения диалога в файл сессии.[/yellow]"
        )
    return saved


def _save_chat_for_commands(
    system_prompt: str,
    messages: Sequence[ChatMessage],
) -> bool | SaveChatResult:
    """Адаптер сохранения истории для обработчиков слэш-команд."""
    if (
        save_current_chat is _DEFAULT_SAVE_CURRENT_CHAT
        and consume_conflict_notice is _DEFAULT_CONSUME_CONFLICT_NOTICE
    ):
        return save_current_chat_with_result(system_prompt, messages, consume_notice=True)
    return save_current_chat(system_prompt, list(messages))


def _record_direct_reply(
    prompt_text: str,
    reply_text: str,
    tool_name: str,
    started_ns: int,
    state: SessionState,
) -> None:
    """Записать мгновенный ответ инструмента или памяти в историю и обновить статистику."""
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
    """Показать очищенный текст отправки, режим по умолчанию (только задача) и запросить согласие."""
    from .tools.antigravity import prepare_agy_payload, recent_context_for_agy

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
    """Выполнить запрос к старшей модели Antigravity с явным подтверждением и сохранением результата."""
    effective_include_context = include_context
    if not already_confirmed:
        decision = _confirm_agy_transfer(task_text, state.messages)
        if decision == "cancel":
            console.print("[dim]Передача в Antigravity отменена пользователем.[/dim]")
            return
        effective_include_context = decision == "with_context"
    started_ns = time.perf_counter_ns()
    try:
        try:
            result = run_agy_for_user(
                task_text,
                state.messages,
                include_context=effective_include_context,
            )
        except TypeError:
            result = run_agy_for_user(task_text, state.messages)
    except KeyboardInterrupt:
        console.print("\n[yellow]Antigravity остановлена пользователем.[/yellow]")
        return
    if result.startswith("ESCALATE_ERROR:"):
        return
    _record_direct_reply(user_text, result, "Antigravity", started_ns, state)


def _emit_memory_reply(prompt: str, reply_text: str, state: SessionState) -> bool:
    started_ns = time.perf_counter_ns()
    console.print()
    render_message("Память ›", role="assistant_label")
    render_message(reply_text, role="assistant")
    _record_direct_reply(prompt, reply_text, "memory", started_ns, state)
    return True


def _try_memory_shortcut(prompt: str, state: SessionState) -> bool:
    """Обработать явный запрос к постоянной памяти без запуска модели."""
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


TurnMode = Literal["new", "retry_cancelled", "retry_replace", "retry_unanswered"]


@dataclass(frozen=True)
class _TurnPlan:
    mode: TurnMode
    user_prompt: str
    allow_antigravity: bool
    request_messages: list[ChatMessage]


@dataclass(frozen=True)
class _TurnEffect:
    persist: bool
    notices: tuple[str, ...] = ()


def _plan_chat_turn(
    prompt: str,
    *,
    retrying: bool,
    state: SessionState,
    allow_antigravity: bool = False,
) -> _TurnPlan | None:
    """Построить план следующего хода диалога без побочных эффектов ввода-вывода."""
    messages = state.messages
    if retrying:
        saved_cancelled, cancelled_allow_agy = state.pop_cancelled_turn()
        if saved_cancelled:
            cancelled_msg: ChatMessage = {
                "role": "user",
                "content": saved_cancelled,
                "allow_antigravity": bool(cancelled_allow_agy),
            }
            return _TurnPlan(
                mode="retry_cancelled",
                user_prompt=saved_cancelled,
                allow_antigravity=cancelled_allow_agy,
                request_messages=[*messages, cancelled_msg],
            )
        if len(messages) >= 2 and messages[-1]["role"] == "assistant" and messages[-2]["role"] == "user":
            request_messages = list(messages[:-1])
            return _TurnPlan(
                mode="retry_replace",
                user_prompt=request_messages[-1]["content"],
                allow_antigravity=request_messages[-1].get("allow_antigravity") is True,
                request_messages=request_messages,
            )
        if messages and messages[-1]["role"] == "user":
            request_messages = list(messages)
            return _TurnPlan(
                mode="retry_unanswered",
                user_prompt=request_messages[-1]["content"],
                allow_antigravity=request_messages[-1].get("allow_antigravity") is True,
                request_messages=request_messages,
            )
        return None

    state.append_user_message(prompt, allow_antigravity=allow_antigravity)
    return _TurnPlan(
        mode="new",
        user_prompt=prompt,
        allow_antigravity=allow_antigravity,
        request_messages=messages,
    )


def _apply_turn_failure(
    plan: _TurnPlan,
    state: SessionState,
    *,
    reason: Literal["interrupt", "error", "failed_stats", "empty"],
    error_text: str = "",
) -> _TurnEffect:
    """Применить откат/сохранение черновика при неуспешном ходе и вернуть план уведомлений."""
    if plan.mode == "retry_cancelled":
        state.set_cancelled_prompt(
            plan.user_prompt,
            allow_antigravity=plan.allow_antigravity,
        )
        persist = False
    elif plan.mode == "new":
        if reason == "interrupt":
            state.set_cancelled_prompt(
                plan.user_prompt,
                allow_antigravity=plan.allow_antigravity,
            )
        state.rollback_last_turn()
        persist = True
    else:
        persist = False

    notices: list[str] = []
    if reason == "interrupt":
        if plan.mode == "retry_replace":
            notices.append("[yellow]Генерация остановлена. Предыдущие вопрос и ответ сохранены.[/yellow]")
        elif plan.mode == "retry_unanswered":
            notices.append("[yellow]Генерация остановлена. Сохранённый вопрос остался в истории.[/yellow]")
        elif plan.mode == "retry_cancelled":
            notices.append(
                "[yellow]Генерация остановлена. Исходный вопрос сохранён — "
                "можешь нажать [cyan]Ctrl+S[/cyan] или повторить `/retry`.[/yellow]"
            )
        else:
            notices.append("[yellow]Генерация остановлена. Запрос удалён из памяти модели (будто не писали).[/yellow]")
            notices.append("[dim]💡 Нажми [cyan]Ctrl+S[/cyan], чтобы вернуть отменённый запрос в строку ввода.[/dim]")
        return _TurnEffect(persist=persist, notices=tuple(notices))

    if reason == "error":
        notices.append(f"\n[bold red]Ошибка Ollama:[/bold red] {error_text}")
    elif reason == "empty":
        notices.append("[yellow]Модель не вернула текст.[/yellow]")

    if plan.mode == "retry_replace":
        notices.append("[dim]Предыдущие вопрос и ответ сохранены.[/dim]")
    return _TurnEffect(persist=persist, notices=tuple(notices))


def _apply_turn_success(
    plan: _TurnPlan,
    state: SessionState,
    response: str,
    response_stats: StatsRecord | None,
) -> _TurnEffect:
    """Зафиксировать успешный ответ модели в состоянии сессии."""
    if plan.mode == "retry_cancelled":
        state.append_user_message(
            plan.user_prompt,
            allow_antigravity=plan.allow_antigravity,
        )
    state.append_assistant_reply(
        response,
        response_stats,
        replace_last=(plan.mode == "retry_replace"),
    )
    return _TurnEffect(persist=True)


def _execute_chat_turn(
    prompt: str,
    retrying: bool,
    state: SessionState,
    *,
    allow_antigravity: bool = False,
) -> None:
    """Выполнить ход диалога с Ollama и сохранить результат."""
    plan = _plan_chat_turn(
        prompt,
        retrying=retrying,
        state=state,
        allow_antigravity=allow_antigravity,
    )
    if plan is None:
        console.print("[dim]Нет вопроса для повторного ответа.[/dim]")
        return

    def _finish_failure(
        reason: Literal["interrupt", "error", "failed_stats", "empty"],
        error_text: str = "",
    ) -> None:
        effect = _apply_turn_failure(plan, state, reason=reason, error_text=error_text)
        if effect.persist:
            _persist_session_chat(state)
        for notice in effect.notices:
            console.print(notice)

    try:
        wait_for_model_ready(state.model)
        response, response_stats, interrupted = generate_answer(
            state.model,
            plan.request_messages,
            state.think_mode,
            allow_antigravity=plan.allow_antigravity,
        )
    except KeyboardInterrupt:
        interrupted = True
        response, response_stats = "", None
    except Exception as error:
        _finish_failure(
            "error",
            f"{type(error).__name__}: {escape_markup(str(error))}",
        )
        return

    if interrupted:
        _finish_failure("interrupt")
        return

    if isinstance(response_stats, dict) and response_stats.get("failed"):
        _finish_failure("failed_stats")
        return

    if not str(response or "").strip():
        _finish_failure("empty")
        return

    effect = _apply_turn_success(plan, state, response, response_stats)
    if effect.persist:
        _persist_session_chat(state)

    if state.stats_enabled and state.last_stats:
        print_stats(state.last_stats)

    if "```" in response and any(kw in response for kw in ("```python", "```py", "def ", "import ")):
        console.print("[dim]💡 Протестировать код в отдельном окне: [cyan]/testpy[/cyan][/dim]")


def _run_interactive_chat(model: str) -> int:
    """Запустить основной интерактивный цикл чата с выбранной моделью."""
    start_background_preload(model)

    system_prompt, messages, chat_loaded_ok = load_current_chat_with_status()
    ACTIVE_SESSION_DATA["messages"] = messages
    ACTIVE_SESSION_DATA["system_prompt"] = system_prompt
    migrated_facts = migrate_explicit_memory(messages) if chat_loaded_ok else 0

    last_response = next(
        (
            item["content"]
            for item in reversed(messages)
            if item["role"] == "assistant"
        ),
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
    print_header(state.model)
    if not state.chat_loaded_ok:
        console.print(
            "[yellow]⚠ Не удалось прочитать сохранённый чат с диска; "
            "автосохранение в current-chat.json отключено на эту сессию "
            "(используй /save для ручного экспорта).[/yellow]"
        )
    restored_turns = sum(item["role"] == "user" for item in state.messages)
    if restored_turns:
        console.print(
            f"[dim]Память восстановлена: {restored_turns} "
            "сообщений пользователя.[/dim]"
        )
    if migrated_facts:
        console.print(
            f"[dim]В постоянную память перенесено фактов: {migrated_facts}.[/dim]"
        )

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

            command_line = prompt.split(maxsplit=1)
            command = command_line[0].lower()
            argument = command_line[1].strip() if len(command_line) > 1 else ""

            try:
                if prompt.lower() in EXIT_COMMANDS:
                    return 0

                if looks_like_launch_command(prompt):
                    console.print(
                        "[yellow]Это команда запуска Python. Сейчас ты внутри чата: "
                        "введи q, а затем выполни команду в CMD или PowerShell.[/yellow]"
                    )
                    continue

                if dispatch_slash_command(
                    command,
                    argument,
                    state,
                    run_agy_turn_fn=_run_agy_turn,
                    save_chat_fn=_save_chat_for_commands,
                ):
                    continue

                if _try_memory_shortcut(prompt, state):
                    continue

                if command != "/retry" and is_agy_declined_in_text(prompt):
                    _execute_chat_turn(
                        prompt,
                        retrying=False,
                        state=state,
                        allow_antigravity=False,
                    )
                    continue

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
                        _execute_chat_turn(
                            prompt,
                            retrying=False,
                            state=state,
                            allow_antigravity=False,
                        )
                    continue

                _execute_chat_turn(prompt, retrying=(command == "/retry"), state=state)
            except KeyboardInterrupt:
                console.print("\n[dim]Действие прервано. Для выхода введи q или /exit.[/dim]")
                continue
    finally:
        shutdown()


def main() -> None:
    """Точка входа CLI-приложения W1x."""
    config.ensure_data_dirs()
    raw_args = sys.argv[1:]
    parsed = parse_cli_args(raw_args)
    setup_logging(debug=parsed.debug)

    configure_utf8_console()
    register_console_ctrl_handler()
    set_undo_persist_callback(lambda sp, msgs: save_current_chat(sp, msgs))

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
            models_mod.LAST_LIST_ERROR is not None
            or GLOBAL_PULL_MANAGER.has_session_errors()
        ):
            raise SystemExit(1)
        return

    _run_interactive_chat(model)

"""CLI argument parsing and one-shot command execution for W1x."""
from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from rich.markup import escape as escape_markup

from ..config import APP_VERSION
from ..core import models as models_mod
from ..core.engine import generate_answer
from ..core.models import (
    get_last_model,
    installed_models,
    resolve_installed_model,
    unload_all_models_with_status,
    wait_for_model_ready,
)
from ..core.prompts_text import DEFAULT_SYSTEM_PROMPT
from ..core.pull_manager import GLOBAL_PULL_MANAGER
from ..types import ChatMessage
from .catalog_ui import first_time_setup_wizard
from .models_ui import interactive_config_menu
from .presenter import TerminalEnginePresenter, render_model_list_error
from .pull_ui import run_cli_pull
from .terminal import console, run_with_spinner, show_terminal_emoji_hint

_PULL_SUBCOMMANDS = frozenset({"pull", "download", "--pull", "скачать"})
_PULL_QUESTION_HINT_RE = re.compile(
    r"(?:^|\s)(?:request|git|репозитор\w*|запрос\w*|how|как|what|что|menu)(?=\s|[?!.,]|$)"
)


def print_cli_help() -> None:
    """Print concise command-line usage help."""
    console.print(
        f"[bold]w1x[/bold] v{APP_VERSION} — CLI-ассистент для Ollama\n\n"
        "Использование:\n"
        "  w1x                       Запустить интерактивный чат\n"
        "  w1x [флаги] <вопрос>      Задать одиночный вопрос\n"
        "  w1x pull [модели...]      Скачать модели в очереди\n"
        "  w1x --config (-c)         Открыть меню настроек\n"
        "  w1x --unload (-q)         Выгрузить все модели из VRAM\n\n"
        "Флаги:\n"
        "  -m, --model <имя>         Выбрать установленную модель\n"
        "  -v, --version             Показать версию\n"
        "  --debug                   Включить подробный вывод отладки\n"
        "  -h, --help                Показать эту справку"
    )


@dataclass(frozen=True, slots=True)
class ParsedCliArgs:
    """Result of single-pass CLI argument parsing."""

    action: Literal["interactive", "help", "version", "unload", "config", "pull", "oneshot", "error"]
    debug: bool = False
    requested_model: str | None = None
    question_parts: tuple[str, ...] = ()
    pull_models: tuple[str, ...] = ()
    error_message: str = ""
    exit_code: int = 0


def _error_args(message: str, *, debug: bool = False, exit_code: int = 2) -> ParsedCliArgs:
    return ParsedCliArgs(
        action="error",
        debug=debug,
        error_message=message,
        exit_code=exit_code,
    )


def _parse_pull_subcommand(
    tail: Sequence[str], *, debug: bool
) -> ParsedCliArgs | None:
    tail_text = " ".join(tail).lower()
    if _PULL_QUESTION_HINT_RE.search(tail_text):
        return None
    pull_models_clean: list[str] = []
    pull_debug = debug
    for item in tail:
        if item in ("-h", "--help"):
            return ParsedCliArgs(action="help", debug=pull_debug)
        if item == "--debug":
            pull_debug = True
            continue
        if item.startswith("-"):
            return _error_args(
                f"[red]Неизвестный флаг для pull: {escape_markup(item)}. "
                "Используйте --help для справки.[/red]",
                debug=pull_debug,
            )
        pull_models_clean.append(item)
    return ParsedCliArgs(action="pull", debug=pull_debug, pull_models=tuple(pull_models_clean))


def _finalize_parsed_args(
    *,
    debug: bool,
    requested_model: str | None,
    question_parts: Sequence[str],
    want_unload: bool,
    want_config: bool,
) -> ParsedCliArgs:
    if want_unload and want_config:
        return _error_args(
            "[red]Ошибка: флаги --unload и --config нельзя использовать одновременно.[/red]",
            debug=debug,
        )
    if (want_unload or want_config) and (question_parts or requested_model is not None):
        return _error_args(
            "[red]Ошибка: флаги --config и --unload нельзя сочетать с запросом или --model.[/red]",
            debug=debug,
        )
    if want_unload:
        return ParsedCliArgs(action="unload", debug=debug)
    if want_config:
        return ParsedCliArgs(action="config", debug=debug)
    if not question_parts and requested_model is None:
        return ParsedCliArgs(action="interactive", debug=debug)
    return ParsedCliArgs(
        action="oneshot",
        debug=debug,
        requested_model=requested_model,
        question_parts=tuple(question_parts),
    )


def _parse_model_option(
    raw_args: Sequence[str],
    index: int,
    *,
    debug: bool,
) -> tuple[str | None, int, ParsedCliArgs | None]:
    arg = raw_args[index]
    if arg in ("-m", "--model"):
        if index + 1 >= len(raw_args):
            return None, index, _error_args("[red]Ошибка: для флага -m/--model не указано имя модели.[/red]", debug=debug)
        model_name = raw_args[index + 1].strip()
        if not model_name or model_name.startswith("-"):
            return None, index, _error_args("[red]Ошибка: для флага -m/--model не указано имя модели.[/red]", debug=debug)
        return model_name, index + 2, None
    model_name = arg.split("=", 1)[1].strip()
    if not model_name:
        return None, index, _error_args("[red]Ошибка: для флага --model не указано имя модели.[/red]", debug=debug)
    return model_name, index + 1, None


def _is_trailing_subcommand(
    arg_lower: str,
    names: tuple[str, ...],
    requested_model: str | None,
    index: int,
    total: int,
) -> bool:
    return arg_lower in names and requested_model is None and index == total - 1


@dataclass(slots=True)
class _CliParseState:
    debug: bool = False
    requested_model: str | None = None
    question_parts: list[str] = field(default_factory=list)
    want_unload: bool = False
    want_config: bool = False


def _handle_flag_token(
    raw_args: Sequence[str],
    index: int,
    state: _CliParseState,
) -> tuple[int, ParsedCliArgs | None]:
    arg = raw_args[index]
    arg_lower = arg.lower()
    if arg in ("-m", "--model") or arg_lower.startswith("--model="):
        state.requested_model, next_idx, err = _parse_model_option(raw_args, index, debug=state.debug)
        return next_idx, err
    if arg in ("-h", "--help"):
        return index + 1, ParsedCliArgs(action="help", debug=state.debug)
    if arg in ("-v", "--version"):
        return index + 1, ParsedCliArgs(action="version", debug=state.debug)
    if arg == "--debug":
        state.debug = True
        return index + 1, None
    if arg_lower in ("-q", "--unload") or _is_trailing_subcommand(
        arg_lower, ("unload", "/unload"), state.requested_model, index, len(raw_args)
    ):
        state.want_unload = True
        return index + 1, None
    if arg_lower in ("-c", "--config") or _is_trailing_subcommand(
        arg_lower, ("config", "/config", "/settings"), state.requested_model, index, len(raw_args)
    ):
        state.want_config = True
        return index + 1, None
    return index, None


def parse_cli_args(raw_args: Sequence[str]) -> ParsedCliArgs:
    """Parse CLI flags and positional arguments in a single pass."""
    if not raw_args:
        return ParsedCliArgs(action="interactive")

    state = _CliParseState()
    i = 0
    while i < len(raw_args):
        arg = raw_args[i]
        arg_lower = arg.lower()
        if state.question_parts:
            state.question_parts.append(arg)
            i += 1
            continue
        if arg == "--":
            state.question_parts.extend(raw_args[i + 1 :])
            break
        next_idx, terminal = _handle_flag_token(raw_args, i, state)
        if terminal is not None:
            return terminal
        if next_idx != i:
            i = next_idx
            continue
        if (
            arg_lower in _PULL_SUBCOMMANDS
            and state.requested_model is None
            and not state.want_unload
            and not state.want_config
        ):
            parsed_pull = _parse_pull_subcommand(raw_args[i + 1 :], debug=state.debug)
            if parsed_pull is not None:
                return parsed_pull
            state.question_parts.append(arg)
        elif arg.startswith("-") and not re.match(r"^-\d", arg):
            return _error_args(
                f"[red]Неизвестный флаг: {escape_markup(arg)}. Используйте --help для справки.[/red]",
                debug=state.debug,
            )
        else:
            state.question_parts.append(arg)
        i += 1

    return _finalize_parsed_args(
        debug=state.debug,
        requested_model=state.requested_model,
        question_parts=state.question_parts,
        want_unload=state.want_unload,
        want_config=state.want_config,
    )


@dataclass(frozen=True, slots=True)
class CliDeps:
    """Explicit dependencies for CLI handlers (None resolves to module defaults)."""

    installed_models_fn: Callable[..., list[str]] | None = None
    wait_for_model_ready_fn: Callable[[str], Any] | None = None
    generate_answer_fn: Callable[..., Any] | None = None
    run_interactive_fn: Callable[[str], int] | None = None
    first_time_setup_wizard_fn: Callable[..., Any] | None = None
    interactive_config_menu_fn: Callable[..., Any] | None = None
    pull_manager: Any | None = None
    run_cli_pull_fn: Callable[[list[str]], bool] | None = None


@dataclass(frozen=True, slots=True)
class _ResolvedCliDeps:
    installed_models_fn: Callable[..., list[str]]
    explicit_installed_fn: bool
    wait_for_model_ready_fn: Callable[[str], Any]
    generate_answer_fn: Callable[..., Any]
    run_interactive_fn: Callable[[str], int] | None
    wizard_fn: Callable[..., Any]
    config_menu_fn: Callable[..., Any]
    pull_manager: Any
    run_cli_pull_fn: Callable[[list[str]], bool] | None


def _default_installed_models() -> list[str]:
    return installed_models(on_error=render_model_list_error)


def _default_wait_for_model_ready(name: str) -> None:
    wait_for_model_ready(name, spinner_fn=run_with_spinner)


def _default_generate_answer(*args: Any, **kwargs: Any) -> Any:
    return generate_answer(*args, presenter=TerminalEnginePresenter(), **kwargs)


def _resolve_cli_deps(
    *,
    deps: CliDeps | None = None,
    installed_models_fn: Callable[..., list[str]] | None,
    wait_for_model_ready_fn: Callable[[str], Any] | None,
    generate_answer_fn: Callable[..., Any] | None,
    run_interactive_fn: Callable[[str], int] | None,
    first_time_setup_wizard_fn: Callable[..., Any] | None,
    interactive_config_menu_fn: Callable[..., Any] | None,
    pull_manager: Any | None,
) -> _ResolvedCliDeps:
    base = deps or CliDeps()
    eff_installed = installed_models_fn if installed_models_fn is not None else base.installed_models_fn
    eff_wait = wait_for_model_ready_fn if wait_for_model_ready_fn is not None else base.wait_for_model_ready_fn
    eff_gen = generate_answer_fn if generate_answer_fn is not None else base.generate_answer_fn
    eff_interactive = run_interactive_fn if run_interactive_fn is not None else base.run_interactive_fn
    eff_wizard = first_time_setup_wizard_fn if first_time_setup_wizard_fn is not None else base.first_time_setup_wizard_fn
    eff_cfg_menu = interactive_config_menu_fn if interactive_config_menu_fn is not None else base.interactive_config_menu_fn
    eff_pull = pull_manager if pull_manager is not None else base.pull_manager
    return _ResolvedCliDeps(
        installed_models_fn=eff_installed or _default_installed_models,
        explicit_installed_fn=eff_installed is not None,
        wait_for_model_ready_fn=eff_wait or _default_wait_for_model_ready,
        generate_answer_fn=eff_gen or _default_generate_answer,
        run_interactive_fn=eff_interactive,
        wizard_fn=eff_wizard if eff_wizard is not None else first_time_setup_wizard,
        config_menu_fn=eff_cfg_menu if eff_cfg_menu is not None else interactive_config_menu,
        pull_manager=eff_pull if eff_pull is not None else GLOBAL_PULL_MANAGER,
        run_cli_pull_fn=base.run_cli_pull_fn,
    )


def _fetch_models(deps: _ResolvedCliDeps) -> tuple[list[str], Exception | None]:
    if not deps.explicit_installed_fn:
        return models_mod.get_installed_models_with_status(on_error=render_model_list_error)
    return deps.installed_models_fn(), None


def _run_unload_action() -> int:
    unloaded, err = unload_all_models_with_status()
    if err is not None:
        console.print(f"[red]Не удалось связаться с Ollama для выгрузки VRAM: {escape_markup(str(err))}[/red]")
        return 1
    msg = escape_markup(", ".join(unloaded)) if unloaded else "нет активных моделей"
    console.print(f"[green]✓ Все модели выгружены из VRAM ({msg}).[/green]")
    return 0


def _run_pull_action(pull_models: Sequence[str], deps: _ResolvedCliDeps) -> int:
    if not pull_models:
        models, list_err = _fetch_models(deps)
        if not models:
            if list_err is not None:
                return 1
            return 0 if deps.wizard_fn() else 1
        from .catalog_ui import interactive_model_catalog, wait_for_download_queue

        selected = interactive_model_catalog(pull_manager=deps.pull_manager)
        if wait_for_download_queue(pull_manager=deps.pull_manager) is False:
            return 1
        if selected:
            snap = deps.pull_manager.get_task_snapshot(selected)
            if snap is not None and snap["status"] == "error":
                return 1
        return 0
    pull_list = list(pull_models)
    if deps.run_cli_pull_fn is not None:
        return 0 if deps.run_cli_pull_fn(pull_list) else 1
    try:
        return 0 if run_cli_pull(deps.pull_manager, pull_list, console_obj=console) else 1
    except KeyboardInterrupt:
        return 130


def _resolve_target_model(requested_model: str | None, deps: _ResolvedCliDeps) -> str | None:
    models, list_err = _fetch_models(deps)
    if not models:
        if list_err is not None:
            return None
        console.print("[yellow]W1x: первый запуск. Выберите стартовую модель для загрузки:[/yellow]")
        if not deps.wizard_fn():
            return None
        models, _ = _fetch_models(deps)
        if not models:
            return None

    if requested_model is None:
        chosen_last = get_last_model(models)
        return chosen_last if chosen_last is not None else models[0]

    resolved_model = resolve_installed_model(requested_model, models)
    if resolved_model is None:
        console.print(
            f"[red]Ошибка: модель '{escape_markup(requested_model)}' не установлена в Ollama.[/red]\n"
            "[dim]Установите её через `w1x pull <модель>` или проверьте список в `w1x --config`.[/dim]"
        )
        return None
    return resolved_model


def _execute_oneshot_query(
    target_model: str,
    question_parts: Sequence[str],
    deps: _ResolvedCliDeps,
) -> int:
    question = " ".join(question_parts).strip() or "Привет!"
    messages: list[ChatMessage] = [
        {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    try:
        deps.wait_for_model_ready_fn(target_model)
        response, response_stats, interrupted = deps.generate_answer_fn(
            target_model,
            messages,
            think_mode=False,
            allow_antigravity=False,
        )
        if interrupted:
            console.print("\n[yellow]Прервано пользователем.[/yellow]")
            return 130
        if isinstance(response_stats, dict) and response_stats.get("failed"):
            console.print("[red]Ошибка: генерация не завершилась корректным ответом.[/red]")
            return 1
        if isinstance(response_stats, dict) and response_stats.get("truncated"):
            console.print("[red]Ошибка: ответ модели обрезан по лимиту длины.[/red]")
            return 1
        if not str(response or "").strip():
            console.print("[red]Ошибка: модель не вернула ответ.[/red]")
            return 1
        return 0
    except KeyboardInterrupt:
        console.print("\n[yellow]Прервано пользователем.[/yellow]")
        return 130
    except Exception as error:
        console.print(f"[red]Ошибка: {escape_markup(str(error))}[/red]")
        return 1


def _dispatch_immediate_cli_action(parsed: ParsedCliArgs) -> int | None:
    if parsed.action == "error":
        console.print(parsed.error_message)
        return parsed.exit_code
    if parsed.action in ("help", "interactive"):
        print_cli_help()
        return 0
    if parsed.action == "version":
        console.print(f"w1x {APP_VERSION}")
        return 0
    if parsed.action == "unload":
        return _run_unload_action()
    return None


def run_cli_oneshot(
    cli_args: list[str],
    *,
    installed_models_fn: Callable[..., list[str]] | None = None,
    wait_for_model_ready_fn: Callable[[str], Any] | None = None,
    generate_answer_fn: Callable[..., Any] | None = None,
    run_interactive_fn: Callable[[str], int] | None = None,
    first_time_setup_wizard_fn: Callable[..., Any] | None = None,
    interactive_config_menu_fn: Callable[..., Any] | None = None,
    pull_manager: Any | None = None,
    parsed_args: ParsedCliArgs | None = None,
    deps: CliDeps | None = None,
) -> int:
    """Handle one-shot CLI arguments without entering the interactive loop."""
    if not cli_args and parsed_args is None:
        print_cli_help()
        return 0
    parsed = parsed_args if parsed_args is not None else parse_cli_args(cli_args)
    immediate = _dispatch_immediate_cli_action(parsed)
    if immediate is not None:
        return immediate

    resolved_deps = _resolve_cli_deps(
        deps=deps,
        installed_models_fn=installed_models_fn,
        wait_for_model_ready_fn=wait_for_model_ready_fn,
        generate_answer_fn=generate_answer_fn,
        run_interactive_fn=run_interactive_fn,
        first_time_setup_wizard_fn=first_time_setup_wizard_fn,
        interactive_config_menu_fn=interactive_config_menu_fn,
        pull_manager=pull_manager,
    )
    if parsed.action == "config":
        resolved_deps.config_menu_fn()
        return 0
    if parsed.action == "pull":
        return _run_pull_action(parsed.pull_models, resolved_deps)

    target_model = _resolve_target_model(parsed.requested_model, resolved_deps)
    if target_model is None:
        return 1
    if not parsed.question_parts and parsed.requested_model is not None:
        show_terminal_emoji_hint()
        if resolved_deps.run_interactive_fn is None:
            raise RuntimeError("run_interactive_fn не передан для запуска интерактивного чата.")
        return int(resolved_deps.run_interactive_fn(target_model))
    return _execute_oneshot_query(target_model, parsed.question_parts, resolved_deps)

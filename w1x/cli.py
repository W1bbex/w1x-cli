"""Обработка аргументов командной строки и одиночных (oneshot) запросов W1x."""
import inspect
import re
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from rich.markup import escape as escape_markup

from . import models as models_mod
from .catalog_ui import first_time_setup_wizard
from .config import APP_VERSION
from .engine import generate_answer
from .models import (
    get_last_model,
    installed_models,
    resolve_installed_model,
    unload_all_models,
    unload_all_models_with_status,
    wait_for_model_ready,
)
from .models_ui import interactive_config_menu
from .prompts_text import DEFAULT_SYSTEM_PROMPT
from .pull_manager import GLOBAL_PULL_MANAGER
from .terminal import console, show_terminal_emoji_hint
from .types import ChatMessage


def print_cli_help() -> None:
    """Вывести краткую справку командной строки."""
    console.print(
        f"[bold]w1x[/bold] v{APP_VERSION} — CLI-ассистент для Ollama\n\n"
        "Использование:\n"
        "  w1x                       Запустить интерактивный чат\n"
        "  w1x [флаги] <вопрос>      Задать одиночный вопрос\n"
        "  w1x pull [модели...]      Скачать модели в очереди\n"
        "  w1x --config              Открыть меню настроек\n"
        "  w1x --unload              Выгрузить все модели из VRAM\n\n"
        "Флаги:\n"
        "  -m, --model <имя>         Выбрать установленную модель\n"
        "  -v, --version             Показать версию\n"
        "  --debug                   Включить подробный вывод отладки\n"
        "  -h, --help                Показать эту справку"
    )


@dataclass
class ParsedCliArgs:
    """Результат единого разбора аргументов командной строки W1x."""

    action: Literal["interactive", "help", "version", "unload", "config", "pull", "oneshot", "error"]
    debug: bool = False
    requested_model: str | None = None
    question_parts: list[str] = field(default_factory=list)
    pull_models: list[str] = field(default_factory=list)
    error_message: str = ""
    exit_code: int = 0


def parse_cli_args(raw_args: Sequence[str]) -> ParsedCliArgs:
    """Разобрать флаги и позиционные аргументы CLI за один проход."""
    if not raw_args:
        return ParsedCliArgs(action="interactive")

    debug = False
    requested_model: str | None = None
    question_parts: list[str] = []
    want_unload = False
    want_config = False
    i = 0
    while i < len(raw_args):
        arg = raw_args[i]
        arg_lower = arg.lower()
        if arg == "--" and not question_parts:
            question_parts.extend(raw_args[i + 1 :])
            break
        if arg in ("-m", "--model") and not question_parts:
            if i + 1 >= len(raw_args):
                return ParsedCliArgs(
                    action="error",
                    debug=debug,
                    error_message="[red]Ошибка: для флага -m/--model не указано имя модели.[/red]",
                    exit_code=2,
                )
            requested_model = raw_args[i + 1].strip()
            if not requested_model or requested_model.startswith("-"):
                return ParsedCliArgs(
                    action="error",
                    debug=debug,
                    error_message="[red]Ошибка: для флага -m/--model не указано имя модели.[/red]",
                    exit_code=2,
                )
            i += 2
        elif arg_lower.startswith("--model=") and not question_parts:
            requested_model = arg.split("=", 1)[1].strip()
            if not requested_model:
                return ParsedCliArgs(
                    action="error",
                    debug=debug,
                    error_message="[red]Ошибка: для флага --model не указано имя модели.[/red]",
                    exit_code=2,
                )
            i += 1
        elif arg in ("-h", "--help") and not question_parts:
            return ParsedCliArgs(action="help", debug=debug)
        elif arg in ("-v", "--version") and not question_parts:
            return ParsedCliArgs(action="version", debug=debug)
        elif arg == "--debug" and not question_parts:
            debug = True
            i += 1
        elif arg_lower in ("-q", "--unload") and not question_parts:
            want_unload = True
            i += 1
        elif arg_lower in ("-c", "--config") and not question_parts:
            want_config = True
            i += 1
        elif (
            arg_lower in ("pull", "download", "--pull", "скачать")
            and not question_parts
            and requested_model is None
            and not want_unload
            and not want_config
        ):
            tail = list(raw_args[i + 1 :])
            tail_text = " ".join(tail).lower()
            is_question_pull = bool(
                re.search(
                    r"(?:^|\s)(?:request|git|репозитор\w*|запрос\w*|how|как|what|что|menu)(?=\s|[?!.,]|$)",
                    tail_text,
                )
            )
            if not is_question_pull:
                pull_models_clean: list[str] = []
                pull_debug = debug
                for item in tail:
                    if item in ("-h", "--help"):
                        return ParsedCliArgs(action="help", debug=pull_debug)
                    if item == "--debug":
                        pull_debug = True
                        continue
                    if item.startswith("-"):
                        return ParsedCliArgs(
                            action="error",
                            debug=pull_debug,
                            error_message=(
                                f"[red]Неизвестный флаг для pull: {escape_markup(item)}. "
                                "Используйте --help для справки.[/red]"
                            ),
                            exit_code=2,
                        )
                    pull_models_clean.append(item)
                return ParsedCliArgs(action="pull", debug=pull_debug, pull_models=pull_models_clean)
            question_parts.append(arg)
            i += 1
        elif (
            arg_lower in ("unload", "/unload")
            and not question_parts
            and requested_model is None
            and i == len(raw_args) - 1
        ):
            want_unload = True
            i += 1
        elif (
            arg_lower in ("config", "/config", "/settings")
            and not question_parts
            and requested_model is None
            and i == len(raw_args) - 1
        ):
            want_config = True
            i += 1
        elif arg.startswith("-") and not question_parts:
            if re.match(r"^-\d", arg):
                question_parts.append(arg)
                i += 1
            else:
                return ParsedCliArgs(
                    action="error",
                    debug=debug,
                    error_message=(
                        f"[red]Неизвестный флаг: {escape_markup(arg)}. "
                        "Используйте --help для справки.[/red]"
                    ),
                    exit_code=2,
                )
        else:
            question_parts.append(arg)
            i += 1

    if want_unload and want_config:
        return ParsedCliArgs(
            action="error",
            debug=debug,
            error_message="[red]Ошибка: флаги --unload и --config нельзя использовать одновременно.[/red]",
            exit_code=2,
        )
    if (want_unload or want_config) and (question_parts or requested_model is not None):
        return ParsedCliArgs(
            action="error",
            debug=debug,
            error_message="[red]Ошибка: флаги --config и --unload нельзя сочетать с запросом или --model.[/red]",
            exit_code=2,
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
        question_parts=question_parts,
    )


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
) -> int:
    """Обработать одиночные CLI-аргументы и флаги без входа в интерактивный цикл."""

    def _app_attr(name: str, fallback: Any) -> Any:
        app_mod = sys.modules.get("w1x.app")
        if app_mod is not None and hasattr(app_mod, name):
            return getattr(app_mod, name)
        return fallback

    _inst_fn: Callable[..., list[str]] = installed_models_fn or _app_attr("installed_models", installed_models)
    _wait_fn: Callable[[str], Any] = wait_for_model_ready_fn or _app_attr("wait_for_model_ready", wait_for_model_ready)
    _gen_fn: Callable[..., Any] = generate_answer_fn or _app_attr("generate_answer", generate_answer)
    _interactive_fn: Any = run_interactive_fn or _app_attr("_run_interactive_chat", None)
    _wizard_fn: Any = (
        first_time_setup_wizard_fn
        if first_time_setup_wizard_fn is not None
        else _app_attr("first_time_setup_wizard", first_time_setup_wizard)
    )
    _config_menu_fn: Any = (
        interactive_config_menu_fn
        if interactive_config_menu_fn is not None
        else _app_attr("interactive_config_menu", interactive_config_menu)
    )
    _pull_mgr: Any = (
        pull_manager
        if pull_manager is not None
        else _app_attr("GLOBAL_PULL_MANAGER", GLOBAL_PULL_MANAGER)
    )

    def _fetch_models() -> tuple[list[str], Exception | None]:
        if installed_models_fn is None and _inst_fn is installed_models and models_mod.installed_models is models_mod._DEFAULT_INSTALLED_MODELS:
            return models_mod.get_installed_models_with_status()
        res = _inst_fn()
        return res, (None if res else models_mod.LAST_LIST_ERROR)

    def _run_unload() -> int:
        if unload_all_models is models_mod._DEFAULT_UNLOAD_ALL_MODELS:
            unloaded, err = unload_all_models_with_status()
        else:
            unloaded, err = unload_all_models(), None
        if err is not None:
            console.print(f"[red]Не удалось связаться с Ollama для выгрузки VRAM: {escape_markup(str(err))}[/red]")
            return 1
        msg = escape_markup(", ".join(unloaded)) if unloaded else "нет активных моделей"
        console.print(f"[green]✓ Все модели выгружены из VRAM ({msg}).[/green]")
        return 0

    if not cli_args and parsed_args is None:
        print_cli_help()
        return 0

    parsed = parsed_args if parsed_args is not None else parse_cli_args(cli_args)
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
        return _run_unload()
    if parsed.action == "config":
        _config_menu_fn()
        return 0
    if parsed.action == "pull":
        if not parsed.pull_models:
            models, list_err = _fetch_models()
            if not models:
                if list_err is not None:
                    return 1
                downloaded = _wizard_fn()
                return 0 if downloaded else 1
            from .catalog_ui import interactive_model_catalog, wait_for_download_queue
            selected = interactive_model_catalog()
            queue_ok = wait_for_download_queue()
            if queue_ok is False:
                return 1
            if selected:
                snap = _pull_mgr.get_task_snapshot(selected)
                if snap is not None and snap["status"] == "error":
                    return 1
            return 0
        success = _pull_mgr.run_cli_pull(parsed.pull_models)
        return 0 if success else 1

    requested_model = parsed.requested_model
    question_parts = parsed.question_parts

    models, list_err = _fetch_models()
    if not models:
        if list_err is not None:
            return 1
        console.print("[yellow]W1x: первый запуск. Выберите стартовую модель для загрузки:[/yellow]")
        downloaded = _wizard_fn()
        if not downloaded:
            return 1
        models, _ = _fetch_models()
        if not models:
            return 1

    if requested_model is not None:
        resolved_model = resolve_installed_model(requested_model, models)
        if resolved_model is None:
            console.print(
                f"[red]Ошибка: модель '{escape_markup(requested_model)}' не установлена в Ollama.[/red]\n"
                "[dim]Установите её через `w1x pull <модель>` или проверьте список в `w1x --config`.[/dim]"
            )
            return 1
        target_model = resolved_model
    else:
        chosen_last = get_last_model(models)
        target_model = chosen_last if chosen_last is not None else models[0]

    if not question_parts and requested_model is not None:
        show_terminal_emoji_hint()
        if _interactive_fn is not None:
            return int(_interactive_fn(target_model))
        from .app import _run_interactive_chat
        return _run_interactive_chat(target_model)

    question = " ".join(question_parts).strip() or "Привет!"
    messages: list[ChatMessage] = [
        {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    try:
        _wait_fn(target_model)
        gen_kwargs: dict[str, Any] = {"think_mode": False}
        try:
            sig = inspect.signature(_gen_fn)
            if "allow_antigravity" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD
                for p in sig.parameters.values()
            ):
                gen_kwargs["allow_antigravity"] = False
        except (TypeError, ValueError):
            pass
        response, response_stats, interrupted = _gen_fn(target_model, messages, **gen_kwargs)
        if interrupted:
            console.print("\n[yellow]Прервано пользователем.[/yellow]")
            return 130
        if not str(response or "").strip():
            console.print("[red]Ошибка: модель не вернула ответ.[/red]")
            return 1
        if isinstance(response_stats, dict) and response_stats.get("failed"):
            console.print("[red]Ошибка: генерация не завершилась корректным ответом.[/red]")
            return 1
        if isinstance(response_stats, dict) and response_stats.get("truncated"):
            console.print("[red]Ошибка: ответ модели обрезан по лимиту длины.[/red]")
            return 1
        return 0
    except KeyboardInterrupt:
        console.print("\n[yellow]Прервано пользователем.[/yellow]")
        return 130
    except Exception as error:
        console.print(f"[red]Ошибка: {escape_markup(str(error))}[/red]")
        return 1

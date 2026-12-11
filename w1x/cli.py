"""Обработка аргументов командной строки и одиночных (oneshot) запросов W1x."""
import re
import sys
from collections.abc import Callable
from typing import Any

from rich.markup import escape as escape_markup

from . import models as models_mod
from .catalog_ui import first_time_setup_wizard
from .config import APP_VERSION
from .engine import generate_answer
from .models import (
    get_last_model,
    installed_models,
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


def run_cli_oneshot(
    cli_args: list[str],
    *,
    installed_models_fn: Callable[..., list[str]] | None = None,
    wait_for_model_ready_fn: Callable[[str], Any] | None = None,
    generate_answer_fn: Callable[..., Any] | None = None,
    run_interactive_fn: Callable[[str], int] | None = None,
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
    _wizard_fn: Any = _app_attr("first_time_setup_wizard", first_time_setup_wizard)
    _config_menu_fn: Any = _app_attr("interactive_config_menu", interactive_config_menu)
    _pull_mgr: Any = _app_attr("GLOBAL_PULL_MANAGER", GLOBAL_PULL_MANAGER)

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

    if not cli_args:
        print_cli_help()
        return 0

    first_arg = cli_args[0].lower()
    is_pull_cmd = first_arg in ("pull", "download", "--pull", "скачать")
    tail_args_text = " ".join(cli_args[1:]).lower()
    is_question_pull = is_pull_cmd and bool(
        re.search(
            r"(?:^|\s)(?:request|git|репозитор\w*|запрос\w*|how|как|what|что|menu)(?=\s|[?!.,]|$)",
            tail_args_text,
        )
    )
    if is_pull_cmd and not is_question_pull:
        models_to_pull = cli_args[1:]
        if not models_to_pull:
            models, list_err = _fetch_models()
            if not models:
                if list_err is not None:
                    return 1
                _wizard_fn()
            else:
                from .catalog_ui import interactive_model_catalog, wait_for_download_queue
                interactive_model_catalog()
                wait_for_download_queue()
            return 0
        success = _pull_mgr.run_cli_pull(models_to_pull)
        return 0 if success else 1

    requested_model: str | None = None
    question_parts: list[str] = []
    want_unload = False
    want_config = False
    i = 0
    while i < len(cli_args):
        arg = cli_args[i]
        arg_lower = arg.lower()
        if arg == "--" and not question_parts:
            question_parts.extend(cli_args[i + 1 :])
            break
        if arg in ("-m", "--model") and not question_parts:
            if i + 1 >= len(cli_args):
                console.print("[red]Ошибка: для флага -m/--model не указано имя модели.[/red]")
                return 2
            requested_model = cli_args[i + 1].strip()
            if not requested_model:
                console.print("[red]Ошибка: для флага -m/--model не указано имя модели.[/red]")
                return 2
            i += 2
        elif arg_lower.startswith("--model=") and not question_parts:
            requested_model = arg.split("=", 1)[1].strip()
            if not requested_model:
                console.print("[red]Ошибка: для флага --model не указано имя модели.[/red]")
                return 2
            i += 1
        elif arg in ("-h", "--help") and not question_parts:
            print_cli_help()
            return 0
        elif arg in ("-v", "--version") and not question_parts:
            console.print(f"w1x {APP_VERSION}")
            return 0
        elif arg == "--debug" and not question_parts:
            i += 1
        elif arg_lower in ("-q", "--unload") and not question_parts:
            want_unload = True
            i += 1
        elif arg_lower in ("-c", "--config") and not question_parts:
            want_config = True
            i += 1
        elif (
            arg_lower in ("unload", "/unload")
            and not question_parts
            and requested_model is None
            and i == len(cli_args) - 1
        ):
            want_unload = True
            i += 1
        elif (
            arg_lower in ("config", "/config", "/settings")
            and not question_parts
            and requested_model is None
            and i == len(cli_args) - 1
        ):
            want_config = True
            i += 1
        elif arg.startswith("-") and not question_parts:
            if re.match(r"^-\d", arg):
                question_parts.append(arg)
                i += 1
            else:
                console.print(f"[red]Неизвестный флаг: {escape_markup(arg)}. Используйте --help для справки.[/red]")
                return 2
        else:
            question_parts.append(arg)
            i += 1

    if want_unload and want_config:
        console.print("[red]Ошибка: флаги --unload и --config нельзя использовать одновременно.[/red]")
        return 2
    if (want_unload or want_config) and (question_parts or requested_model is not None):
        console.print("[red]Ошибка: флаги --config и --unload нельзя сочетать с запросом или --model.[/red]")
        return 2
    if want_unload:
        return _run_unload()
    if want_config:
        _config_menu_fn()
        return 0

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
        if requested_model not in models:
            console.print(
                f"[red]Ошибка: модель '{escape_markup(requested_model)}' не установлена в Ollama.[/red]\n"
                "[dim]Установите её через `w1x pull <модель>` или проверьте список в `w1x --config`.[/dim]"
            )
            return 1
        target_model = requested_model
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
        response, _, interrupted = _gen_fn(target_model, messages, think_mode=False)
        if interrupted:
            console.print("\n[yellow]Прервано пользователем.[/yellow]")
            return 130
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

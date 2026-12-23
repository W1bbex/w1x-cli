"""Rich terminal rendering helpers for session status, banners, help, and persistence notices."""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from rich.markup import escape as escape_markup
from rich.panel import Panel

from ..config import APP_VERSION
from ..tools.workspace import get_file_workspace
from ..types import ChatMessage, SessionTotals
from .terminal import console as _default_console


def print_persist_warnings(
    saved: bool,
    conflict_path: Path | None,
    *,
    console: Any | None = None,
) -> None:
    """Render conflict or failure warnings after attempting to persist the active chat."""
    target_console = console if console is not None else _default_console
    if conflict_path is not None:
        target_console.print(
            "[yellow]⚠ Обнаружена параллельная сессия: чтобы не затереть общий current-chat.json, "
            f"история этого окна сохраняется в {escape_markup(conflict_path.name)}.[/yellow]"
        )
    if not saved:
        target_console.print(
            "[yellow]⚠ Не удалось сохранить изменения диалога в файл сессии.[/yellow]"
        )


def print_status(
    model: str,
    think_mode: bool | str,
    stats_enabled: bool,
    messages: Sequence[ChatMessage],
    totals: SessionTotals | None = None,
    *,
    console: Any | None = None,
) -> None:
    """Print the current session and model status panel."""
    target_console = console if console is not None else _default_console
    think_text = "выключен" if not think_mode else str(think_mode)
    turns = sum(message["role"] == "user" for message in messages)
    workspace_root = get_file_workspace()
    lines = [
        f"Модель: [bold]{escape_markup(model)}[/bold]",
        "ИИ: [bold]W1x[/bold]  •  разработчик: [bold]W1bbex[/bold]",
        f"Сборка: [bold]{APP_VERSION}[/bold]",
        f"Thinking: [bold]{think_text}[/bold]",
        "Инструменты: [bold]поиск, время, калькулятор, Python, память, "
        "файлы, Antigravity[/bold]",
        f"Папка проекта: [bold]{escape_markup(str(workspace_root)) if workspace_root else 'не выбрана'}[/bold]",
        f"Статистика: [bold]{'включена' if stats_enabled else 'выключена'}[/bold]",
        f"Сообщений пользователя: [bold]{turns}[/bold]",
    ]
    if totals and totals.get("requests", 0) > 0:
        reqs = totals.get("requests", 0)
        tot_tok = totals.get("total_tokens", 0)
        prompt_tok = totals.get("prompt_tokens", 0)
        out_tok = totals.get("output_tokens", 0)
        lines.append(
            f"Токенов за сессию: [bold]{tot_tok:,}[/bold] ([dim]вход: {prompt_tok:,}, выход: {out_tok:,}[/dim]) "
            f"в [bold]{reqs}[/bold] ответах"
        )
    target_console.print(
        Panel(
            "\n".join(lines),
            title="Состояние",
            border_style="cyan",
        )
    )


def print_header(model: str, *, console: Any | None = None) -> None:
    """Print the startup banner with the active model."""
    target_console = console if console is not None else _default_console
    target_console.print(
        Panel(
            f"[bold green]{escape_markup(model)}[/bold green]\n"
            f"[dim]W1x CLI  •  v{APP_VERSION}[/dim]\n"
            "[dim]Enter — отправить  •  Shift+Enter — новая строка  •  "
            "/help — команды[/dim]",
            title="W1x",
            border_style="green",
        )
    )


def print_help(*, console: Any | None = None) -> None:
    """Print keyboard shortcuts and slash command reference."""
    target_console = console if console is not None else _default_console
    target_console.print(
        """
[bold]Ввод[/bold]
Enter               отправить сообщение
Shift+Enter          новая строка
Ctrl+Enter           новая строка
Alt+Enter            запасной вариант новой строки
Ctrl+S               вернуть прошлый вопрос в строку ввода и удалить из диалога (не /memory)
Ctrl+Q               выгрузить все модели и выйти
Ctrl+Backspace       удалить слово слева
Ctrl+Delete          удалить слово справа
Ctrl+A               выделить весь текст; Delete/Backspace — очистить
Ctrl+X               вырезать выделенный текст (или весь ввод) в буфер
Ctrl+C               копировать выделение / остановить генерацию
Ctrl+V               вставить текст из буфера обмена
/ком...             серое продолжение и список; Tab/Enter — подставить

[bold]Команды[/bold]
[cyan]/model[/cyan]             сменить модель (стрелки ↑/↓ или Enter)
[cyan]/pull [модели...][/cyan]  скачать модели (алиасы: /download, /скачать)
[cyan]/unload[/cyan], [cyan]/free[/cyan]    выгрузить активные модели из VRAM
[cyan]/config[/cyan]            настройки контекста, VRAM и модели (алиасы: /settings, /настройки)
[cyan]/models[/cyan]            список установленных моделей
[cyan]/new[/cyan], [cyan]/clear[/cyan]       начать новый диалог (факты /memory сохраняются)
[cyan]/undo[/cyan]              удалить последний вопрос и ответ
[cyan]/retry[/cyan]             заново ответить на последний вопрос
[cyan]/think [on|off|low|medium|high][/cyan]  режим размышлений
[cyan]/tools[/cyan]             доступные инструменты
[cyan]/agy задача[/cyan]        передать задачу Antigravity напрямую
[cyan]/workspace путь[/cyan]    выбрать папку проекта для безопасного чтения
[cyan]/stats[/cyan]             статистика прошлого и следующих ответов
[cyan]/status[/cyan]            текущие настройки
[cyan]/system[/cyan]            показать системную инструкцию
[cyan]/system текст[/cyan]      заменить системную инструкцию
[cyan]/copy[/cyan]              скопировать последний ответ
[cyan]/testpy[/cyan]            протестировать последний Python-код в отдельном окне (локально, без песочницы)
[cyan]/save[/cyan] [имя]        сохранить диалог в Markdown
[cyan]/memory[/cyan] [all]      показать постоянную память (последние 10 или все факты)
[cyan]/forget текст[/cyan]      удалить подходящий факт из памяти
[cyan]/cls[/cyan]               очистить экран
[cyan]/help[/cyan], [cyan]/?[/cyan]          эта справка
[cyan]q[/cyan], [cyan]/exit[/cyan], [cyan]/quit[/cyan]    выгрузить модели и выйти
"""
    )

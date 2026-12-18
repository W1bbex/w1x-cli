"""Реестр и диспетчер вызова встроенных инструментов W1x."""
import json
from collections.abc import Callable, Sequence
from typing import Any

from ..memory import memory
from .antigravity import agy_cancellation_scope, ask_antigravity
from .datetime_tool import calculate_datetime
from .math_tool import calculate_expression
from .python_runner import run_python_code
from .search import search_web
from .workspace import project_files

AVAILABLE_TOOLS: dict[str, Callable[..., Any]] = {
    "search_web": search_web,
    "calculate_datetime": calculate_datetime,
    "calculate_expression": calculate_expression,
    "run_python_code": run_python_code,
    "memory": memory,
    "project_files": project_files,
    "ask_antigravity": ask_antigravity,
}
TOOL_FUNCTIONS: list[Callable[..., Any]] = list(AVAILABLE_TOOLS.values())

DIRECT_PASSTHROUGH_TOOLS = {
    "calculate_expression",
    "ask_antigravity",
}


def _tool_name_of(tool: Callable[..., Any] | str) -> str:
    if isinstance(tool, str):
        return tool
    return str(getattr(tool, "__name__", ""))


def execute_tool_call(
    call: Any,
    *,
    allow_antigravity: bool = True,
    allowed_tools: Sequence[Callable[..., Any] | str] | None = None,
    on_tool_label: Callable[[str], None] | None = None,
    spinner_fn: Callable[..., Any] | None = None,
) -> str:
    """Выполнить один tool-call модели с единой обработкой ошибок и отмены."""
    name = call.function.name
    if name == "ask_antigravity" and not allow_antigravity:
        return (
            "Инструмент ask_antigravity отключён для этого запроса: "
            "пользователь отказался передавать задачу Antigravity. "
            "Ответь самостоятельно на основе доступных данных."
        )
    if allowed_tools is not None:
        allowed_names = {_tool_name_of(tool) for tool in allowed_tools}
        if name not in allowed_names:
            return (
                f"Инструмент {name} не разрешён на этом шаге диалога. "
                "Ответь на основе уже полученных данных."
            )
    arguments = call.function.arguments or {}
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            return f"Инструмент {name} получил неправильные аргументы: {arguments}"
    if not isinstance(arguments, dict):
        return f"Инструмент {name} получил аргументы неправильного типа."
    function = AVAILABLE_TOOLS.get(name)
    if function is None:
        return f"Неизвестный инструмент: {name}"

    labels = {
        "search_web": f"Ищу в интернете: {arguments.get('query', '')}",
        "calculate_datetime": "Вычисляю точные дату и время",
        "calculate_expression": f"Считаю: {arguments.get('expression', '')}",
        "run_python_code": "Модель хочет проверить Python-код",
        "memory": f"Постоянная память: {arguments.get('action', '')}",
        "project_files": f"Файлы проекта, только чтение: {arguments.get('action', '')}",
        "ask_antigravity": "Передаю сложную задачу Antigravity",
    }
    if on_tool_label is not None:
        on_tool_label(labels.get(name, name))
    try:
        if name == "ask_antigravity":
            with agy_cancellation_scope() as (cancel_event, cancel_agy):
                def _run_agy() -> str:
                    if cancel_event.is_set():
                        return "ESCALATE_ERROR: Antigravity отменена пользователем."
                    return str(function(**arguments))

                if spinner_fn is not None:
                    return str(
                        spinner_fn(
                            "Antigravity думает...",
                            _run_agy,
                            on_interrupt=cancel_agy,
                        )
                    )
                return _run_agy()
        return str(function(**arguments))
    except KeyboardInterrupt:
        raise
    except Exception as error:
        return f"Ошибка инструмента {name}: {type(error).__name__}: {error}"

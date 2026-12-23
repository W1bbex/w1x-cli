"""Built-in W1x tool registry and call dispatcher."""
from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from ..storage.memory import memory
from .antigravity import agy_cancellation_scope, ask_antigravity
from .datetime_tool import calculate_datetime
from .math_tool import calculate_expression
from .python_runner import execute_python_code, run_python_code
from .search import perform_web_search, search_web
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


def _clean_label_value(value: object) -> str:
    if value is None:
        return ""
    cleaned = " ".join(str(value).replace("\x1b", "").split())
    return cleaned[:120]


def _format_tool_label(name: str, arguments: dict[str, Any]) -> str:
    labels = {
        "search_web": f"Ищу в интернете: {_clean_label_value(arguments.get('query'))}",
        "calculate_datetime": "Вычисляю точные дату и время",
        "calculate_expression": f"Считаю: {_clean_label_value(arguments.get('expression'))}",
        "run_python_code": "Модель хочет проверить Python-код",
        "memory": f"Постоянная память: {_clean_label_value(arguments.get('action'))}",
        "project_files": f"Файлы проекта, только чтение: {_clean_label_value(arguments.get('action'))}",
        "ask_antigravity": "Передаю сложную задачу Antigravity",
    }
    return labels.get(name, name)


def _normalize_tool_arguments(name: str, raw_args: Any) -> dict[str, Any] | str:
    arguments: Any = {} if raw_args is None else raw_args
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            return f"Инструмент {name} получил неправильные аргументы: {arguments}"
    if not isinstance(arguments, dict):
        return f"Инструмент {name} получил аргументы неправильного типа."
    return arguments


def _run_antigravity_call(
    function: Callable[..., Any],
    arguments: dict[str, Any],
    spinner_fn: Callable[..., Any] | None,
) -> str:
    with agy_cancellation_scope() as (cancel_event, cancel_agy):
        def _run_agy() -> str:
            if cancel_event.is_set():
                return "ESCALATE_ERROR: Antigravity отменена пользователем."
            return str(function(**arguments))

        if spinner_fn is not None:
            return str(spinner_fn("Antigravity думает...", _run_agy, on_interrupt=cancel_agy))
        return _run_agy()


def _invoke_tool(
    name: str,
    function: Callable[..., Any],
    arguments: dict[str, Any],
    *,
    spinner_fn: Callable[..., Any] | None,
    confirm_python_fn: Callable[[str, str, str], bool] | None,
    on_search_results: Callable[[str, Sequence[Mapping[str, object]]], None] | None,
) -> str:
    if name == "ask_antigravity":
        return _run_antigravity_call(function, arguments, spinner_fn)
    if name == "run_python_code":
        return execute_python_code(**arguments, confirm_fn=confirm_python_fn)
    if name == "search_web":
        return perform_web_search(**arguments, on_results=on_search_results)
    return str(function(**arguments))


def execute_tool_call(
    call: Any,
    *,
    allow_antigravity: bool = True,
    allowed_tools: Sequence[Callable[..., Any] | str] | None = None,
    on_tool_label: Callable[[str], None] | None = None,
    spinner_fn: Callable[..., Any] | None = None,
    confirm_python_fn: Callable[[str, str, str], bool] | None = None,
    on_search_results: Callable[[str, Sequence[Mapping[str, object]]], None] | None = None,
) -> str:
    """Execute one model tool call with unified validation and error handling."""
    fn_obj = getattr(call, "function", None)
    raw_name = getattr(fn_obj, "name", None) if fn_obj is not None else None
    if not isinstance(raw_name, str) or not raw_name:
        return "Ошибка: модель передала некорректный вызов инструмента (отсутствует имя функции)."
    name = raw_name
    if name == "ask_antigravity" and not allow_antigravity:
        return (
            "Инструмент ask_antigravity отключён для этого запроса: "
            "пользователь отказался передавать задачу Antigravity. "
            "Ответь самостоятельно на основе доступных данных."
        )
    if allowed_tools is not None and name not in {_tool_name_of(tool) for tool in allowed_tools}:
        return (
            f"Инструмент {name} не разрешён на этом шаге диалога. "
            "Ответь на основе уже полученных данных."
        )
    arguments = _normalize_tool_arguments(name, getattr(fn_obj, "arguments", None))
    if isinstance(arguments, str):
        return arguments
    function = AVAILABLE_TOOLS.get(name)
    if function is None:
        return f"Неизвестный инструмент: {name}"
    if on_tool_label is not None:
        on_tool_label(_format_tool_label(name, arguments))
    try:
        return _invoke_tool(
            name,
            function,
            arguments,
            spinner_fn=spinner_fn,
            confirm_python_fn=confirm_python_fn,
            on_search_results=on_search_results,
        )
    except KeyboardInterrupt:
        raise
    except Exception as error:
        return f"Ошибка инструмента {name}: {type(error).__name__}: {error}"

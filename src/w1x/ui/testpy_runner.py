"""Standalone interactive Python runner executed in a separate window for /testpy."""
from __future__ import annotations

import ast
import builtins
import inspect
import os
import sys
import traceback
from collections.abc import Callable
from typing import Any

_DEFAULT_ENTRY_POINTS = (
    "main",
    "calculator",
    "simple_calculator",
    "calc",
    "run",
    "app",
    "start",
    "cli",
)
_QUIT_CHOICES = frozenset({"q", "quit", "exit", "й", "выход"})
_RESTART_CHOICES = frozenset({"", "r", "к", "run", "restart"})


def _collect_call_graph(tree: Any) -> tuple[set[str], dict[str, set[str]]]:
    top_calls: set[str] = set()
    func_callees: dict[str, set[str]] = {}
    for node in getattr(tree, "body", []):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            callees = {
                sub.func.id
                for sub in ast.walk(node)
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name)
            }
            func_callees.setdefault(node.name, set()).update(callees)
        elif not isinstance(node, ast.ClassDef):
            for subnode in ast.walk(node):
                if isinstance(subnode, ast.Call) and isinstance(subnode.func, ast.Name):
                    top_calls.add(subnode.func.id)
    return top_calls, func_callees


def has_explicit_top_call(tree: Any, target_name: str) -> bool:
    """Check whether a function is invoked directly or indirectly at module level."""
    if tree is None:
        return False
    top_calls, func_callees = _collect_call_graph(tree)
    if target_name in top_calls:
        return True
    visited: set[str] = set()
    stack = list(top_calls)
    while stack:
        current = stack.pop()
        if current in visited:
            continue
        visited.add(current)
        callees = func_callees.get(current, set())
        if target_name in callees:
            return True
        stack.extend(callees - visited)
    return False


class TeeStream:
    """Duplicate writes to the original stream and the session log buffer."""

    def __init__(self, original: Any, collector: list[str]) -> None:
        self.original = original
        self.collector = collector

    def write(self, data: str) -> int:
        try:
            self.original.write(data)
            self.original.flush()
        except (OSError, ValueError, AttributeError):
            pass
        self.collector.append(data)
        return len(data)

    def flush(self) -> None:
        try:
            self.original.flush()
        except (OSError, ValueError, AttributeError):
            pass

    def isatty(self) -> bool:
        if self.original is None:
            return False
        return bool(getattr(self.original, "isatty", lambda: False)())

    def __getattr__(self, name: str) -> Any:
        return getattr(self.original, name)


def clear_input_buffer() -> None:
    """Flush buffered keystrokes on Windows before prompting for action."""
    if os.name == "nt":
        try:
            import msvcrt

            msvcrt_mod: Any = msvcrt
            while msvcrt_mod.kbhit():
                msvcrt_mod.getch()
        except (ImportError, OSError, AttributeError):
            pass


def configure_windows_console() -> None:
    """Set UTF-8 codepage and title when running inside a Windows console."""
    if os.name != "nt":
        return
    os.system("chcp 65001 >nul 2>&1")
    os.system("title W1x — Интерактивное тестирование Python")
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError, AttributeError):
                pass


def normalize_system_exit(exc: SystemExit) -> int:
    """Map SystemExit.code to an integer exit status and print string payloads."""
    if exc.code is None or exc.code is False:
        return 0
    if isinstance(exc.code, int) and not isinstance(exc.code, bool):
        return exc.code
    if exc.code is not None:
        print(str(exc.code), file=sys.stderr)
    return 1


def _function_requires_args(fn: Callable[..., Any]) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return True
    required_kinds = (
        inspect.Parameter.POSITIONAL_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )
    return any(
        p.default is inspect.Parameter.empty and p.kind in required_kinds
        for p in sig.parameters.values()
    )


def invoke_default_entrypoint(parsed_tree: Any, global_scope: dict[str, Any]) -> None:
    """Invoke the first zero-argument default entrypoint if none are already called."""
    if any(has_explicit_top_call(parsed_tree, ep) for ep in _DEFAULT_ENTRY_POINTS):
        return
    for ep in _DEFAULT_ENTRY_POINTS:
        fn = global_scope.get(ep)
        if callable(fn) and not inspect.iscoroutinefunction(fn) and not _function_requires_args(fn):
            fn()
            return


def _write_pending_artifacts(
    log_file_path: str,
    exit_code_path: str,
    all_sessions_log: list[str],
    run_count: int,
) -> None:
    try:
        if os.path.exists(exit_code_path):
            os.remove(exit_code_path)
        if all_sessions_log:
            pending_log = "\n\n".join(
                [*all_sessions_log, f"--- Запуск #{run_count} (выполняется / прерван) ---"]
            )
            with open(log_file_path, "w", encoding="utf-8", errors="replace") as f:
                f.write(pending_log)
    except OSError:
        pass


def persist_run_artifacts(
    log_file_path: str,
    exit_code_path: str,
    all_sessions_log: list[str],
    exit_code: int,
) -> None:
    """Persist accumulated session log and latest exit code to disk."""
    try:
        with open(log_file_path, "w", encoding="utf-8", errors="replace") as f:
            f.write("\n\n".join(all_sessions_log))
        with open(exit_code_path, "w", encoding="utf-8") as f:
            f.write(str(exit_code))
    except OSError:
        pass


def execute_script_once(
    code_text: str,
    script_file_path: str,
    orig_input: Callable[..., str],
    orig_stdout: Any,
    orig_stderr: Any,
) -> tuple[int, str, int]:
    """Execute user script once capturing stdout/stderr and masking user input."""
    session_log: list[str] = []
    inputs_called = 0
    tee_out = TeeStream(orig_stdout, session_log)
    tee_err = TeeStream(orig_stderr, session_log)

    def logged_input(prompt: object = "") -> str:
        nonlocal inputs_called
        inputs_called += 1
        prompt_str = str(prompt) if prompt is not None and prompt != "" else ""
        if prompt_str:
            tee_out.write(prompt_str)
            val = orig_input("")
        else:
            val = orig_input()
        session_log.append("<ввод пользователя>\n")
        return val

    builtins.input = logged_input
    sys.stdout = tee_out
    sys.stderr = tee_err
    exit_code = 0
    try:
        try:
            parsed_tree = ast.parse(code_text)
        except SyntaxError:
            parsed_tree = None
        global_scope: dict[str, Any] = {"__name__": "__main__", "__file__": script_file_path, "__doc__": None}
        exec(compile(code_text, script_file_path, "exec"), global_scope)
        if not inputs_called:
            invoke_default_entrypoint(parsed_tree, global_scope)
    except SystemExit as exc:
        exit_code = normalize_system_exit(exc)
    except KeyboardInterrupt:
        exit_code = 130
        print("\n[Выполнение остановлено пользователем (Ctrl+C)]")
    except Exception:
        exit_code = 1
        traceback.print_exc()
    finally:
        sys.stdout = orig_stdout
        sys.stderr = orig_stderr
        builtins.input = orig_input
    return exit_code, "".join(session_log), inputs_called


def prompt_next_action(
    run_count: int,
    exit_code: int,
    inputs_called: int,
    input_fn: Callable[[str], str],
) -> bool:
    """Display run summary and return True to restart, False to exit."""
    print("\n" + "=" * 64)
    if exit_code == 0:
        print(f"  ✓ Запуск #{run_count} успешно завершён (код 0).")
    else:
        print(f"  ⚠ Запуск #{run_count} завершился с ошибкой (код {exit_code}).")
    if inputs_called == 0:
        print("  ℹ В этом коде нет функции input(): он выполнился со своими данными.")
    print("  ─────────────────────────────────────────────────────────────")
    print("  [Enter] или [R] — Запустить этот код ещё раз")
    print("  [Q]             — Завершить тестирование и передать лог в чат")
    print("=" * 64)
    while True:
        clear_input_buffer()
        try:
            choice = input_fn("  Ваш выбор (Enter/R/Q) › ").strip().lower()
        except (KeyboardInterrupt, EOFError):
            return False
        if choice in _QUIT_CHOICES:
            return False
        if choice in _RESTART_CHOICES:
            return True
        print(f"  [Неизвестная команда '{choice}'. Введите Q для выхода или Enter для перезапуска]")


def main() -> None:
    """Execute the target script with captured stdout/stderr and restart loop."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    log_file_path = os.path.join(base_dir, "session_log.txt")
    exit_code_path = os.path.join(base_dir, "exit_code.txt")
    script_file_path = os.path.join(base_dir, "user_script.py")
    configure_windows_console()

    with open(script_file_path, encoding="utf-8", errors="replace") as f:
        code_text = f.read()

    orig_input = builtins.input
    all_sessions_log: list[str] = []
    run_count = 0
    while True:
        run_count += 1
        _write_pending_artifacts(log_file_path, exit_code_path, all_sessions_log, run_count)
        if run_count == 1 and os.name == "nt":
            os.system("cls")
        print("=" * 64)
        print(f"  [W1x Chat] Интерактивное тестирование (Запуск #{run_count})")
        print("=" * 64 + "\n")
        exit_code, run_text, inputs_called = execute_script_once(
            code_text, script_file_path, orig_input, sys.__stdout__, sys.__stderr__
        )
        all_sessions_log.append(f"--- Запуск #{run_count} (код {exit_code}) ---\n{run_text}")
        persist_run_artifacts(log_file_path, exit_code_path, all_sessions_log, exit_code)
        try:
            if not prompt_next_action(run_count, exit_code, inputs_called, orig_input):
                return
        except KeyboardInterrupt:
            return


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        print(f"\n[Критическая ошибка раннера: {exc}]")
        traceback.print_exc()
        try:
            input("\n[Нажмите Enter для выхода]...")
        except (EOFError, OSError, KeyboardInterrupt):
            pass

"""Автономный скрипт интерактивного запуска Python-кода в отдельном окне для /testpy."""
import ast
import builtins
import inspect
import os
import sys
import traceback
from typing import Any


def has_explicit_top_call(tree: Any, target_name: str) -> bool:
    """Проверить наличие прямого или косвенного вызова функции на уровне модуля."""
    if tree is None:
        return False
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
            continue
        if isinstance(node, ast.ClassDef):
            continue
        for subnode in ast.walk(node):
            if isinstance(subnode, ast.Call):
                fn = subnode.func
                if isinstance(fn, ast.Name):
                    top_calls.add(fn.id)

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
    """Дублировать вывод в оригинальный поток и буфер лога сессии."""

    def __init__(self, original: Any, collector: list[str]) -> None:
        self.original = original
        self.collector = collector

    def write(self, data: str) -> int:
        try:
            self.original.write(data)
            self.original.flush()
        except Exception:
            pass
        self.collector.append(data)
        return len(data)

    def flush(self) -> None:
        try:
            self.original.flush()
        except Exception:
            pass

    def isatty(self) -> bool:
        if self.original is None:
            return False
        return bool(getattr(self.original, "isatty", lambda: False)())

    def __getattr__(self, name: str) -> Any:
        return getattr(self.original, name)


def clear_input_buffer() -> None:
    """Сбросить буферизованные нажатия клавиш на Windows перед запросом действия."""
    if os.name == "nt":
        try:
            import msvcrt

            msvcrt_mod: Any = msvcrt
            while msvcrt_mod.kbhit():
                msvcrt_mod.getch()
        except Exception:
            pass


def main() -> None:
    """Выполнить пользовательский скрипт с перехватом stdout/stderr и поддержкой перезапуска."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    log_file_path = os.path.join(base_dir, "session_log.txt")
    exit_code_path = os.path.join(base_dir, "exit_code.txt")
    script_file_path = os.path.join(base_dir, "user_script.py")

    if os.name == "nt":
        os.system("chcp 65001 >nul 2>&1")
        os.system("title W1x — Интерактивное тестирование Python")
        for stream in (sys.stdout, sys.stderr):
            reconfigure = getattr(stream, "reconfigure", None)
            if callable(reconfigure):
                try:
                    reconfigure(encoding="utf-8", errors="replace")
                except (OSError, ValueError, AttributeError):
                    pass

    run_count = 0
    all_sessions_log: list[str] = []
    final_exit_code = 0

    with open(script_file_path, encoding="utf-8", errors="replace") as f:
        code_text = f.read()

    orig_input = builtins.input

    while True:
        run_count += 1
        try:
            if os.path.exists(exit_code_path):
                os.remove(exit_code_path)
            if all_sessions_log:
                pending_log = "\n\n".join(
                    [
                        *all_sessions_log,
                        f"--- Запуск #{run_count} (выполняется / прерван) ---",
                    ]
                )
                with open(log_file_path, "w", encoding="utf-8", errors="replace") as f:
                    f.write(pending_log)
        except Exception:
            pass
        if run_count == 1 and os.name == "nt":
            os.system("cls")

        print("=" * 64)
        print(f"  [W1x Chat] Интерактивное тестирование (Запуск #{run_count})")
        print("=" * 64 + "\n")

        session_log: list[str] = []
        inputs_called = 0

        tee_out = TeeStream(sys.__stdout__, session_log)
        tee_err = TeeStream(sys.__stderr__, session_log)

        def logged_input(
            prompt: object = "",
            _log: list[str] = session_log,
            _out: TeeStream = tee_out,
        ) -> str:
            nonlocal inputs_called
            inputs_called += 1
            prompt_str = str(prompt) if prompt is not None and prompt != "" else ""
            if prompt_str:
                _out.write(prompt_str)
                val = orig_input("")
            else:
                val = orig_input()
            _log.append("<ввод пользователя>\n")
            return val

        builtins.input = logged_input

        sys.stdout = tee_out
        sys.stderr = tee_err
        exit_code = 0

        try:
            parsed_tree = None
            try:
                parsed_tree = ast.parse(code_text)
            except Exception:
                pass

            global_scope: dict[str, Any] = {
                "__name__": "__main__",
                "__file__": script_file_path,
                "__doc__": None,
            }
            exec(compile(code_text, script_file_path, "exec"), global_scope)

            if not inputs_called:
                entry_points = [
                    "main",
                    "calculator",
                    "simple_calculator",
                    "calc",
                    "run",
                    "app",
                    "start",
                    "cli",
                ]
                for ep in entry_points:
                    if has_explicit_top_call(parsed_tree, ep):
                        break
                    fn = global_scope.get(ep)
                    if callable(fn) and not inspect.iscoroutinefunction(fn):
                        try:
                            sig = inspect.signature(fn)
                            requires_args = any(
                                p.default is inspect.Parameter.empty
                                and p.kind
                                in (
                                    inspect.Parameter.POSITIONAL_ONLY,
                                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                                    inspect.Parameter.KEYWORD_ONLY,
                                )
                                for p in sig.parameters.values()
                            )
                        except (TypeError, ValueError):
                            requires_args = True
                        if not requires_args:
                            fn()
                            break
        except SystemExit as exc:
            if exc.code is None or exc.code is False:
                exit_code = 0
            elif isinstance(exc.code, int) and not isinstance(exc.code, bool):
                exit_code = exc.code
            else:
                exit_code = 1
                if exc.code is not None:
                    print(str(exc.code), file=sys.stderr)
        except KeyboardInterrupt:
            exit_code = 130
            print("\n[Выполнение остановлено пользователем (Ctrl+C)]")
        except Exception:
            exit_code = 1
            traceback.print_exc()
        finally:
            sys.stdout = sys.__stdout__
            sys.stderr = sys.__stderr__
            builtins.input = orig_input

        final_exit_code = exit_code
        run_text = "".join(session_log)
        all_sessions_log.append(f"--- Запуск #{run_count} (код {exit_code}) ---\n{run_text}")

        try:
            with open(log_file_path, "w", encoding="utf-8", errors="replace") as f:
                f.write("\n\n".join(all_sessions_log))
            with open(exit_code_path, "w", encoding="utf-8") as f:
                f.write(str(final_exit_code))
        except Exception:
            pass

        try:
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
                    choice = orig_input("  Ваш выбор (Enter/R/Q) › ").strip().lower()
                except (KeyboardInterrupt, EOFError):
                    choice = "q"

                if choice in {"q", "quit", "exit", "й", "выход"}:
                    return
                if choice in {"", "r", "к", "run", "restart"}:
                    break
                print(f"  [Неизвестная команда '{choice}'. Введите Q для выхода или Enter для перезапуска]")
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
        except Exception:
            pass

"""Безопасное чтение файлов в рамках выбранной папки проекта."""
import os
from pathlib import Path

ACTIVE_FILE_ROOT: Path | None = None


def get_file_workspace() -> Path | None:
    """Вернуть текущую корневую директорию workspace."""
    return ACTIVE_FILE_ROOT


def clear_file_workspace() -> None:
    """Сбросить выбранную корневую директорию workspace."""
    global ACTIVE_FILE_ROOT
    ACTIVE_FILE_ROOT = None

_EXCLUDED_WORKSPACE_DIRS = {
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".mypy_cache",
    ".ruff_cache",
    ".pytest_cache",
    ".idea",
    ".vscode",
    ".tox",
}

_SECRET_OR_EXCLUDED_EXTS = {".pem", ".key", ".pfx", ".p12"}


def _is_path_allowed(path: Path, root: Path) -> bool:
    try:
        relative = path.relative_to(root)
    except ValueError:
        return False
    parts = relative.parts
    for part in parts:
        if part.casefold() in _EXCLUDED_WORKSPACE_DIRS:
            return False
        if part.startswith("."):
            return False
    name_lower = path.name.lower()
    if any(name_lower.endswith(ext) for ext in _SECRET_OR_EXCLUDED_EXTS):
        return False
    if "id_rsa" in name_lower or "id_ed25519" in name_lower:
        return False
    return True


def set_file_workspace(path_text: str) -> Path:
    """Установить корневую директорию workspace."""
    global ACTIVE_FILE_ROOT
    cleaned = str("" if path_text is None else path_text).strip()
    if not cleaned:
        raise ValueError("Укажите путь к папке проекта.")
    path = Path(cleaned).expanduser().resolve(strict=True)
    if not path.is_dir():
        raise ValueError("Указанный путь не является папкой.")
    ACTIVE_FILE_ROOT = path
    return path


def _safe_workspace_path(relative_path: str) -> Path:
    root = ACTIVE_FILE_ROOT
    if root is None:
        raise ValueError("Папка проекта не выбрана. Используй /workspace ПУТЬ.")
    raw_path = Path(str(relative_path or "."))
    candidate = (
        raw_path.resolve(strict=False)
        if raw_path.is_absolute()
        else (root / raw_path).resolve(strict=False)
    )
    try:
        candidate.relative_to(root)
    except ValueError as error:
        raise ValueError("Путь выходит за пределы выбранной папки проекта.") from error
    if candidate != root and not _is_path_allowed(candidate, root):
        raise ValueError("Доступ к служебным или скрытым файлам/директориям запрещён.")
    return candidate


def list_project_files(relative_path: str = ".") -> str:
    """Вывести список файлов внутри выбранного workspace (до 200 записей)."""
    root = ACTIVE_FILE_ROOT
    try:
        directory = _safe_workspace_path(relative_path)
    except Exception as error:
        return f"Ошибка доступа: {error}"
    if root is None:
        return "Ошибка доступа: Папка проекта не выбрана. Используй /workspace ПУТЬ."
    if not directory.exists() or not directory.is_dir():
        return "Ошибка: папка не существует."
    files = []
    skipped_errors = 0

    def _record_walk_error() -> None:
        nonlocal skipped_errors
        skipped_errors += 1

    for root_dir, dirnames, filenames in os.walk(
        str(directory),
        onerror=lambda _err: _record_walk_error(),
    ):
        dirnames[:] = [
            d for d in sorted(dirnames)
            if d.casefold() not in _EXCLUDED_WORKSPACE_DIRS and not d.startswith(".")
        ]
        dir_path = Path(root_dir)
        for fname in sorted(filenames):
            file_path = dir_path / fname
            try:
                resolved = file_path.resolve(strict=True)
            except OSError:
                skipped_errors += 1
                continue
            try:
                resolved.relative_to(root)
            except ValueError:
                continue
            if not _is_path_allowed(resolved, root):
                continue
            try:
                if resolved.is_file():
                    files.append(str(resolved.relative_to(root)))
            except OSError:
                skipped_errors += 1
                continue
            if len(files) >= 200:
                break
        if len(files) >= 200:
            break
    error_note = (
        f"\n⚠ Пропущено недоступных объектов: {skipped_errors}"
        if skipped_errors
        else ""
    )
    if not files:
        if skipped_errors:
            return f"В выбранной папке доступных файлов не найдено.{error_note}"
        return "В выбранной папке файлов не найдено."
    limit_note = "\n… список ограничен 200 файлами" if len(files) == 200 else ""
    return "Файлы проекта:\n" + "\n".join(f"- {item}" for item in files) + limit_note + error_note


def read_project_file(relative_path: str) -> str:
    """Прочитать текстовый файл из workspace (до 2 МБ и до 16000 символов)."""
    root = ACTIVE_FILE_ROOT
    try:
        path = _safe_workspace_path(relative_path)
    except Exception as error:
        return f"Ошибка доступа: {error}"
    if root is None:
        return "Ошибка доступа: Папка проекта не выбрана. Используй /workspace ПУТЬ."
    if not path.exists() or not path.is_file():
        return "Ошибка: файл не существует."
    try:
        if path.stat().st_size > 2_000_000:
            return "Ошибка: файл больше 2 МБ и не будет прочитан."
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as error:
        return f"Ошибка чтения: {error}"
    if "\x00" in text[:2000]:
        return "Ошибка: файл похож на бинарный."
    if len(text) > 16000:
        text = text[:16000] + "\n\n… файл обрезан до 16000 символов"
    return f"Файл: {path.relative_to(root)}\n\n{text}"


def project_files(action: str, path: str = ".") -> str:
    """Просмотреть файлы проекта: действие list или read."""
    action_clean = str(action or "").strip().casefold()
    if action_clean == "list":
        return list_project_files(path)
    if action_clean == "read":
        return read_project_file(path)
    return "Ошибка: action должен быть list или read."

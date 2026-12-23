"""Safe read-only file access scoped to a selected project workspace."""
from __future__ import annotations

import os
from pathlib import Path


class WorkspaceScope:
    """Explicit owner for the active workspace root directory."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = root

    def clear(self) -> None:
        """Reset the selected workspace root directory."""
        self.root = None

    def set_root(self, path_text: str) -> Path:
        """Validate and store a directory path as the workspace root."""
        cleaned = str("" if path_text is None else path_text).strip()
        if not cleaned:
            raise ValueError("Укажите путь к папке проекта.")
        path = Path(cleaned).expanduser().resolve(strict=True)
        if not path.is_dir():
            raise ValueError("Указанный путь не является папкой.")
        self.root = path
        return path

    def resolve_safe_path(self, relative_path: str) -> tuple[Path, Path]:
        """Resolve a candidate path and enforce containment within the active root."""
        root = self.root
        if root is None:
            raise ValueError("Папка проекта не выбрана. Используй /workspace ПУТЬ.")
        raw_text = str(relative_path or ".")
        if _has_ntfs_stream_syntax(raw_text):
            raise ValueError("Доступ к альтернативным потокам данных запрещён.")
        raw_path = Path(raw_text)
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
        return root, candidate


_DEFAULT_WORKSPACE = WorkspaceScope()


def get_file_workspace() -> Path | None:
    """Return the active workspace root directory."""
    return _DEFAULT_WORKSPACE.root


def clear_file_workspace() -> None:
    """Clear the active workspace root directory."""
    _DEFAULT_WORKSPACE.clear()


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

_MAX_READ_BYTES = 2_000_000
_MAX_LIST_FILES = 200
_SECRET_OR_EXCLUDED_EXTS = {".pem", ".key", ".pfx", ".p12"}
_SECRET_SSH_KEY_NAMES = ("id_rsa", "id_ed25519", "id_ecdsa", "id_dsa")


def _has_ntfs_stream_syntax(raw_text: str) -> bool:
    """Reject NTFS alternate data stream syntax (colon after optional drive prefix)."""
    body = raw_text
    if len(body) >= 2 and body[0].isascii() and body[0].isalpha() and body[1] == ":":
        body = body[2:]
    if os.name == "nt":
        return ":" in body
    return "::" in body or body.casefold().endswith(":$data")


def _is_path_allowed(path: Path, root: Path) -> bool:
    try:
        relative = path.relative_to(root)
    except ValueError:
        return False
    for part in relative.parts:
        if _has_ntfs_stream_syntax(part):
            return False
        norm_part = part.rstrip(". ")
        if not norm_part or norm_part.casefold() in _EXCLUDED_WORKSPACE_DIRS:
            return False
        if part.startswith(".") or norm_part.startswith("."):
            return False
    name_lower = path.name.lower().rstrip(". ")
    if any(name_lower.endswith(ext) for ext in _SECRET_OR_EXCLUDED_EXTS):
        return False
    if any(key_name in name_lower for key_name in _SECRET_SSH_KEY_NAMES):
        return False
    return True


def set_file_workspace(path_text: str) -> Path:
    """Set the active workspace root directory."""
    return _DEFAULT_WORKSPACE.set_root(path_text)


def _safe_workspace_path(relative_path: str) -> tuple[Path, Path]:
    return _DEFAULT_WORKSPACE.resolve_safe_path(relative_path)


def _collect_workspace_files(directory: Path, root: Path, limit: int = 200) -> tuple[list[str], int]:
    files: list[str] = []
    skipped_errors = 0

    def _on_error(_err: OSError) -> None:
        nonlocal skipped_errors
        skipped_errors += 1

    for root_dir, dirnames, filenames in os.walk(str(directory), onerror=_on_error):
        dirnames[:] = [
            d for d in sorted(dirnames)
            if d.casefold() not in _EXCLUDED_WORKSPACE_DIRS and not d.startswith(".")
        ]
        dir_path = Path(root_dir)
        for fname in sorted(filenames):
            rel = _resolve_allowed_relative_file(dir_path / fname, root)
            if rel is None:
                continue
            if rel == _SKIPPED_MARKER:
                skipped_errors += 1
                continue
            files.append(rel)
            if len(files) >= limit:
                return files, skipped_errors
    return files, skipped_errors


_SKIPPED_MARKER = "__SKIPPED__"


def _resolve_allowed_relative_file(file_path: Path, root: Path) -> str | None:
    try:
        resolved = file_path.resolve(strict=True)
    except OSError:
        return _SKIPPED_MARKER
    try:
        rel = resolved.relative_to(root)
    except ValueError:
        return None
    if not _is_path_allowed(resolved, root):
        return None
    try:
        return str(rel) if resolved.is_file() else None
    except OSError:
        return _SKIPPED_MARKER


def list_project_files(relative_path: str = ".") -> str:
    """List files inside the active workspace (up to 200 entries)."""
    try:
        root, directory = _safe_workspace_path(relative_path)
    except Exception as error:
        return f"Ошибка доступа: {error}"
    try:
        if not directory.exists() or not directory.is_dir():
            return "Ошибка: папка не существует."
    except OSError as error:
        return f"Ошибка доступа: {error}"
    files, skipped_errors = _collect_workspace_files(directory, root, limit=_MAX_LIST_FILES + 1)
    truncated = len(files) > _MAX_LIST_FILES
    if truncated:
        files = files[:_MAX_LIST_FILES]
    error_note = f"\n⚠ Пропущено недоступных объектов: {skipped_errors}" if skipped_errors else ""
    if not files:
        if skipped_errors:
            return f"В выбранной папке доступных файлов не найдено.{error_note}"
        return "В выбранной папке файлов не найдено."
    limit_note = f"\n… список ограничен {_MAX_LIST_FILES} файлами" if truncated else ""
    return "Файлы проекта:\n" + "\n".join(f"- {item}" for item in files) + limit_note + error_note


def read_project_file(relative_path: str) -> str:
    """Read a UTF-8 text file from the workspace (up to 2 MB, 16000 chars)."""
    try:
        root, path = _safe_workspace_path(relative_path)
    except Exception as error:
        return f"Ошибка доступа: {error}"
    try:
        if not path.exists() or not path.is_file():
            return "Ошибка: файл не существует."
        resolved = path.resolve(strict=True)
        resolved.relative_to(root)
        if not _is_path_allowed(resolved, root):
            return "Ошибка доступа: Доступ к служебным или скрытым файлам/директориям запрещён."
        if resolved.stat().st_size > _MAX_READ_BYTES:
            return "Ошибка: файл больше 2 МБ и не будет прочитан."
        with resolved.open("rb") as handle:
            raw_bytes = handle.read(_MAX_READ_BYTES + 1)
    except ValueError:
        return "Ошибка доступа: Путь выходит за пределы выбранной папки проекта."
    except OSError as error:
        return f"Ошибка чтения: {error}"
    if len(raw_bytes) > _MAX_READ_BYTES:
        return "Ошибка: файл больше 2 МБ и не будет прочитан."
    if b"\x00" in raw_bytes[:2000]:
        return "Ошибка: файл похож на бинарный."
    text = raw_bytes.decode("utf-8", errors="replace")
    if len(text) > 16000:
        text = text[:16000] + "\n\n… файл обрезан до 16000 символов"
    return f"Файл: {resolved.relative_to(root)}\n\n{text}"


def project_files(action: str, path: str = ".") -> str:
    """Inspect project files: list directory or read a file."""
    action_clean = str(action or "").strip().casefold()
    if action_clean == "list":
        return list_project_files(path)
    if action_clean == "read":
        return read_project_file(path)
    return "Ошибка: action должен быть list или read."

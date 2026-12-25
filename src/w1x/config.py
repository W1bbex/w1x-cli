from __future__ import annotations

import errno
import json
import logging
import os
import secrets
import shutil
import tempfile
import time
from collections.abc import Callable, Iterator, Mapping
from collections.abc import Set as AbstractSet
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .core.prompts_text import (
    COMMAND_HINTS as COMMAND_HINTS,
)
from .core.prompts_text import (
    DEFAULT_SYSTEM_PROMPT as DEFAULT_SYSTEM_PROMPT,
)
from .core.prompts_text import (
    TOOL_INSTRUCTIONS as TOOL_INSTRUCTIONS,
)
from .types import UserConfig

logger = logging.getLogger("w1x")
if not logger.handlers:
    logger.addHandler(logging.NullHandler())

APP_VERSION = "3.7.1"
EXIT_COMMANDS = {"q", "/q", "quit", "/quit", "exit", "/exit"}
SPINNER = ["|", "/", "-", "\\"]
SPINNER_DELAY = 0.16

DATA_DIR = Path.home() / ".w1x"
CHAT_DIR = DATA_DIR / "chats"
CURRENT_CHAT_PATH = DATA_DIR / "current-chat.json"
FACTS_PATH = DATA_DIR / "memory-facts.json"
CONFIG_FILE_PATH = DATA_DIR / "config.json"

def ensure_data_dirs() -> None:
    """Create user data directories if they do not exist."""
    try:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        CHAT_DIR.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        logger.warning("Failed to create data directories %s: %s", DATA_DIR, exc)

DEFAULT_CONFIG: UserConfig = {
    "default_model": "qwen3.5:4b",
    "keep_alive_minutes": 30,
    "context_tokens": 8192,
    "stats_enabled": False,
}


def load_user_config_with_status() -> tuple[UserConfig, bool]:
    """Load user config and return (settings_dict, read_succeeded)."""
    try:
        if not CONFIG_FILE_PATH.exists():
            return dict(DEFAULT_CONFIG), True  # type: ignore[return-value]
        data = json.loads(CONFIG_FILE_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            cfg: dict[str, Any] = dict(DEFAULT_CONFIG)
            for key, value in data.items():
                if value is None and key in DEFAULT_CONFIG:
                    continue
                cfg[key] = value
            return cfg, True  # type: ignore[return-value]
        logger.warning("Corrupted config file %s (expected JSON object); using defaults", CONFIG_FILE_PATH)
        return dict(DEFAULT_CONFIG), False  # type: ignore[return-value]
    except Exception as exc:
        logger.warning("Failed to load config file %s: %s; using defaults", CONFIG_FILE_PATH, exc)
        return dict(DEFAULT_CONFIG), False  # type: ignore[return-value]


def load_user_config() -> UserConfig:
    cfg, _ = load_user_config_with_status()
    return cfg


def quarantine_corrupted_file(target_path: Path) -> bool:
    """Move a corrupted state file to quarantine with a unique name."""
    try:
        if target_path.exists():
            suffix = target_path.suffix or ".corrupt"
            corrupt_p = target_path.with_name(
                f"{target_path.stem}.corrupted.{time.time_ns()}.{secrets.token_hex(4)}{suffix}"
            )
            shutil.move(target_path, corrupt_p)
        return True
    except (OSError, shutil.Error) as exc:
        logger.warning("Failed to quarantine corrupted file %s: %s", target_path, exc)
        return False


def atomic_write_text(target_path: Path, content: str) -> None:
    """Atomically write UTF-8 text via a unique temporary file."""
    if target_path.parent:
        target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, raw_tmp = tempfile.mkstemp(
        prefix=f".{target_path.stem}.",
        suffix=".tmp",
        dir=str(target_path.parent) if target_path.parent else None,
    )
    tmp_path = Path(raw_tmp)
    try:
        handle = os.fdopen(fd, "w", encoding="utf-8")
    except BaseException:
        try:
            os.close(fd)
        except OSError:
            pass
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    try:
        with handle:
            handle.write(content)
        tmp_path.replace(target_path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def save_user_config(cfg: UserConfig | dict[str, Any]) -> bool:
    try:
        atomic_write_text(
            CONFIG_FILE_PATH,
            json.dumps(cfg, ensure_ascii=False, indent=2),
        )
        return True
    except Exception as exc:
        logger.warning("Failed to save config file %s: %s", CONFIG_FILE_PATH, exc)
        return False


def update_user_config(
    updates: Mapping[str, Any],
    *,
    load_fn: Callable[[], tuple[UserConfig, bool]] | None = None,
    save_fn: Callable[[UserConfig | dict[str, Any]], bool] | None = None,
) -> bool:
    """Safely update selected config.json keys under an inter-process lock."""
    loader = load_fn or load_user_config_with_status
    saver = save_fn or save_user_config
    try:
        with file_lock(CONFIG_FILE_PATH):
            loaded, ok = loader()
            if not ok:
                logger.warning("Skipping config update because existing config.json could not be read")
                return False
            cfg: dict[str, Any] = dict(loaded)
            cfg.update(updates)
            return saver(cfg)
    except (OSError, TimeoutError) as exc:
        logger.warning("Failed to lock config file %s: %s", CONFIG_FILE_PATH, exc)
        return False


def is_stats_enabled(cfg: Mapping[str, Any] | UserConfig) -> bool:
    """Return True strictly when the stats_enabled flag is boolean True."""
    return cfg.get("stats_enabled", False) is True


_LOCK_CONTENTION_ERRNOS = frozenset({errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK})


def acquire_with_deadline(
    try_lock: Callable[[], None],
    lock_path: Path,
    timeout_seconds: float,
) -> None:
    deadline = time.monotonic() + timeout_seconds
    while True:
        try:
            try_lock()
            return
        except OSError as exc:
            if exc.errno is not None and exc.errno not in _LOCK_CONTENTION_ERRNOS:
                raise
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out locking {lock_path}") from exc
            time.sleep(0.02)


@contextmanager
def file_lock(
    target_path: Path | None,
    timeout_seconds: float = 5.0,
    *,
    acquire_fn: Callable[[Callable[[], None], Path, float], None] | None = None,
) -> Iterator[None]:
    """Acquire an inter-process lock file adjacent to the target path."""
    if not isinstance(target_path, Path):
        yield
        return
    lock_path = target_path.with_name(f"{target_path.name}.lock")
    if lock_path.parent:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
    acquirer = acquire_fn or acquire_with_deadline
    with open(lock_path, "a+b") as handle:
        fd = handle.fileno()
        if os.name == "nt":
            import msvcrt

            msvcrt_mod: Any = msvcrt

            def _try_lock_nt() -> None:
                handle.seek(0)
                msvcrt_mod.locking(fd, msvcrt_mod.LK_NBLCK, 1)

            acquirer(_try_lock_nt, lock_path, timeout_seconds)
            try:
                yield
            finally:
                try:
                    handle.seek(0)
                    msvcrt_mod.locking(fd, msvcrt_mod.LK_UNLCK, 1)
                except OSError:
                    pass
        else:
            import fcntl

            fcntl_mod: Any = fcntl
            acquirer(
                lambda: fcntl_mod.flock(fd, fcntl_mod.LOCK_EX | fcntl_mod.LOCK_NB),
                lock_path,
                timeout_seconds,
            )
            try:
                yield
            finally:
                try:
                    fcntl_mod.flock(fd, fcntl_mod.LOCK_UN)
                except OSError:
                    pass


def is_debug_env_enabled() -> bool:
    """Return True when debug logging is requested via W1X_DEBUG=1."""
    return os.environ.get("W1X_DEBUG") == "1"


def supports_ansi_from_env() -> bool:
    """Return True when environment variables indicate a modern ANSI terminal."""
    return bool(
        os.environ.get("WT_SESSION")
        or os.environ.get("TERM_PROGRAM")
        or os.environ.get("ConEmuANSI") == "ON"
        or os.environ.get("ANSICON")
    )


def get_configured_timezone() -> str:
    """Return the trimmed TZ environment variable value, or an empty string."""
    return os.environ.get("TZ", "").strip()


def build_sanitized_subprocess_env(allowed_names: AbstractSet[str]) -> dict[str, str]:
    """Build a minimal subprocess environment keeping only allowlisted variable names."""
    allowed_upper = {name.upper() for name in allowed_names}
    return {
        key: value for key, value in os.environ.items() if key.upper() in allowed_upper
    }


def get_keep_alive() -> str:
    val = load_user_config().get("keep_alive_minutes", 30)
    if isinstance(val, bool):
        return "30m"
    try:
        mins = int(val)
    except Exception:
        mins = 30
    if mins <= 0:
        return "0"
    return f"{mins}m"


def get_context_tokens() -> int:
    val = load_user_config().get("context_tokens", 8192)
    if isinstance(val, bool):
        return 8192
    try:
        tokens = int(val)
        return max(512, tokens)
    except Exception:
        return 8192


def get_max_history_chars() -> int:
    return int(get_context_tokens() * 3.5)


MAX_SAVED_MESSAGES = 100
MAX_TOOL_ROUNDS = 3
MAX_RESPONSE_TOKENS = 2048
AGY_TIMEOUT_SECONDS = 240
AGY_MAX_PROMPT_CHARS = 5500
AGY_MAX_OUTPUT_CHARS = 30000


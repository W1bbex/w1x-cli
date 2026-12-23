"""Pure chunk parsing, tag normalization, and task DTO helpers for model pulls."""
from __future__ import annotations

import logging
import math
from typing import Any

CANCELLED_ERROR_MSG = "Загрузка отменена пользователем"
CANCELLED_STATUS_MSG = "Отменено"
_logger = logging.getLogger("w1x")


def close_stream_quietly(stream: Any) -> None:
    """Close a pull stream without letting transport errors escape cleanup/abort."""
    if stream is None:
        return
    close = getattr(stream, "close", None)
    if callable(close):
        try:
            close()
        except Exception as err:
            _logger.debug("Failed to close Ollama pull stream cleanly: %s", err)


class DownloadTask:
    """Download state for a single Ollama model."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self.status = "queued"
        self.completed_bytes = 0
        self.total_bytes = 0
        self.percentage = 0.0
        self.speed = "0.0 MB/s"
        self.status_msg = "В очереди"
        self.error_msg = ""
        self.cancelled = False

    @property
    def error(self) -> str:
        return self.error_msg


def safe_nonneg_int(raw: Any) -> int:
    """Convert numeric stream progress values to non-negative ints safely."""
    if raw is None or isinstance(raw, bool):
        return 0
    if isinstance(raw, float) and not math.isfinite(raw):
        return 0
    try:
        return max(0, int(raw))
    except (TypeError, ValueError, OverflowError):
        return 0


def extract_pull_chunk(chunk: Any) -> tuple[str, int, int]:
    """Safely extract (status, completed, total) from an ollama.pull chunk."""
    raw_status = getattr(chunk, "status", None)
    if raw_status is None and isinstance(chunk, dict):
        raw_status = chunk.get("status")
    status = str(raw_status or "")

    raw_completed = getattr(chunk, "completed", None)
    if raw_completed is None and isinstance(chunk, dict):
        raw_completed = chunk.get("completed")
    raw_total = getattr(chunk, "total", None)
    if raw_total is None and isinstance(chunk, dict):
        raw_total = chunk.get("total")
    return status, safe_nonneg_int(raw_completed), safe_nonneg_int(raw_total)


def normalize_tag(name: str) -> str:
    """Ensure model tags include an explicit tag suffix (defaulting to :latest)."""
    name = name.strip()
    return name if ":" in name else f"{name}:latest"


def dedupe_model_names(model_names: list[str]) -> list[str]:
    """Deduplicate model names preserving first occurrence and normalizing :latest."""
    ordered_names: list[str] = []
    seen_tags: set[str] = set()
    for raw in model_names:
        clean = raw.strip()
        if not clean:
            continue
        norm = normalize_tag(clean)
        if norm not in seen_tags:
            seen_tags.add(norm)
            ordered_names.append(clean)
    return ordered_names

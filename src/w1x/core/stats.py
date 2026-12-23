"""Generation and tool telemetry collection and aggregation."""
from __future__ import annotations

import math
import time
from typing import Any

from ..types import SessionTotals, StatsRecord


def format_duration(nanoseconds: int | float | None) -> str:
    """Format a duration from nanoseconds into a human-readable string."""
    if (
        nanoseconds is None
        or isinstance(nanoseconds, bool)
        or not math.isfinite(nanoseconds)
        or nanoseconds < 0
    ):
        return "—"
    if nanoseconds < 1_000_000:
        return "<1 мс"
    ms = round(nanoseconds / 1_000_000)
    if ms < 1000:
        return f"{ms} мс"
    seconds = nanoseconds / 1_000_000_000
    return f"{seconds:.2f} с"


def _safe_nonneg_metric(raw: Any) -> int:
    if raw is None or isinstance(raw, bool):
        return 0
    if isinstance(raw, float) and not math.isfinite(raw):
        return 0
    try:
        return max(0, int(raw))
    except (TypeError, ValueError, OverflowError):
        return 0


def collect_stats(response: Any) -> StatsRecord | None:
    """Extract token counts and speed metrics from an Ollama response."""
    if response is None:
        return None
    prompt_tokens = _safe_nonneg_metric(getattr(response, "prompt_eval_count", None))
    output_tokens = _safe_nonneg_metric(getattr(response, "eval_count", None))
    eval_duration = _safe_nonneg_metric(getattr(response, "eval_duration", None))
    speed = (
        output_tokens / (eval_duration / 1_000_000_000)
        if output_tokens > 0 and eval_duration > 0
        else 0.0
    )
    record: StatsRecord = {
        "source": "model",
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "total_tokens": prompt_tokens + output_tokens,
        "total_duration": getattr(response, "total_duration", None),
        "load_duration": getattr(response, "load_duration", None),
        "prompt_duration": getattr(response, "prompt_eval_duration", None),
        "eval_duration": eval_duration,
        "speed": speed,
    }
    done_reason = getattr(response, "done_reason", None)
    if isinstance(done_reason, str) and done_reason:
        record["done_reason"] = done_reason
        if done_reason.lower() == "length":
            record["truncated"] = True
    return record


def direct_tool_stats(tool_name: str, started_ns: int) -> StatsRecord:
    """Build telemetry stats for a direct tool reply without LLM."""
    duration_ns = time.perf_counter_ns() - started_ns
    return {
        "source": "direct_tool",
        "tool_name": tool_name,
        "prompt_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "total_duration": duration_ns,
        "load_duration": 0,
        "prompt_duration": 0,
        "eval_duration": duration_ns,
        "speed": 0.0,
    }


def merge_stats(
    aggregate: StatsRecord | None,
    step_stats: StatsRecord | None,
) -> StatsRecord | None:
    """Merge telemetry statistics across multiple generation/tool rounds."""
    if step_stats is None:
        return dict(aggregate) if aggregate is not None else None  # type: ignore[return-value]
    if aggregate is None:
        return dict(step_stats)  # type: ignore[return-value]

    merged: StatsRecord = dict(aggregate)  # type: ignore[assignment]
    merged["prompt_tokens"] = (
        (merged.get("prompt_tokens") or 0)
        + (step_stats.get("prompt_tokens") or 0)
    )
    merged["output_tokens"] = (
        (merged.get("output_tokens") or 0)
        + (step_stats.get("output_tokens") or 0)
    )
    merged["total_tokens"] = (
        (merged.get("prompt_tokens") or 0)
        + (merged.get("output_tokens") or 0)
    )
    merged["eval_duration"] = (
        (merged.get("eval_duration") or 0)
        + (step_stats.get("eval_duration") or 0)
    )
    if step_stats.get("load_duration") is not None:
        merged["load_duration"] = (
            (merged.get("load_duration") or 0)
            + (step_stats.get("load_duration") or 0)
        )
    if step_stats.get("prompt_duration") is not None:
        merged["prompt_duration"] = (
            (merged.get("prompt_duration") or 0)
            + (step_stats.get("prompt_duration") or 0)
        )
    done_reason = step_stats.get("done_reason")
    if done_reason:
        merged["done_reason"] = done_reason
    else:
        merged.pop("done_reason", None)
    if step_stats.get("truncated"):
        merged["truncated"] = True
    else:
        merged.pop("truncated", None)
    return merged


def finalize_stats(aggregate: StatsRecord | None, started_ns: int) -> StatsRecord | None:
    """Compute total response time and average token throughput."""
    if aggregate is None:
        return None
    total_duration = time.perf_counter_ns() - started_ns
    eval_duration = aggregate.get("eval_duration") or 0
    output_tokens = aggregate.get("output_tokens") or 0
    speed = (
        output_tokens / (eval_duration / 1_000_000_000)
        if output_tokens > 0 and eval_duration > 0
        else 0.0
    )
    aggregate["total_duration"] = total_duration
    aggregate["speed"] = speed
    return aggregate


def empty_totals() -> SessionTotals:
    """Create an empty session statistics accumulator."""
    return {
        "requests": 0,
        "prompt_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "total_duration": 0,
    }


def add_to_totals(totals: SessionTotals, stats: StatsRecord | None) -> None:
    """Accumulate one response's statistics into session totals."""
    if stats is None:
        return
    totals["requests"] += 1
    totals["prompt_tokens"] += stats.get("prompt_tokens") or 0
    totals["output_tokens"] += stats.get("output_tokens") or 0
    totals["total_tokens"] += stats.get("total_tokens") or 0
    totals["total_duration"] += stats.get("total_duration") or 0

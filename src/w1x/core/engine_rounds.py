"""Round state, tool batch execution, passthrough, and recovery logic for engine turns."""
from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from ..config import MAX_TOOL_ROUNDS
from ..tools.antigravity import AgyResult, agy_cancellation_scope, run_agy_task
from ..tools.datetime_tool import calculate_datetime
from ..tools.math_tool import calculate_expression
from ..tools.registry import DIRECT_PASSTHROUGH_TOOLS, execute_tool_call
from ..types import ChatMessage, StatsRecord
from .stats import finalize_stats
from .token_estimator import truncate_text_to_token_budget
from .turn_stream import StreamResult


class _RoundPresenter(Protocol):
    def notice(self, text: str) -> None: ...
    def tool_label(self, label: str) -> None: ...
    def assistant_label(self, label: str) -> None: ...
    def assistant_message(self, text: str) -> None: ...
    def passthrough_reply(self, answer: str, *, label: str = "Ответ ›") -> None: ...
    def run_with_spinner(
        self,
        label: str,
        action: Callable[[], Any],
        *,
        on_interrupt: Callable[[], None] | None = None,
    ) -> Any: ...
    def confirm_python(self, code: str, purpose: str, inputs: str) -> bool: ...
    def show_search_results(self, query: str, results: Sequence[Mapping[str, object]]) -> None: ...


@dataclass(slots=True)
class TurnState:
    """Mutable state for a single generation cycle across tool rounds."""

    model: str
    messages: Sequence[ChatMessage]
    think_mode: bool | str
    allow_antigravity: bool
    request_started_ns: int
    raw_last_user_text: str
    last_user_text: str
    working_messages: list[dict[str, Any]]
    presenter: _RoundPresenter
    num_ctx: int | None = None
    emitted_notices: set[str] = field(default_factory=set)
    aggregate_stats: StatsRecord | None = None
    tools_used: bool = False
    force_final_answer: bool = False
    followup_tool_functions: list[Callable[..., Any]] | None = None
    recovery_attempted: bool = False
    compact_tool_results: list[str] = field(default_factory=list)
    tool_rounds_used: int = 0

    def emit_notice(self, message: str) -> None:
        if message not in self.emitted_notices:
            self.emitted_notices.add(message)
            self.presenter.notice(message)


def latest_user_text(messages: Sequence[dict[str, Any]]) -> str:
    """Return the content of the most recent user message, or empty string."""
    return next(
        (
            str(item.get("content") or "")
            for item in reversed(messages)
            if item.get("role") == "user"
        ),
        "",
    )


def weak_tool_answer(text: str) -> bool:
    """Return True if the model answer is empty, a refusal, or an ESCALATE signal."""
    normalized = " ".join(text.lower().split())
    if not normalized or re.fullmatch(r"(?:пожалуйста[,\s]+)?escalate[!.]?", normalized):
        return True
    if re.search(r"^не\s+могу\s+подтвердить\b.{20,}", normalized):
        return False
    return bool(
        re.search(
            r"^(?:(?:к\s+сожалению|извините)[,\s]+)?(?:я\s+)?"
            r"(?:не\s+могу|не\s+удалось|не\s+получилось|"
            r"не\s+нашел|не\s+наш[её]л|не\s+вижу|нет\s+информации)",
            normalized,
        )
        or re.search(
            r"(?:поиск|инструмент)[^.!?\n]{0,80}(?:не\s+дал|не\s+вернул|не\s+помог|вернул\s+ошибк|завершился\s+с?\s*ошибк|выдал\s+ошибк)",
            normalized,
        )
    )


def escalate_weak_answer(
    last_user_text: str,
    answer: str,
    compact_tool_results: list[str],
    aggregate_stats: StatsRecord | None,
    request_started_ns: int,
    *,
    allow_antigravity: bool,
    presenter: _RoundPresenter,
) -> tuple[str, StatsRecord | None, bool]:
    """Escalate a question to Antigravity after a failed local recovery attempt."""
    if not allow_antigravity:
        return answer, finalize_stats(aggregate_stats, request_started_ns), False
    presenter.notice("Две локальные попытки не дали нормального ответа — ESCALATE")
    try:
        with agy_cancellation_scope() as (cancel_event, cancel_agy):
            escalated = presenter.run_with_spinner(
                "Antigravity думает...",
                lambda: (
                    AgyResult(ok=False, error="Antigravity отменена пользователем.", cancelled=True)
                    if cancel_event.is_set()
                    else run_agy_task(
                        last_user_text,
                        "\n\n".join(compact_tool_results)[-1200:],
                    )
                ),
                on_interrupt=cancel_agy,
            )
    except KeyboardInterrupt:
        return answer, finalize_stats(aggregate_stats, request_started_ns), True

    if escalated.trimmed:
        presenter.notice("Передаётся усечённый запрос в Antigravity (превышен лимит длины).")
    if not escalated.ok:
        presenter.notice(escalated.to_tool_text())
        failed_stats = finalize_stats(aggregate_stats, request_started_ns)
        if failed_stats is None:
            failed_stats = {"failed": True, "error_reason": "escalate_failed"}
        else:
            failed_stats["failed"] = True
            failed_stats["error_reason"] = "escalate_failed"
        return "", failed_stats, False

    presenter.assistant_label("Antigravity ›")
    presenter.assistant_message(escalated.text)
    return escalated.text, finalize_stats(aggregate_stats, request_started_ns), False


def _call_tool_name(call: Any) -> str:
    fn = getattr(call, "function", None)
    raw_name = getattr(fn, "name", None) if fn is not None else None
    return str(raw_name) if isinstance(raw_name, str) and raw_name else "unknown"


def execute_tool_batch(
    tool_calls: list[Any],
    working_messages: list[dict[str, Any]],
    compact_tool_results: list[str],
    *,
    allow_antigravity: bool,
    allowed_tools: Sequence[Callable[..., Any]] | None,
    presenter: _RoundPresenter,
) -> list[tuple[str, str]]:
    """Execute a batch of tool calls and record tool results in working history."""
    round_tool_results: list[tuple[str, str]] = []
    for call in tool_calls:
        tool_name = _call_tool_name(call)
        result = execute_tool_call(
            call,
            allow_antigravity=allow_antigravity,
            allowed_tools=allowed_tools,
            on_tool_label=presenter.tool_label,
            spinner_fn=presenter.run_with_spinner,
            confirm_python_fn=presenter.confirm_python,
            on_search_results=presenter.show_search_results,
        )
        round_tool_results.append((tool_name, result))
        compact_tool_results.append(f"{tool_name}: {result[:2200]}")
        working_messages.append(
            {
                "role": "tool",
                "tool_name": tool_name,
                "content": result,
            }
        )
    return round_tool_results


def build_round_instruction(
    tool_rounds_used: int, used_names: set[str]
) -> tuple[bool, list[Callable[..., Any]] | None, str]:
    """Determine follow-up tool allowance and synthesis instruction after a tool round."""
    if (
        tool_rounds_used >= MAX_TOOL_ROUNDS
        or "search_web" in used_names
        or "run_python_code" in used_names
        or "memory" in used_names
    ):
        followup_tools: list[Callable[..., Any]] | None = (
            [calculate_datetime, calculate_expression]
            if "search_web" in used_names and tool_rounds_used < MAX_TOOL_ROUNDS
            else None
        )
        tool_rule = (
            "При необходимости точного подсчёта допустимы только calculate_expression и calculate_datetime; "
            "повторный поиск и прочие инструменты не вызывай."
            if followup_tools
            else "Не вызывай никакие инструменты."
        )
        instruction = (
            "Теперь сформулируй итоговый, естественный и дружелюбный ответ для пользователя на основе полученных данных. "
            "Если использовалась память — ответь человеческим языком (например: 'Твоего хомяка зовут Ракета!'), без служебных маркеров. "
            "Если пользователь просил написать код — предоставь чистый код в блоке ```python ... ```. "
            + tool_rule
        )
        return True, followup_tools, instruction

    if tool_rounds_used == 1:
        return (
            False,
            None,
            "Проанализируй полученный результат. Если всё понятно — начни с прямого вывода и дай итоговый ответ.",
        )

    return (
        True,
        None,
        "Теперь ответь на исходный вопрос, используя результаты проверок выше. "
        "Начни с прямого вывода. Не вызывай никакие инструменты.",
    )


def _is_passthrough_error_text(result: str) -> bool:
    return result.startswith(("Ошибка", "Инструмент ", "ESCALATE_ERROR:"))


def _finalize_failed_stats(
    aggregate_stats: StatsRecord | None,
    request_started_ns: int,
    reason: str,
) -> StatsRecord:
    stats = finalize_stats(aggregate_stats, request_started_ns)
    if stats is None:
        return {"failed": True, "error_reason": reason}
    stats["failed"] = True
    stats["error_reason"] = reason
    return stats


def try_direct_passthrough(
    tool_rounds_used: int,
    round_tool_results: list[tuple[str, str]],
    aggregate_stats: StatsRecord | None,
    request_started_ns: int,
    *,
    allow_antigravity: bool,
    presenter: _RoundPresenter,
) -> tuple[str, StatsRecord | None, bool] | None:
    """Return a direct tool reply on round 1 when no LLM synthesis is required."""
    if not allow_antigravity and any(name == "ask_antigravity" for name, _ in round_tool_results):
        return None
    if not (
        tool_rounds_used == 1
        and round_tool_results
        and all(name in DIRECT_PASSTHROUGH_TOOLS for name, _ in round_tool_results)
    ):
        return None

    has_calc_error = any(
        name == "calculate_expression" and _is_passthrough_error_text(result)
        for name, result in round_tool_results
    )
    if has_calc_error:
        return None

    escalate_errors = [
        result
        for name, result in round_tool_results
        if name == "ask_antigravity" and result.startswith("ESCALATE_ERROR:")
    ]
    successful_results = [
        (name, result)
        for name, result in round_tool_results
        if not _is_passthrough_error_text(result)
    ]
    if escalate_errors:
        for err_msg in escalate_errors:
            presenter.notice(err_msg)
        if not successful_results:
            return "", _finalize_failed_stats(aggregate_stats, request_started_ns, "escalate_failed"), False
        answer = "\n\n".join(result for _, result in successful_results)
        presenter.passthrough_reply(answer, label="Ответ ›")
        return answer, finalize_stats(aggregate_stats, request_started_ns), False

    if not successful_results:
        return None

    answer = "\n\n".join(result for _, result in successful_results)
    label = (
        "Antigravity ›"
        if any(name == "ask_antigravity" for name, _ in successful_results)
        else "Ответ ›"
    )
    presenter.passthrough_reply(answer, label=label)
    return answer, finalize_stats(aggregate_stats, request_started_ns), False


def handle_stream_completion(
    state: TurnState,
    step: StreamResult,
    *,
    max_response_tokens: int | None = None,
) -> tuple[str, StatsRecord | None, bool] | None:
    """Validate stream completion and handle interruption or length truncation."""
    if step.interrupted:
        return step.answer, finalize_stats(state.aggregate_stats, state.request_started_ns), True

    if step.last_chunk is None or getattr(step.last_chunk, "done", None) is not True:
        raise RuntimeError(
            "Поток ответа Ollama оборвался до завершения (отсутствует done=True)."
        )
    done_reason = str(getattr(step.last_chunk, "done_reason", "") or "").lower()
    if done_reason != "length":
        return None
    if step.tool_calls:
        raise RuntimeError(
            "Генерация вызова инструмента была обрезана по лимиту длины (done_reason=length)."
        )

    limit_label = (
        f"({max_response_tokens} токенов)"
        if max_response_tokens is not None
        else "(MAX_RESPONSE_TOKENS)"
    )
    state.emit_notice(f"Ответ модели обрезан по лимиту длины {limit_label}.")
    trunc_suffix = "\n\n> ⚠️ Ответ модели обрезан по лимиту длины генерации."
    answer = step.answer
    if answer and not answer.endswith(trunc_suffix):
        answer += trunc_suffix
    elif not answer:
        answer = "> ⚠️ Ответ модели обрезан по лимиту длины генерации (пустой текст)."
    if state.aggregate_stats is None:
        state.aggregate_stats = {"done_reason": "length", "truncated": True}
    else:
        state.aggregate_stats["done_reason"] = "length"
        state.aggregate_stats["truncated"] = True
    if step.thinking or answer:
        state.working_messages.append(
            {"role": "assistant", "thinking": step.thinking, "content": answer, "tool_calls": []}
        )
    return answer, finalize_stats(state.aggregate_stats, state.request_started_ns), False


def handle_text_outcome(
    state: TurnState,
    step: StreamResult,
) -> tuple[str, StatsRecord | None, bool] | None:
    """Handle a completed text turn, triggering recovery or escalation on weak replies."""
    is_weak = weak_tool_answer(step.answer)
    should_recover = state.tools_used and is_weak and not state.recovery_attempted
    should_escalate = (
        state.allow_antigravity
        and state.tools_used
        and is_weak
        and state.recovery_attempted
    )
    if step.thinking or step.answer or step.tool_calls:
        state.working_messages.append(
            {
                "role": "assistant",
                "thinking": step.thinking,
                "content": step.answer,
                "tool_calls": step.tool_calls,
            }
        )
    if should_escalate:
        return escalate_weak_answer(
            state.last_user_text,
            step.answer,
            state.compact_tool_results,
            state.aggregate_stats,
            state.request_started_ns,
            allow_antigravity=state.allow_antigravity,
            presenter=state.presenter,
        )
    if should_recover:
        state.recovery_attempted = True
        state.force_final_answer = True
        state.followup_tool_functions = None
        recovery_prompt = (
            "Твой предыдущий ответ пустой или содержит отказ, хотя "
            "инструменты уже вернули полезные данные. Ответь по "
            "найденным данным прямо сейчас. Если информации точно "
            "нет, ответь одним словом: ESCALATE"
            if state.allow_antigravity
            else "Твой предыдущий ответ пустой или содержит отказ, хотя "
            "инструменты уже вернули полезные данные. Ответь по "
            "найденным данным прямо сейчас или честно укажи, каких "
            "данных не хватает."
        )
        state.working_messages.append({"role": "user", "content": recovery_prompt})
        return None

    answer = step.answer
    if not state.allow_antigravity and answer.strip().upper() == "ESCALATE":
        answer = "Не удалось получить достаточный ответ локально."
        state.presenter.notice(answer)
    return answer, finalize_stats(state.aggregate_stats, state.request_started_ns), False


def run_tool_round(
    state: TurnState,
    tool_calls: list[Any],
    active_tools: list[Callable[..., Any]] | None,
) -> tuple[str, StatsRecord | None, bool] | None:
    """Execute one round of tool calls and prepare the follow-up synthesis prompt."""
    state.tool_rounds_used += 1
    try:
        round_tool_results = execute_tool_batch(
            tool_calls,
            state.working_messages,
            state.compact_tool_results,
            allow_antigravity=state.allow_antigravity,
            allowed_tools=[] if active_tools is None else active_tools,
            presenter=state.presenter,
        )
    except KeyboardInterrupt:
        return (
            "Отменено пользователем.",
            finalize_stats(state.aggregate_stats, state.request_started_ns),
            True,
        )
    if any(not _is_passthrough_error_text(res) for _, res in round_tool_results):
        state.tools_used = True

    passthrough_result = try_direct_passthrough(
        state.tool_rounds_used,
        round_tool_results,
        state.aggregate_stats,
        state.request_started_ns,
        allow_antigravity=state.allow_antigravity,
        presenter=state.presenter,
    )
    if passthrough_result is not None:
        return passthrough_result

    used_names = {name for name, _ in round_tool_results}
    state.force_final_answer, state.followup_tool_functions, next_instruction = (
        build_round_instruction(state.tool_rounds_used, used_names)
    )
    question_summary, _ = truncate_text_to_token_budget(state.last_user_text, 120)
    state.working_messages.append(
        {"role": "user", "content": f"{next_instruction}\nИсходный вопрос: {question_summary}"}
    )
    return None


def finalize_tool_limit_reached(state: TurnState) -> tuple[str, StatsRecord | None, bool]:
    """Emit notice and return failed stats when MAX_TOOL_ROUNDS is exhausted."""
    answer = "Остановился: модель превысила лимит последовательных вызовов инструментов."
    state.presenter.notice(answer)
    final_stats = finalize_stats(state.aggregate_stats, state.request_started_ns)
    if final_stats is None:
        final_stats = {"failed": True, "error_reason": "tool_limit"}
    else:
        final_stats["failed"] = True
        final_stats["error_reason"] = "tool_limit"
    return answer, final_stats, False

"""Shared bounded subprocess execution and process-tree termination helpers."""
from __future__ import annotations

import os
import signal
import subprocess
import threading
from dataclasses import dataclass
from typing import Any, Literal

KeepMode = Literal["head", "tail"]


@dataclass(frozen=True, slots=True)
class BoundedSubprocessResult:
    """Bounded decoded output and completion status for a subprocess."""

    returncode: int | None
    stdout: str
    stderr: str
    timed_out: bool = False
    stdout_truncated: bool = False
    stderr_truncated: bool = False


def kill_process_tree(process: Any) -> None:
    """Terminate a process together with any spawned child process tree."""
    pid = getattr(process, "pid", None)
    if os.name == "nt" and isinstance(pid, int) and pid > 0:
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3,
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (OSError, subprocess.SubprocessError):
            pass
    elif os.name != "nt" and isinstance(pid, int) and pid > 0:
        try:
            getpgid_fn = getattr(os, "getpgid", None)
            killpg_fn = getattr(os, "killpg", None)
            if callable(getpgid_fn) and callable(killpg_fn):
                killpg_fn(getpgid_fn(pid), getattr(signal, "SIGKILL", signal.SIGTERM))
        except OSError:
            pass
    try:
        process.kill()
    except OSError:
        pass


def _decode_chunk(raw: bytes | str | None) -> str:
    if raw is None:
        return ""
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="replace")
    return raw


def _trim_collected_str(text: str, max_bytes: int, keep: KeepMode) -> tuple[str, bool]:
    encoded = text.encode("utf-8", errors="replace")
    if len(encoded) <= max_bytes:
        return text, False
    sliced = encoded[:max_bytes] if keep == "head" else encoded[-max_bytes:]
    return sliced.decode("utf-8", errors="replace"), True


def _append_bounded(buf: bytearray, data: bytes, max_bytes: int, keep: KeepMode) -> bool:
    if keep == "head":
        remaining = max_bytes - len(buf)
        if remaining <= 0:
            return True
        buf.extend(data[:remaining])
        return len(data) > remaining
    buf.extend(data)
    if len(buf) > max_bytes:
        del buf[:-max_bytes]
        return True
    return False


def _drain_pipe(
    pipe: Any,
    max_bytes: int,
    keep: KeepMode,
    holder: list[Any],
) -> None:
    buf = bytearray()
    truncated = False
    try:
        while True:
            chunk = pipe.read(8192)
            if not chunk:
                break
            data = chunk if isinstance(chunk, bytes) else str(chunk).encode("utf-8", errors="replace")
            if _append_bounded(buf, data, max_bytes, keep):
                truncated = True
    except (OSError, ValueError):
        pass
    finally:
        try:
            pipe.close()
        except (OSError, ValueError):
            pass
    holder[0] = bytes(buf).decode("utf-8", errors="replace")
    holder[1] = truncated


def _write_stdin(pipe: Any, payload: bytes) -> None:
    try:
        pipe.write(payload)
        pipe.flush()
    except (OSError, ValueError):
        pass
    finally:
        try:
            pipe.close()
        except (OSError, ValueError):
            pass


def _wait_and_stop_on_timeout(process: Any, timeout: float) -> bool:
    try:
        process.wait(timeout=timeout)
        return False
    except subprocess.TimeoutExpired:
        kill_process_tree(process)
        try:
            process.wait(timeout=2)
        except (OSError, subprocess.SubprocessError):
            pass
        return True


def _communicate_fallback(
    process: Any,
    *,
    timeout: float,
    max_stdout_bytes: int,
    max_stderr_bytes: int,
    stdout_keep: KeepMode,
    stderr_keep: KeepMode,
    stdin_bytes: bytes | None,
) -> BoundedSubprocessResult:
    try:
        raw_out, raw_err = process.communicate(input=stdin_bytes, timeout=timeout) if stdin_bytes is not None else process.communicate(timeout=timeout)
        out_text, out_trunc = _trim_collected_str(_decode_chunk(raw_out), max_stdout_bytes, stdout_keep)
        err_text, err_trunc = _trim_collected_str(_decode_chunk(raw_err), max_stderr_bytes, stderr_keep)
        return BoundedSubprocessResult(
            returncode=process.returncode,
            stdout=out_text,
            stderr=err_text,
            timed_out=False,
            stdout_truncated=out_trunc,
            stderr_truncated=err_trunc,
        )
    except subprocess.TimeoutExpired as exc:
        kill_process_tree(process)
        try:
            process.communicate(timeout=2)
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
        out_text, out_trunc = _trim_collected_str(_decode_chunk(exc.stdout), max_stdout_bytes, stdout_keep)
        err_text, err_trunc = _trim_collected_str(_decode_chunk(exc.stderr), max_stderr_bytes, stderr_keep)
        return BoundedSubprocessResult(
            returncode=process.returncode,
            stdout=out_text,
            stderr=err_text,
            timed_out=True,
            stdout_truncated=out_trunc,
            stderr_truncated=err_trunc,
        )


def communicate_bounded(
    process: Any,
    *,
    timeout: float,
    max_stdout_bytes: int,
    max_stderr_bytes: int,
    stdout_keep: KeepMode = "head",
    stderr_keep: KeepMode = "tail",
    stdin_bytes: bytes | None = None,
) -> BoundedSubprocessResult:
    """Wait for a subprocess while capping captured stdout and stderr in memory."""
    stdout_pipe = getattr(process, "stdout", None)
    stderr_pipe = getattr(process, "stderr", None)
    if stdout_pipe is None and stderr_pipe is None:
        return _communicate_fallback(
            process,
            timeout=timeout,
            max_stdout_bytes=max_stdout_bytes,
            max_stderr_bytes=max_stderr_bytes,
            stdout_keep=stdout_keep,
            stderr_keep=stderr_keep,
            stdin_bytes=stdin_bytes,
        )

    out_holder: list[Any] = ["", False]
    err_holder: list[Any] = ["", False]
    threads: list[threading.Thread] = []
    stdin_pipe = getattr(process, "stdin", None)
    if stdin_pipe is not None and stdin_bytes is not None:
        t_in = threading.Thread(target=_write_stdin, args=(stdin_pipe, stdin_bytes), daemon=True)
        t_in.start()
        threads.append(t_in)
    if stdout_pipe is not None:
        t_out = threading.Thread(target=_drain_pipe, args=(stdout_pipe, max_stdout_bytes, stdout_keep, out_holder), daemon=True)
        t_out.start()
        threads.append(t_out)
    if stderr_pipe is not None:
        t_err = threading.Thread(target=_drain_pipe, args=(stderr_pipe, max_stderr_bytes, stderr_keep, err_holder), daemon=True)
        t_err.start()
        threads.append(t_err)

    timed_out = _wait_and_stop_on_timeout(process, timeout)
    for t in threads:
        t.join(timeout=2.0)

    return BoundedSubprocessResult(
        returncode=process.returncode,
        stdout=out_holder[0],
        stderr=err_holder[0],
        timed_out=timed_out,
        stdout_truncated=bool(out_holder[1]),
        stderr_truncated=bool(err_holder[1]),
    )

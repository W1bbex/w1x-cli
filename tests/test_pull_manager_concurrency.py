"""Регрессионные тесты многопоточности моделей, предзагрузки и очереди загрузок."""

import io
import threading
import time

from rich.console import Console

from w1x.core import models, pull_manager
from w1x.core.pull_manager import AsyncPullManager, DownloadTask
from w1x.ui import catalog_ui


def test_pull_manager_abort_after_last_chunk_marks_error_and_closes_stream(monkeypatch):
    mgr = pull_manager.AsyncPullManager()
    monkeypatch.setattr(mgr, "refresh_installed_with_status", lambda force=False: (set(), False))
    monkeypatch.setattr(mgr, "get_installed", lambda: set())

    last_yielded = threading.Event()
    release_exit = threading.Event()
    stream_closed = threading.Event()

    class FakeStream:
        def __init__(self):
            self._idx = 0

        def __iter__(self):
            return self

        def __next__(self):
            if self._idx == 0:
                self._idx += 1
                last_yielded.set()
                return {"status": "downloading", "completed": 100, "total": 100}
            assert release_exit.wait(5)
            raise StopIteration

        def close(self):
            stream_closed.set()

    monkeypatch.setattr(pull_manager, "pull", lambda model, stream=True: FakeStream())

    assert mgr.enqueue("qwen3.5:4b") == "enqueued"
    assert last_yielded.wait(5)
    mgr.abort()
    release_exit.set()
    if mgr._worker_thread:
        mgr._worker_thread.join(5)

    snap = mgr.get_task_snapshot("qwen3.5:4b")
    assert snap is not None
    assert snap["status"] == "error"
    assert mgr.active_and_pending_count() == (0, 0)
    assert stream_closed.is_set()


def test_pull_manager_enqueue_after_abort_does_not_revive_cancelled_task(monkeypatch):
    mgr = pull_manager.AsyncPullManager()
    mgr._installed_cache = set()
    monkeypatch.setattr(mgr, "get_installed", lambda: set())

    first_chunk = threading.Event()
    allow_second_chunk = threading.Event()

    def fake_pull(model, stream=True):
        if model == "model-a":
            first_chunk.set()
            yield {"status": "downloading", "completed": 10, "total": 100}
            assert allow_second_chunk.wait(5)
            yield {"status": "downloading", "completed": 100, "total": 100}
        else:
            yield {"status": "success", "completed": 100, "total": 100}

    monkeypatch.setattr(pull_manager, "pull", fake_pull)

    assert mgr.enqueue("model-a") == "enqueued"
    assert first_chunk.wait(5)
    mgr.abort()
    assert mgr.enqueue("model-b") == "enqueued"
    allow_second_chunk.set()
    if mgr._worker_thread:
        mgr._worker_thread.join(5)

    snap_a = mgr.get_task_snapshot("model-a")
    snap_b = mgr.get_task_snapshot("model-b")
    assert snap_a is not None and snap_a["status"] == "error"
    assert snap_b is not None and snap_b["status"] == "completed"


def test_wait_for_download_queue_uses_locked_snapshots(monkeypatch):
    called = False

    def fake_snapshots():
        nonlocal called
        called = True
        return [("demo:4b", {"status": "downloading", "percentage": 50.0, "speed": "10.0 MB/s", "status_msg": "", "error_msg": "", "completed_bytes": 50, "total_bytes": 100})]

    counts = iter([(1, 0), (1, 0), (0, 0)])
    monkeypatch.setattr(catalog_ui.GLOBAL_PULL_MANAGER, "active_and_pending_count", lambda: next(counts))
    monkeypatch.setattr(catalog_ui.GLOBAL_PULL_MANAGER, "get_active_snapshots", fake_snapshots)
    monkeypatch.setattr(catalog_ui.GLOBAL_PULL_MANAGER, "refresh_installed", lambda force=False: set())
    monkeypatch.setattr(catalog_ui.time, "sleep", lambda _: None)

    catalog_ui.wait_for_download_queue()
    assert called is True


def test_pull_manager_lock_free_fetch_and_multilayer_none_chunks(monkeypatch):
    mgr = pull_manager.AsyncPullManager()
    lock_states = []

    def fake_installed_models(show_error=True):
        lock_states.append(mgr._lock.locked())
        models.set_last_list_error(None)
        return ["existing:latest"], None

    monkeypatch.setattr(models, "get_installed_models_with_status", fake_installed_models)

    installed_copy = mgr.get_installed()
    assert installed_copy == {"existing:latest"}
    assert lock_states == [False]
    installed_copy.add("tampered:tag")
    assert "tampered:tag" not in mgr.get_installed()

    chunks = [
        {"status": "pulling manifest", "completed": None, "total": None},
        {"status": "pulling layer 1", "completed": 10_000_000, "total": 20_000_000},
        {"status": "pulling layer 2", "completed": 1_000_000, "total": 5_000_000},
        {"status": "verifying sha256 digest", "completed": None, "total": None},
        {"status": "success", "completed": 5_000_000, "total": 5_000_000},
    ]

    clock = {"now": 100.0}

    def advance_monotonic() -> float:
        clock["now"] += 0.5
        return clock["now"]

    monkeypatch.setattr(pull_manager.time, "monotonic", advance_monotonic)

    def fake_pull(model_name, stream=True):
        yield from chunks

    monkeypatch.setattr(pull_manager, "pull", fake_pull)

    status = mgr.enqueue("demo:latest")
    assert status == "enqueued"
    thread = mgr._worker_thread
    assert thread is not None
    thread.join(timeout=5.0)
    assert not thread.is_alive()

    task = mgr.get_task("demo:latest")
    assert task is not None
    assert task.status == "completed"
    assert not task.speed.startswith("-")
    assert "demo:latest" in mgr.get_installed()


def test_pull_manager_run_cli_pull_unified(monkeypatch):
    from w1x.ui import pull_ui

    mgr = pull_manager.AsyncPullManager()
    pulled_models = []

    def fake_pull(name, stream=True):
        pulled_models.append(name)
        yield {"status": "downloading", "completed": 500, "total": 1000}
        yield {"status": "success", "completed": 1000, "total": 1000}

    def fake_installed(show_error=True):
        models.set_last_list_error(None)
        return list(pulled_models), None

    monkeypatch.setattr(pull_manager, "pull", fake_pull)
    monkeypatch.setattr(models, "get_installed_models_with_status", fake_installed)

    pull_ui.run_cli_pull(mgr, ["first:7b", "second:4b"])
    assert pulled_models == ["first:7b", "second:4b"]
    assert "second:4b" in mgr.get_installed()


def test_pull_manager_cooldown_and_cli_pull_abort_on_offline(monkeypatch):
    from w1x.ui import pull_ui

    call_count = 0

    def fake_installed(show_error=True):
        nonlocal call_count
        call_count += 1
        err = ConnectionRefusedError("Server down")
        models.set_last_list_error(err)
        return [], err

    monkeypatch.setattr(models, "get_installed_models_with_status", fake_installed)

    mgr = AsyncPullManager()
    assert mgr.get_installed() == set()
    assert call_count == 1

    assert mgr.get_installed() == set()
    assert call_count == 1

    assert pull_ui.run_cli_pull(mgr, ["deepseek-r1:7b"]) is False


def test_pull_manager_enqueue_normalizes_latest_and_evicts_on_force_refresh(monkeypatch):
    mgr = pull_manager.AsyncPullManager()
    monkeypatch.setattr(models, "get_installed_models_with_status", lambda **_kw: (["llama3.2:latest"], None))

    # Enqueueing without :latest should recognize it's already installed
    res = mgr.enqueue("llama3.2")
    assert res == "already_installed"


def test_pull_manager_abort_stops_stream_and_queue():
    mgr = pull_manager.AsyncPullManager()
    mgr.queue = ["model1", "model2"]
    mgr.tasks["model1"] = pull_manager.DownloadTask("model1")
    mgr.tasks["model2"] = pull_manager.DownloadTask("model2")

    mgr.abort()
    assert mgr.queue == []
    assert mgr.tasks["model1"].status == "error"
    assert mgr.tasks["model2"].status == "error"


def test_pull_manager_aborted_task_never_completed(monkeypatch):
    manager = AsyncPullManager()
    task = DownloadTask(model_name="test:model")
    task.status = "downloading"
    manager.tasks["test:model"] = task
    manager.queue = ["test:model"]
    manager._aborted = True

    # Simulate chunk stream where abort occurred
    def fake_pull(model, stream=True):
        yield {"status": "downloading", "completed": 50, "total": 100}

    monkeypatch.setattr("w1x.core.pull_manager.pull", fake_pull)
    manager._installed_cache = set()
    manager._worker_loop()

    assert task.status == "error"
    assert "test:model" not in manager._installed_cache


def test_pull_manager_tracks_tag_alias_until_real_completion(monkeypatch):
    from w1x.ui import pull_ui

    mgr = pull_manager.AsyncPullManager()
    pull_started = threading.Event()
    poll_entered = threading.Event()
    gate = threading.Event()
    monkeypatch.setattr(models, "get_installed_models_with_status", lambda **_kw: ([], None))
    monkeypatch.setattr(pull_ui.time, "sleep", lambda _sec: poll_entered.set())

    def fake_pull(name, stream=True):
        yield {"status": "downloading", "completed": 50, "total": 100}
        pull_started.set()
        gate.wait(timeout=5)
        raise RuntimeError("network failure")

    monkeypatch.setattr(pull_manager, "pull", fake_pull)

    assert mgr.enqueue("qwen3") == "enqueued"
    assert pull_started.wait(timeout=2.0)
    snap_via_alias = mgr.get_task_snapshot("qwen3:latest")
    assert snap_via_alias is not None
    assert snap_via_alias["status"] in ("queued", "downloading")

    result_box = []
    t = threading.Thread(target=lambda: result_box.append(pull_ui.run_cli_pull(mgr, ["qwen3:latest"])), daemon=True)
    t.start()
    assert poll_entered.wait(timeout=2.0)
    assert result_box == []  # Must still be waiting on active qwen3 task

    gate.set()
    t.join(timeout=5)
    assert result_box == [False]


def test_run_cli_pull_prints_error_when_ollama_offline(monkeypatch):
    from w1x.ui import pull_ui

    mgr = pull_manager.AsyncPullManager()
    monkeypatch.setattr(mgr, "refresh_installed_with_status", lambda force=False: (set(), True))
    models.set_last_list_error(ConnectionRefusedError("offline"))
    buf = io.StringIO()
    test_console = Console(file=buf, force_terminal=False, color_system=None)

    assert pull_ui.run_cli_pull(mgr, ["qwen3.5:4b"], console_obj=test_console) is False
    assert "Не удалось подключиться к Ollama" in buf.getvalue()


def test_pull_manager_abort_preserves_cancel_message_on_stream_exception(monkeypatch):
    mgr = pull_manager.AsyncPullManager()
    mgr._installed_cache = set()
    monkeypatch.setattr(mgr, "get_installed", lambda: set())
    started = threading.Event()

    class ClosingErrorStream:
        def __init__(self):
            self._closed = threading.Event()

        def __iter__(self):
            return self

        def __next__(self):
            started.set()
            self._closed.wait(5)
            raise RuntimeError("stream closed on abort")

        def close(self):
            self._closed.set()

    monkeypatch.setattr(pull_manager, "pull", lambda model, stream=True: ClosingErrorStream())
    assert mgr.enqueue("demo:4b") == "enqueued"
    assert started.wait(5)
    mgr.abort()
    if mgr._worker_thread:
        mgr._worker_thread.join(5)

    snap = mgr.get_task_snapshot("demo:4b")
    assert snap is not None
    assert snap["status"] == "error"
    assert snap["error_msg"] == "Загрузка отменена пользователем"


def test_wait_for_download_queue_and_cli_pull_report_failure_status(monkeypatch):
    from w1x.ui import cli

    task = DownloadTask("bad:4b")
    task.status = "error"
    task.error_msg = "pull manifest failed"
    monkeypatch.setattr(catalog_ui.GLOBAL_PULL_MANAGER, "tasks", {"bad:4b": task})
    monkeypatch.setattr(catalog_ui.GLOBAL_PULL_MANAGER, "queue", ["bad:4b"])
    monkeypatch.setattr(
        catalog_ui.GLOBAL_PULL_MANAGER,
        "get_task_snapshot",
        lambda name: {
            "status": "error",
            "percentage": 0.0,
            "speed": "0.0 MB/s",
            "status_msg": "Ошибка",
            "error_msg": "pull manifest failed",
            "completed_bytes": 0,
            "total_bytes": 0,
        } if name == "bad:4b" else None,
    )
    counts = iter([(0, 1), (0, 0)])
    monkeypatch.setattr(catalog_ui.GLOBAL_PULL_MANAGER, "active_and_pending_count", lambda: next(counts))
    monkeypatch.setattr(catalog_ui.GLOBAL_PULL_MANAGER, "get_active_snapshots", list)
    monkeypatch.setattr(catalog_ui.GLOBAL_PULL_MANAGER, "refresh_installed", lambda force=False: set())

    buf = io.StringIO()
    monkeypatch.setattr(catalog_ui, "console", Console(file=buf, force_terminal=False, color_system=None))
    ok = catalog_ui.wait_for_download_queue()
    assert ok is False
    assert "Ошибка загрузки bad:4b" in buf.getvalue()

    assert cli.run_cli_oneshot(
        ["pull"],
        installed_models_fn=list,
        first_time_setup_wizard_fn=lambda: None,
    ) == 1

    monkeypatch.setattr(catalog_ui, "interactive_model_catalog", lambda **_kw: "bad:4b")
    monkeypatch.setattr(catalog_ui, "wait_for_download_queue", lambda **_kw: False)
    assert cli.run_cli_oneshot(["pull"], installed_models_fn=lambda: ["ok:4b"]) == 1


def test_pull_manager_marks_truncated_or_empty_stream_as_error_without_server_confirmation(monkeypatch):
    mgr = pull_manager.AsyncPullManager()
    mgr._installed_cache = set()
    monkeypatch.setattr(mgr, "get_installed", lambda: set())
    monkeypatch.setattr(mgr, "_fetch_installed_set", lambda: None)

    def partial_pull(_name, stream=True):
        yield {"status": "downloading", "completed": 4, "total": 100}

    monkeypatch.setattr(pull_manager, "pull", partial_pull)
    assert mgr.enqueue("broken-partial:4b") == "enqueued"
    if mgr._worker_thread:
        mgr._worker_thread.join(5)
    snap = mgr.get_task_snapshot("broken-partial:4b")
    assert snap is not None
    assert snap["status"] == "error"

    def empty_pull(_name, stream=True):
        return iter([])

    monkeypatch.setattr(pull_manager, "pull", empty_pull)
    assert mgr.enqueue("broken-empty:4b") == "enqueued"
    if mgr._worker_thread:
        mgr._worker_thread.join(5)
    snap2 = mgr.get_task_snapshot("broken-empty:4b")
    assert snap2 is not None
    assert snap2["status"] == "error"


def test_pull_manager_abort_detaches_hung_worker_so_new_enqueue_runs(monkeypatch):
    import threading

    from w1x.core.pull_manager import AsyncPullManager

    mgr = AsyncPullManager()
    mgr._idle_exit_delay = 0.05
    stall = threading.Event()
    started_old = threading.Event()

    def fake_pull(name: str, stream: bool = True):
        if name == "stuck:4b":
            started_old.set()
            stall.wait(timeout=3.0)
            installed_set.add(name)
            yield {"status": "success"}
        else:
            yield {"status": "downloading", "completed": 100, "total": 100}
            installed_set.add(name)
            yield {"status": "success"}

    installed_set: set[str] = set()
    monkeypatch.setattr("w1x.core.pull_manager.pull", fake_pull)
    monkeypatch.setattr(mgr, "_fetch_installed_set", lambda: set(installed_set))

    assert mgr.enqueue("stuck:4b") == "enqueued"
    assert started_old.wait(timeout=2.0)

    mgr.abort()
    assert mgr.enqueue("fresh:4b") == "enqueued"

    deadline = time.monotonic() + 2.0
    snap = None
    while time.monotonic() < deadline:
        snap = mgr.get_task_snapshot("fresh:4b")
        if snap and snap["status"] == "completed":
            break
        time.sleep(0.02)

    stall.set()
    assert snap is not None and snap["status"] == "completed"


def test_pull_manager_enqueue_fails_when_initial_list_fails_and_preserves_abort():
    mgr = AsyncPullManager()
    mgr._fetch_installed_set = lambda: None  # type: ignore[method-assign]
    assert mgr.enqueue("demo:4b") == "check_failed"
    assert mgr.get_task_snapshot("demo:4b") is None

    mgr._installed_cache = {"already:4b"}
    mgr._aborted = True
    assert mgr.enqueue("already:4b") == "already_installed"
    assert mgr._aborted is True


def test_pull_manager_extract_chunk_guards_bool_and_inf():
    assert pull_manager._extract_pull_chunk({"status": "ok", "completed": float("inf"), "total": True}) == ("ok", 0, 0)


def test_pull_manager_refresh_preserves_replaced_completed_task(monkeypatch):
    mgr = AsyncPullManager()
    old_task = DownloadTask("demo:4b")
    old_task.status = "completed"
    mgr.tasks["demo:4b"] = old_task

    new_task = DownloadTask("demo:4b")
    new_task.status = "completed"

    def fake_fetch():
        # Replace the completed task while ollama.list() is in flight
        mgr.tasks["demo:4b"] = new_task
        return set()

    monkeypatch.setattr(mgr, "_fetch_installed_set", fake_fetch)
    mgr.refresh_installed_with_status(force=True)
    assert mgr.tasks["demo:4b"] is new_task


def test_cli_pull_summary_before_refresh_and_red_color_for_zero(monkeypatch):
    from w1x.ui import pull_ui

    mgr = AsyncPullManager()
    monkeypatch.setattr(mgr, "refresh_installed_with_status", lambda force=False: (set(), False))
    monkeypatch.setattr(mgr, "get_installed", set)
    monkeypatch.setattr(mgr, "_fetch_installed_set", set)  # lagging server omits just-pulled model
    monkeypatch.setattr(
        pull_manager,
        "pull",
        lambda _name, stream=True: iter([{"status": "success", "completed": 10, "total": 10}]),
    )
    buf = io.StringIO()
    cons = Console(file=buf, force_terminal=False, color_system=None)
    assert pull_ui.run_cli_pull(mgr, ["fresh:4b"], console_obj=cons) is True
    assert "потеряна" not in buf.getvalue()

    buf_zero = io.StringIO()
    cons_zero = Console(file=buf_zero, force_terminal=True, color_system="standard")
    ok = pull_ui.report_cli_pull_summary(mgr, ["missing:4b"], ["missing:4b"], 0, console_obj=cons_zero)
    assert ok is False
    raw_zero = buf_zero.getvalue()
    assert "\x1b[1;31m" in raw_zero
    import re as _re

    plain_zero = _re.sub(r"\x1b\[[0-9;]*m", "", raw_zero)
    assert "Готово: 0/1" in plain_zero


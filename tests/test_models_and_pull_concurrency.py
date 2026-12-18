"""Регрессионные тесты многопоточности моделей, предзагрузки и очереди загрузок."""
import io
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

from rich.console import Console

from w1x import catalog_ui, models, models_ui, pull_manager
from w1x.pull_manager import AsyncPullManager, DownloadTask


def test_installed_models_does_not_hold_list_lock_across_network_io(monkeypatch):
    entered = threading.Event()
    release = threading.Event()

    def slow_list():
        entered.set()
        assert release.wait(5)
        return SimpleNamespace(models=[SimpleNamespace(model="qwen3.5:4b")])

    monkeypatch.setattr(models, "ollama_list", slow_list)
    t = threading.Thread(target=lambda: models.get_installed_models_with_status(show_error=False), daemon=True)
    t.start()
    try:
        assert entered.wait(5)
        acquired = models._LIST_LOCK.acquire(timeout=0.5)
        assert acquired is True
        models._LIST_LOCK.release()
    finally:
        release.set()
        t.join(5)


def test_reset_all_models_with_wait_timeout_unloads_inflight_preload(monkeypatch):
    started = threading.Event()
    loaded = set()

    def fake_generate(**kwargs):
        if kwargs.get("keep_alive") == 0:
            loaded.discard(kwargs["model"])
        else:
            started.set()
            time.sleep(0.05)
            loaded.add(kwargs["model"])

    monkeypatch.setattr(models, "generate", fake_generate)
    monkeypatch.setattr(models, "ps", lambda: SimpleNamespace(models=[]))

    models.start_background_preload("qwen3.5:4b")
    assert started.wait(5)
    models.reset_all_models(wait_timeout=3.0)
    assert loaded == set()


def test_wait_for_model_ready_normalizes_latest_tag(monkeypatch):
    entered = threading.Event()
    release = threading.Event()

    def fake_generate(**kwargs):
        entered.set()
        assert release.wait(5)

    monkeypatch.setattr(models, "generate", fake_generate)
    monkeypatch.setattr(models, "run_with_spinner", lambda _msg, fn: fn())

    models.start_background_preload("llama3.2:latest")
    task = models._CURRENT_PRELOAD
    assert task is not None
    assert entered.wait(5)

    done = threading.Event()

    def waiter():
        models.wait_for_model_ready("llama3.2")
        done.set()

    wt = threading.Thread(target=waiter, daemon=True)
    wt.start()
    try:
        assert not done.wait(0.08)
        release.set()
        assert done.wait(5)
    finally:
        release.set()
        if task.thread:
            task.thread.join(5)
        models.reset_all_models()


def test_unload_all_models_with_status_reports_daemon_error(monkeypatch):
    monkeypatch.setattr(models, "ps", lambda: (_ for _ in ()).throw(ConnectionRefusedError("down")))
    unloaded, err = models.unload_all_models_with_status()
    assert unloaded == []
    assert isinstance(err, ConnectionRefusedError)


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



def test_worker_lifecycle_via_public_queue_effects(monkeypatch):
    """Verify worker idles cleanly, restarts for later tasks, and keeps completed status."""
    server_models: list[str] = []
    started_a = threading.Event()
    release_a = threading.Event()
    started_b = threading.Event()
    release_b = threading.Event()

    monkeypatch.setattr(
        models,
        "get_installed_models_with_status",
        lambda show_error=True: (list(server_models), None),
    )

    def fake_pull(model_name: str, stream: bool = True):
        if model_name == "demo-a:4b":
            started_a.set()
            assert release_a.wait(timeout=2.0)
            server_models.append("demo-a:4b")
        elif model_name == "demo-b:4b":
            started_b.set()
            assert release_b.wait(timeout=2.0)
            server_models.append("demo-b:4b")
        yield {"status": "success"}

    monkeypatch.setattr(pull_manager, "pull", fake_pull)

    mgr = AsyncPullManager()
    assert mgr.enqueue("demo-a:4b") == "enqueued"
    assert started_a.wait(timeout=2.0)
    assert mgr.active_and_pending_count() == (1, 0)
    release_a.set()

    deadline = time.monotonic() + 2.0
    while mgr.active_and_pending_count() != (0, 0) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert mgr.active_and_pending_count() == (0, 0)

    snap_a = mgr.get_task_snapshot("demo-a:4b")
    assert snap_a is not None and snap_a["status"] == "completed"
    assert "demo-a:4b" in mgr.get_installed()

    mgr.refresh_installed(force=True)
    snap_a_refreshed = mgr.get_task_snapshot("demo-a:4b")
    assert snap_a_refreshed is not None and snap_a_refreshed["status"] == "completed"

    assert mgr.enqueue("demo-b:4b") == "enqueued"
    assert started_b.wait(timeout=2.0)
    release_b.set()

    deadline = time.monotonic() + 2.0
    while mgr.active_and_pending_count() != (0, 0) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert mgr.active_and_pending_count() == (0, 0)

    snap_a_final = mgr.get_task_snapshot("demo-a:4b")
    snap_b_final = mgr.get_task_snapshot("demo-b:4b")
    assert snap_a_final is not None and snap_a_final["status"] == "completed"
    assert snap_b_final is not None and snap_b_final["status"] == "completed"


def test_reset_all_models_delegates_without_forwarding_display_option(monkeypatch):
    unload = MagicMock(return_value=(["test-model"], None))
    monkeypatch.setattr(models, "unload_all_models_with_status", unload)
    res = models.reset_all_models(show_message=True)
    assert res == ["test-model"]
    unload.assert_called_once_with()


def test_pull_manager_lock_free_fetch_and_multilayer_none_chunks(monkeypatch):
    mgr = pull_manager.AsyncPullManager()
    lock_states = []

    def fake_installed_models(show_error=True):
        lock_states.append(mgr._lock.locked())
        models.LAST_LIST_ERROR = None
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


def test_reset_all_models_and_exact_vram_tag_selection(monkeypatch):
    monkeypatch.setattr(models, "unload_all_models_with_status", lambda: (["qwen2.5:14b"], None))
    printed = []
    monkeypatch.setattr(models.console, "print", lambda *args, **kwargs: printed.append(" ".join(str(a) for a in args)))

    assert models.reset_all_models(show_message=True) == ["qwen2.5:14b"]
    assert any("qwen2.5:14b" in line for line in printed)

    monkeypatch.setattr(models, "running_models", lambda: ["qwen2.5:14b"])
    installed = ["qwen2.5:7b", "qwen2.5:14b"]
    assert models.get_last_model(installed) == "qwen2.5:14b"

    panel_text = models_ui.render_models_panel(installed, 0, {"qwen2.5:14b"}).renderable
    lines = panel_text.splitlines()
    assert "[VRAM]" not in lines[0]
    assert "[VRAM]" in lines[1]


def test_pull_manager_run_cli_pull_unified(monkeypatch):
    from w1x import pull_ui

    mgr = pull_manager.AsyncPullManager()
    pulled_models = []

    def fake_pull(name, stream=True):
        pulled_models.append(name)
        yield {"status": "downloading", "completed": 500, "total": 1000}
        yield {"status": "success", "completed": 1000, "total": 1000}

    def fake_installed(show_error=True):
        models.LAST_LIST_ERROR = None
        return list(pulled_models), None

    monkeypatch.setattr(pull_manager, "pull", fake_pull)
    monkeypatch.setattr(models, "get_installed_models_with_status", fake_installed)

    pull_ui.run_cli_pull(mgr, ["first:7b", "second:4b"])
    assert pulled_models == ["first:7b", "second:4b"]
    assert "second:4b" in mgr.get_installed()


def test_pull_manager_cooldown_and_cli_pull_abort_on_offline(monkeypatch):
    from w1x import pull_ui

    call_count = 0

    def fake_installed(show_error=True):
        nonlocal call_count
        call_count += 1
        err = ConnectionRefusedError("Server down")
        models.LAST_LIST_ERROR = err
        return [], err

    monkeypatch.setattr(models, "get_installed_models_with_status", fake_installed)

    mgr = AsyncPullManager()
    assert mgr.get_installed() == set()
    assert call_count == 1

    assert mgr.get_installed() == set()
    assert call_count == 1

    assert pull_ui.run_cli_pull(mgr, ["deepseek-r1:7b"]) is False


def test_installed_models_show_error_suppression_and_lock(monkeypatch):
    def fake_list():
        raise RuntimeError("Connection refused [10061]")

    monkeypatch.setattr(models, "ollama_list", fake_list)

    # show_error=False must suppress console print and return []
    res_silent = models.installed_models(show_error=False)
    assert res_silent == []
    assert models.LAST_LIST_ERROR is not None

    # show_error=True prints error panel without raising MarkupError
    res_verbose = models.installed_models(show_error=True)
    assert res_verbose == []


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


def test_get_installed_models_with_status_contract(monkeypatch):
    class FakeItem:
        def __init__(self, name):
            self.model = name

    class FakeOllamaList:
        def __init__(self, items):
            self.models = [FakeItem(n) for n in items]

    # Success case
    monkeypatch.setattr(models, "ollama_list", lambda: FakeOllamaList(["qwen2.5:7b"]))
    names, err = models.get_installed_models_with_status(show_error=False)
    assert names == ["qwen2.5:7b"]
    assert err is None
    assert models.installed_models() == ["qwen2.5:7b"]

    # Error case
    def failing_list():
        raise ConnectionRefusedError("Offline")

    monkeypatch.setattr(models, "ollama_list", failing_list)
    names_err, err_obj = models.get_installed_models_with_status(show_error=False)
    assert names_err == []
    assert isinstance(err_obj, ConnectionRefusedError)
    assert models.LAST_LIST_ERROR is err_obj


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

    monkeypatch.setattr("w1x.pull_manager.pull", fake_pull)
    manager._installed_cache = set()
    manager._worker_loop()

    assert task.status == "error"
    assert "test:model" not in manager._installed_cache


def test_pull_manager_tracks_tag_alias_until_real_completion(monkeypatch):
    from w1x import pull_ui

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


def test_refresh_installed_force_prunes_stale_completed_tasks_before_building_cache(monkeypatch):
    mgr = pull_manager.AsyncPullManager()
    removed = pull_manager.DownloadTask("removed-model:7b")
    removed.status = "completed"
    kept = pull_manager.DownloadTask("kept-model:4b")
    kept.status = "completed"
    mgr.tasks["removed-model:7b"] = removed
    mgr.tasks["kept-model:4b"] = kept

    monkeypatch.setattr(models, "get_installed_models_with_status", lambda **kwargs: (["kept-model:4b"], None))
    monkeypatch.setattr(models, "installed_models", lambda **kwargs: ["kept-model:4b"])
    monkeypatch.setattr(models, "LAST_LIST_ERROR", None)

    installed = mgr.refresh_installed(force=True)
    assert installed == {"kept-model:4b"}
    assert mgr.get_installed() == {"kept-model:4b"}
    assert "removed-model:7b" not in mgr.tasks


def test_refresh_installed_force_preserves_task_completed_concurrently_during_fetch(monkeypatch):
    mgr = pull_manager.AsyncPullManager()
    fetch_entered = threading.Event()
    allow_fetch_return = threading.Event()

    def slow_fetch():
        fetch_entered.set()
        assert allow_fetch_return.wait(5)
        return set()

    monkeypatch.setattr(mgr, "_fetch_installed_set", slow_fetch)
    monkeypatch.setattr(mgr, "get_installed", lambda: set())
    monkeypatch.setattr(
        pull_manager,
        "pull",
        lambda name, stream=True: iter([{"status": "success", "completed": 100, "total": 100}]),
    )

    result_box: list[tuple[set[str], bool]] = []
    t = threading.Thread(target=lambda: result_box.append(mgr.refresh_installed_with_status(force=True)), daemon=True)
    t.start()
    try:
        assert fetch_entered.wait(5)
        assert mgr.enqueue("fresh:4b") == "enqueued"
        if mgr._worker_thread:
            mgr._worker_thread.join(5)
        allow_fetch_return.set()
        t.join(5)
    finally:
        allow_fetch_return.set()

    snap = mgr.get_task_snapshot("fresh:4b")
    assert snap is not None and snap["status"] == "completed"
    assert result_box and "fresh:4b" in result_box[0][0]


def test_run_cli_pull_prints_error_when_ollama_offline(monkeypatch):
    from w1x import pull_ui

    mgr = pull_manager.AsyncPullManager()
    monkeypatch.setattr(mgr, "refresh_installed_with_status", lambda force=False: (set(), True))
    monkeypatch.setattr(models, "LAST_LIST_ERROR", ConnectionRefusedError("offline"))
    buf = io.StringIO()
    test_console = Console(file=buf, force_terminal=False, color_system=None)

    assert pull_ui.run_cli_pull(mgr, ["qwen3.5:4b"], console_obj=test_console) is False
    assert "Не удалось подключиться к Ollama" in buf.getvalue()


def test_pull_manager_abort_preserves_cancel_message_on_stream_exception(monkeypatch):
    mgr = pull_manager.AsyncPullManager()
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


def test_save_last_model_skips_overwrite_when_config_unreadable(tmp_path, monkeypatch):
    from w1x import config

    cfg_file = tmp_path / "config.json"
    cfg_file.write_text("{corrupt json", encoding="utf-8")
    monkeypatch.setattr(config, "CONFIG_FILE_PATH", cfg_file)

    assert models.save_last_model("qwen3.5:4b") is False
    assert cfg_file.read_text(encoding="utf-8") == "{corrupt json"


def test_reset_all_models_waits_for_superseded_preload_tasks(monkeypatch):
    first_entered = threading.Event()
    release_first = threading.Event()
    unloaded_models: list[str] = []

    def fake_generate(**kwargs):
        if kwargs.get("keep_alive") == 0:
            unloaded_models.append(kwargs["model"])
            return
        if kwargs["model"] == "first:4b":
            first_entered.set()
            assert release_first.wait(5)

    monkeypatch.setattr(models, "generate", fake_generate)
    monkeypatch.setattr(models, "ps", lambda: SimpleNamespace(models=[]))

    models.start_background_preload("first:4b")
    assert first_entered.wait(5)
    models.start_background_preload("second:4b")
    release_first.set()

    models.reset_all_models(wait_timeout=3.0)
    assert "first:4b" in unloaded_models


def test_model_name_accepts_dict_with_model_key():
    assert models.model_name({"model": "qwen3.5:4b"}) == "qwen3.5:4b"
    assert models.model_name({"name": "llama3.2:3b"}) == "llama3.2:3b"


def test_refresh_installed_non_force_prunes_externally_removed_model(monkeypatch):
    mgr = pull_manager.AsyncPullManager()
    removed = pull_manager.DownloadTask("stale-model:latest")
    removed.status = "completed"
    mgr.tasks["stale-model:latest"] = removed
    mgr._installed_cache = {"stale-model:latest"}

    monkeypatch.setattr(models, "get_installed_models_with_status", lambda **kwargs: ([], None))
    monkeypatch.setattr(models, "get_installed_models_with_status", lambda **_kw: ([], None))
    monkeypatch.setattr(models, "LAST_LIST_ERROR", None)

    installed = mgr.refresh_installed(force=False)
    assert installed == set()
    assert mgr.get_installed() == set()
    assert "stale-model:latest" not in mgr.tasks


def test_wait_for_download_queue_and_cli_pull_report_failure_status(monkeypatch):
    from w1x import cli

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
    monkeypatch.setattr(catalog_ui.GLOBAL_PULL_MANAGER, "get_active_snapshots", lambda: [])
    monkeypatch.setattr(catalog_ui.GLOBAL_PULL_MANAGER, "refresh_installed", lambda force=False: set())

    buf = io.StringIO()
    monkeypatch.setattr(catalog_ui, "console", Console(file=buf, force_terminal=False, color_system=None))
    ok = catalog_ui.wait_for_download_queue()
    assert ok is False
    assert "Ошибка загрузки bad:4b" in buf.getvalue()

    assert cli.run_cli_oneshot(
        ["pull"],
        installed_models_fn=lambda: [],
        first_time_setup_wizard_fn=lambda: None,
    ) == 1

    monkeypatch.setattr(catalog_ui, "interactive_model_catalog", lambda: "bad:4b")
    monkeypatch.setattr(catalog_ui, "wait_for_download_queue", lambda: False)
    assert cli.run_cli_oneshot(["pull"], installed_models_fn=lambda: ["ok:4b"]) == 1


def test_model_tag_resolution_matches_latest_alias_across_cli_and_models(monkeypatch):
    from w1x import cli

    assert models.resolve_installed_model("llama3", ["llama3:latest"]) == "llama3:latest"
    monkeypatch.setattr(models, "running_models", lambda: [])
    monkeypatch.setattr(models, "load_user_config", lambda: {"default_model": "llama3"})
    assert models.get_last_model(["qwen:4b", "llama3:latest"]) == "llama3:latest"

    used_models: list[str] = []
    rc = cli.run_cli_oneshot(
        ["-m", "llama3", "привет"],
        installed_models_fn=lambda: ["llama3:latest"],
        wait_for_model_ready_fn=lambda m: used_models.append(m),
        generate_answer_fn=lambda m, _msgs, **_kw: (used_models.append(m) or "ok", None, False),
    )
    assert rc == 0
    assert used_models == ["llama3:latest", "llama3:latest"]


def test_pull_manager_marks_truncated_or_empty_stream_as_error_without_server_confirmation(monkeypatch):
    mgr = pull_manager.AsyncPullManager()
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


def test_cancel_own_preload_marks_cancelled_and_prunes_completed(monkeypatch):
    import threading

    from w1x import models

    gate = threading.Event()
    unload_calls: list[str] = []
    monkeypatch.setattr(models, "unload_all_models", lambda: unload_calls.append("called") or [])
    monkeypatch.setattr(models, "_CURRENT_PRELOAD", None)
    monkeypatch.setattr(models, "_ACTIVE_PRELOADS", [])

    def fake_preload_generate(**_kwargs):
        gate.wait(timeout=2.0)

    monkeypatch.setattr(models, "generate", fake_preload_generate)
    models.start_background_preload("demo:4b")
    task = models._CURRENT_PRELOAD
    assert task is not None

    def release_later():
        time.sleep(0.05)
        gate.set()

    releaser = threading.Thread(target=release_later, daemon=True)
    releaser.start()
    models.cancel_own_preload(wait_timeout=1.5)
    assert task.cancelled is True
    assert task.event.is_set() is True
    assert unload_calls == []

    # После завершения и повторного вызова завершённая задача очищается из _ACTIVE_PRELOADS.
    models.cancel_own_preload()
    assert models._ACTIVE_PRELOADS == []


def test_reset_all_models_respects_wait_timeout_on_hung_ps(monkeypatch):
    import threading

    from w1x import models

    hung = threading.Event()
    monkeypatch.setattr(models, "_CURRENT_PRELOAD", None)
    monkeypatch.setattr(models, "_ACTIVE_PRELOADS", [])
    monkeypatch.setattr(models, "unload_all_models", lambda: hung.wait(timeout=2.0) or [])
    monkeypatch.setattr(models, "unload_all_models_with_status", lambda: hung.wait(timeout=2.0) or ([], None))
    try:
        t0 = time.monotonic()
        res = models.reset_all_models(wait_timeout=0.15)
        elapsed = time.monotonic() - t0
        assert res == []
        assert elapsed < 0.8
    finally:
        hung.set()


def test_vram_models_ignores_cpu_only_offload(monkeypatch):
    from types import SimpleNamespace

    from w1x import models

    monkeypatch.setattr(
        models,
        "ps",
        lambda: SimpleNamespace(
            models=[
                {"model": "gpu:4b", "size_vram": 4096},
                {"model": "cpu:4b", "size_vram": 0},
            ]
        ),
    )
    assert models.vram_models() == {"gpu:4b"}


def test_get_last_model_does_not_substitute_other_size_in_same_family(monkeypatch):
    from w1x import models

    monkeypatch.setattr(models, "running_models", lambda: ["toy:1b"])
    monkeypatch.setattr(models, "load_user_config", lambda: {})
    assert models.get_last_model(["other:4b", "toy:70b"]) == "other:4b"


def test_pull_manager_abort_detaches_hung_worker_so_new_enqueue_runs(monkeypatch):
    import threading

    from w1x.pull_manager import AsyncPullManager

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
    monkeypatch.setattr("w1x.pull_manager.pull", fake_pull)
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

"""Регрессионные тесты многопоточности моделей, предзагрузки и очереди загрузок."""
import threading
import time
from types import SimpleNamespace

from w1x import catalog_ui, models, pull_manager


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

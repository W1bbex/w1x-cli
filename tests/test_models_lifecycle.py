"""Регрессионные тесты многопоточности моделей, предзагрузки и очереди загрузок."""


import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from w1x.core import models, pull_manager
from w1x.core.pull_manager import AsyncPullManager
from w1x.ui import models_ui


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
        acquired = models._RUNTIME.list_lock.acquire(timeout=0.5)
        assert acquired is True
        models._RUNTIME.list_lock.release()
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

    models.start_background_preload("llama3.2:latest")
    task = models._RUNTIME.current_preload
    assert task is not None
    assert entered.wait(5)

    done = threading.Event()

    def waiter():
        models.wait_for_model_ready("llama3.2", spinner_fn=lambda _msg, fn: fn())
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


def test_reset_all_models_and_exact_vram_tag_selection(monkeypatch):
    from w1x.ui import presenter

    monkeypatch.setattr(models, "unload_all_models_with_status", lambda: (["qwen2.5:14b"], None))
    printed = []
    monkeypatch.setattr(presenter.console, "print", lambda *args, **kwargs: printed.append(" ".join(str(a) for a in args)))

    assert models.reset_all_models(show_message=True, on_report=presenter.render_reset_outcome) == ["qwen2.5:14b"]
    assert any("qwen2.5:14b" in line for line in printed)

    monkeypatch.setattr(models, "running_models", lambda: ["qwen2.5:14b"])
    installed = ["qwen2.5:7b", "qwen2.5:14b"]
    assert models.get_last_model(installed) == "qwen2.5:14b"

    panel_text = models_ui.render_models_panel(installed, 0, {"qwen2.5:14b"}).renderable
    lines = panel_text.splitlines()
    assert "[VRAM]" not in lines[0]
    assert "[VRAM]" in lines[1]


def test_installed_models_show_error_suppression_and_lock(monkeypatch):
    def fake_list():
        raise RuntimeError("Connection refused [10061]")

    monkeypatch.setattr(models, "ollama_list", fake_list)
    errors_seen: list[Exception] = []

    # show_error=False must suppress on_error callback and return []
    res_silent = models.installed_models(show_error=False, on_error=errors_seen.append)
    assert res_silent == []
    assert errors_seen == []
    assert models.get_last_list_error() is not None

    # show_error=True invokes on_error callback with the raised error
    res_verbose = models.installed_models(show_error=True, on_error=errors_seen.append)
    assert res_verbose == []
    assert len(errors_seen) == 1 and "10061" in str(errors_seen[0])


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
    assert models.get_last_list_error() is err_obj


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
    models.set_last_list_error(None)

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
    mgr._installed_cache = set()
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

    monkeypatch.setattr(models, "get_installed_models_with_status", lambda **_kw: ([], None))
    models.set_last_list_error(None)

    installed = mgr.refresh_installed(force=False)
    assert installed == set()
    assert mgr.get_installed() == set()
    assert "stale-model:latest" not in mgr.tasks


def test_model_tag_resolution_matches_latest_alias_across_cli_and_models(monkeypatch):
    from w1x.ui import cli

    assert models.resolve_installed_model("llama3", ["llama3:latest"]) == "llama3:latest"
    monkeypatch.setattr(models, "running_models", list)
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


def test_cancel_own_preload_marks_cancelled_and_prunes_completed(monkeypatch):
    import threading

    from w1x.core import models

    gate = threading.Event()
    unload_calls: list[str] = []
    monkeypatch.setattr(
        models,
        "unload_all_models_with_status",
        lambda: unload_calls.append("called") or ([], None),
    )
    models.reset_runtime_state()

    def fake_preload_generate(**_kwargs):
        gate.wait(timeout=2.0)

    monkeypatch.setattr(models, "generate", fake_preload_generate)
    models.start_background_preload("demo:4b")
    task = models._RUNTIME.current_preload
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

    # После завершения и повторного вызова завершённая задача очищается из active_preloads.
    models.cancel_own_preload()
    assert models._RUNTIME.active_preloads == []


def test_reset_all_models_respects_wait_timeout_on_hung_ps(monkeypatch):
    import threading

    from w1x.core import models

    hung = threading.Event()
    models.reset_runtime_state()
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

    from w1x.core import models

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
    from w1x.core import models

    monkeypatch.setattr(models, "running_models", lambda: ["toy:1b"])
    monkeypatch.setattr(models, "load_user_config", dict)
    assert models.get_last_model(["other:4b", "toy:70b"]) == "other:4b"


def test_running_and_unload_models_error_paths(monkeypatch):
    monkeypatch.setattr(
        models,
        "ps",
        lambda: SimpleNamespace(models=[{"invalid": True}, SimpleNamespace(model="ok:4b", size_vram=2048)]),
    )
    names, err = models.running_models_with_status(gpu_only=True)
    assert err is None
    assert names == ["ok:4b"]
    assert models.running_models() == ["ok:4b"]

    def fake_generate(**kwargs):
        raise RuntimeError(f"cannot unload {kwargs['model']}")

    monkeypatch.setattr(models, "generate", fake_generate)
    unloaded, unload_err = models.unload_all_models_with_status()
    assert unloaded == []
    assert isinstance(unload_err, RuntimeError)

    seen_errors: list[Exception] = []
    monkeypatch.setattr(models, "ollama_list", lambda: (_ for _ in ()).throw(ConnectionError("down")))
    found, list_err = models.get_installed_models_with_status(on_error=seen_errors.append)
    assert found == []
    assert isinstance(list_err, ConnectionError)
    assert seen_errors == [list_err]


def test_register_console_ctrl_handler_registers_and_logs_errors(monkeypatch, caplog):
    import ctypes
    import logging

    monkeypatch.setattr(models._RUNTIME, "console_ctrl_handler_ref", None)
    if not hasattr(ctypes, "WINFUNCTYPE"):
        monkeypatch.setattr(ctypes, "WINFUNCTYPE", lambda *_a: (lambda fn: fn), raising=False)

    class FakeSetHandler:
        argtypes = None
        restype = None

        def __call__(self, handler, add):
            return 1 if add else 0

    fake_fn = FakeSetHandler()
    monkeypatch.setattr(
        ctypes,
        "windll",
        SimpleNamespace(kernel32=SimpleNamespace(SetConsoleCtrlHandler=fake_fn)),
        raising=False,
    )
    with monkeypatch.context() as mp:
        mp.setattr(models.os, "name", "nt")
        models.register_console_ctrl_handler()
        registered_ref = models._RUNTIME.console_ctrl_handler_ref
        # Idempotent second call returns early
        models.register_console_ctrl_handler()
    assert registered_ref is not None

    monkeypatch.setattr(models._RUNTIME, "console_ctrl_handler_ref", None)

    def broken_handler(_h, _add):
        raise OSError("ctrl failed")

    monkeypatch.setattr(
        ctypes,
        "windll",
        SimpleNamespace(kernel32=SimpleNamespace(SetConsoleCtrlHandler=broken_handler)),
        raising=False,
    )
    with caplog.at_level(logging.DEBUG, logger="w1x"):
        with monkeypatch.context() as mp:
            mp.setattr(models.os, "name", "nt")
            models.register_console_ctrl_handler()
    assert any("Failed to register console ctrl handler" in rec.message for rec in caplog.records)
    monkeypatch.setattr(models._RUNTIME, "console_ctrl_handler_ref", None)


def test_wait_and_resolve_model_edge_cases(monkeypatch):
    models.reset_runtime_state()
    models.wait_for_model_ready("demo:4b")

    task = models.PreloadTask("other:4b")
    models._RUNTIME.current_preload = task
    models.wait_for_model_ready("demo:4b")

    task.error = RuntimeError("boom")
    task.event.set()
    with pytest.raises(RuntimeError, match="boom"):
        models.wait_for_model_ready("other:4b")
    assert models._RUNTIME.current_preload is None

    pending = models.PreloadTask("slow:4b")
    models._RUNTIME.current_preload = pending

    def finish_later():
        time.sleep(0.03)
        pending.error = RuntimeError("late boom")
        pending.event.set()

    import threading

    threading.Thread(target=finish_later, daemon=True).start()
    with pytest.raises(RuntimeError, match="late boom"):
        models.wait_for_model_ready("slow:4b")
    assert models._RUNTIME.current_preload is None

    assert models.resolve_installed_model(None, ["a:1b"]) is None
    assert models.resolve_installed_model("   ", ["a:1b"]) is None
    assert models.resolve_installed_model("missing:1b", ["a:1b"]) is None

    assert models.get_last_model([]) is None
    monkeypatch.setattr(models, "running_models", lambda: (_ for _ in ()).throw(RuntimeError("ps err")))
    monkeypatch.setattr(models, "load_user_config", dict)
    assert models.get_last_model(["custom:1b", "llama3.2:3b"]) == "llama3.2:3b"
    monkeypatch.setattr(models, "running_models", lambda: ["qwen"])
    assert models.get_last_model(["other:1b", "qwen:latest"]) == "qwen:latest"


def test_unload_with_deadline_captures_worker_exception(monkeypatch):
    monkeypatch.setattr(
        models,
        "unload_all_models_with_status",
        lambda: (_ for _ in ()).throw(RuntimeError("worker fail")),
    )
    unloaded, err = models._unload_with_deadline(time.monotonic() + 1.0, 1.0)
    assert unloaded == []
    assert isinstance(err, RuntimeError)


def test_cancelled_preload_worker_logs_cleanup_error(monkeypatch, caplog):
    import logging

    models.reset_runtime_state()
    task = models.PreloadTask("demo:4b")
    task.cancelled = True
    task.inherited_loaded = True
    models._RUNTIME.active_preloads.append(task)

    monkeypatch.setattr(models, "generate", lambda **_kw: (_ for _ in ()).throw(RuntimeError("unload fail")))
    with caplog.at_level(logging.WARNING, logger="w1x"):
        models._background_preload_worker(task)
    assert task.event.is_set() is True
    assert task not in models._RUNTIME.active_preloads
    assert any("Cancelled preload cleanup failed" in rec.message for rec in caplog.records)


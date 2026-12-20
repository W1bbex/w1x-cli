import threading
import time
from unittest.mock import patch

import pytest

from w1x.core import models
from w1x.core.models import PreloadTask, wait_for_model_ready


def test_cancelled_inflight_preload_is_unloaded(monkeypatch):
    entered, release = threading.Event(), threading.Event()
    loaded = set()

    def generate(**kwargs):
        if kwargs.get("keep_alive") == 0:
            loaded.discard(kwargs["model"])
        else:
            entered.set()
            assert release.wait(5)
            loaded.add(kwargs["model"])

    monkeypatch.setattr(models, "generate", generate)
    monkeypatch.setattr(models, "running_models", lambda: list(loaded))
    models.start_background_preload("offline:latest")
    task = models._RUNTIME.current_preload
    try:
        assert entered.wait(5)
        models.reset_all_models()
    finally:
        release.set()
        task.thread.join(5)
    assert not task.thread.is_alive()
    assert loaded == set()


def test_replacement_model_survives_old_preload_completion(monkeypatch):
    entered, release = threading.Event(), threading.Event()
    loaded = set()

    def generate(**kwargs):
        name = kwargs["model"]
        if kwargs.get("keep_alive") == 0:
            loaded.discard(name)
        else:
            if name == "old:latest":
                entered.set()
                assert release.wait(5)
            loaded.add(name)

    monkeypatch.setattr(models, "generate", generate)
    models.start_background_preload("old:latest")
    old = models._RUNTIME.current_preload
    try:
        assert entered.wait(5)
        models.start_background_preload("new:latest")
        new = models._RUNTIME.current_preload
        assert new.event.wait(5)
    finally:
        release.set()
        old.thread.join(5)
    assert loaded == {"new:latest"}


def test_same_model_replacement_is_not_unloaded(monkeypatch):
    entered, release = threading.Event(), threading.Event()
    calls = []

    def generate(**kwargs):
        calls.append(kwargs.get("keep_alive"))
        if len(calls) == 1:
            entered.set()
            assert release.wait(5)

    monkeypatch.setattr(models, "generate", generate)
    monkeypatch.setattr(models, "running_models", lambda: [])
    models.start_background_preload("shared:latest")
    old = models._RUNTIME.current_preload
    try:
        assert entered.wait(5)
        models.reset_all_models()
        models.start_background_preload("shared:latest")
        new = models._RUNTIME.current_preload
    finally:
        release.set()
        old.thread.join(5)
    assert new.event.wait(5)
    assert len(calls) == 2
    assert 0 not in calls


def test_same_model_replacement_cancelled_before_start_unloads_inherited(monkeypatch):
    entered, release = threading.Event(), threading.Event()
    loaded = set()

    def generate(**kwargs):
        name = kwargs["model"]
        if kwargs.get("keep_alive") == 0:
            loaded.discard(name)
        else:
            entered.set()
            assert release.wait(5)
            loaded.add(name)

    monkeypatch.setattr(models, "generate", generate)
    monkeypatch.setattr(models, "running_models", lambda: [])
    models.start_background_preload("shared:latest")
    old = models._RUNTIME.current_preload
    try:
        assert entered.wait(5)
        models.reset_all_models()
        models.start_background_preload("shared:latest")
        new = models._RUNTIME.current_preload
        # Cancel the replacement while `old` still holds the model lock.
        models.reset_all_models()
    finally:
        release.set()
        old.thread.join(5)
    assert new.event.wait(5)
    assert loaded == set()



def test_preload_task_isolation():
    """Verify that multiple preload calls create isolated tasks and don't mix events."""
    a_entered = threading.Event()
    a_finished = threading.Event()
    b_started = threading.Event()
    b_finished = threading.Event()
    task_a = None
    task_b = None

    def fake_generate_a(*args, **kwargs):
        a_entered.set()
        b_started.wait(timeout=2.0)
        time.sleep(0.05)
        a_finished.set()

    def fake_generate_b(*args, **kwargs):
        if kwargs.get("keep_alive") == 0:
            return
        b_finished.wait(timeout=2.0)

    try:
        with patch("w1x.core.models.generate", side_effect=fake_generate_a):
            models.start_background_preload("model_a")
            task_a = models._RUNTIME.current_preload
            assert task_a is not None
            assert task_a.name == "model_a"
            assert not task_a.event.is_set()
            assert a_entered.wait(timeout=2.0)

            with patch("w1x.core.models.generate", side_effect=fake_generate_b):
                b_started.set()
                models.start_background_preload("model_b")
                task_b = models._RUNTIME.current_preload
                assert task_b is not None
                assert task_b.name == "model_b"
                assert task_b is not task_a

                assert a_finished.wait(timeout=2.0)
                assert task_a.event.wait(timeout=2.0)
                assert not task_b.event.is_set()
                b_finished.set()
    finally:
        b_started.set()
        b_finished.set()
        for task in (task_a, task_b):
            if task is not None and task.thread is not None:
                task.thread.join(timeout=2.0)
        models.reset_runtime_state()


def test_models_preload_error_clears_task():
    """Verify failed model preloads clear _CURRENT_PRELOAD so subsequent requests are not blocked."""
    task = PreloadTask(name="broken_model")
    task.error = RuntimeError("Ollama connection failed")
    task.event.set()

    with models._RUNTIME.preload_lock:
        models._RUNTIME.current_preload = task

    with pytest.raises(RuntimeError, match="Ollama connection failed"):
        wait_for_model_ready("broken_model")

    with models._RUNTIME.preload_lock:
        assert models._RUNTIME.current_preload is None

    wait_for_model_ready("broken_model")


def test_preload_task_cancellation_and_reset_all_models(monkeypatch):
    monkeypatch.setattr(models, "generate", lambda **kwargs: None)
    monkeypatch.setattr(models, "ps", lambda: type("Response", (), {"models": []})())
    models.start_background_preload("first-model")
    task1 = models._RUNTIME.current_preload
    assert task1 is not None

    # Resetting models should cancel current preload and reset to None
    models.reset_all_models()
    assert task1.cancelled is True
    assert models._RUNTIME.current_preload is None

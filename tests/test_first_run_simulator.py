import runpy
from pathlib import Path

import pytest

from w1x import config
from w1x.core import models
from w1x.ui import app


@pytest.mark.parametrize("app_fails", [False, True])
def test_first_run_simulator_is_import_safe_and_restores_state(monkeypatch, app_fails):
    import logging

    from w1x.ui import prompts

    names = ("DATA_DIR", "CHAT_DIR", "CURRENT_CHAT_PATH", "FACTS_PATH", "CONFIG_FILE_PATH")
    previous_paths = {name: getattr(config, name) for name in names}
    prev_level = logging.getLogger("w1x").level
    prev_binding = prompts.get_session_binding()
    def installed():
        return ["existing-model"]
    monkeypatch.setattr(models, "installed_models", installed)
    script = Path(__file__).resolve().parents[1] / "scripts" / "simulate_first_run.py"

    namespace = runpy.run_path(str(script), run_name="first_run_simulator")

    assert {name: getattr(config, name) for name in names} == previous_paths
    assert models.installed_models is installed
    sandboxes = []

    def run_app():
        sandboxes.append(config.DATA_DIR)
        assert config.DATA_DIR.is_dir()
        assert not config.CONFIG_FILE_PATH.exists()
        assert models.installed_models() == []
        config.save_user_config({"configured": True})
        assert models.installed_models() == ["existing-model"]
        logging.getLogger("w1x").setLevel(logging.DEBUG)
        prompts.bind_session_state(None, persist_fn=lambda *_a: False)
        if app_fails:
            raise RuntimeError("simulated application failure")

    monkeypatch.setattr(app, "main", run_app)
    if app_fails:
        with pytest.raises(RuntimeError, match="simulated application failure"):
            namespace["main"]()
    else:
        namespace["main"]()

    assert len(sandboxes) == 1
    assert not sandboxes[0].exists()
    assert {name: getattr(config, name) for name in names} == previous_paths
    assert models.installed_models is installed
    assert logging.getLogger("w1x").level == prev_level
    assert prompts.get_session_binding() == prev_binding

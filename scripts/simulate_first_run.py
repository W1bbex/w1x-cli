"""Run the CLI with temporary settings and an initially empty model list."""
import logging
import sys
import tempfile
from pathlib import Path


def main() -> None:
    app_dir = Path(__file__).resolve().parents[1]
    inserted_sys_path = False
    if str(app_dir) not in sys.path:
        sys.path.insert(0, str(app_dir))
        inserted_sys_path = True

    import w1x.app as app_mod
    import w1x.config as config
    import w1x.models as models
    import w1x.prompts as prompts_mod

    path_names = ("DATA_DIR", "CHAT_DIR", "CURRENT_CHAT_PATH", "FACTS_PATH", "CONFIG_FILE_PATH")
    original_paths = {name: getattr(config, name) for name in path_names}
    original_session_data = dict(config.ACTIVE_SESSION_DATA)
    installed_models = models.installed_models
    previous_last_error = models.LAST_LIST_ERROR
    previous_undo_callback = prompts_mod._undo_persist_callback
    w1x_logger = logging.getLogger("w1x")
    original_handlers = list(w1x_logger.handlers)
    original_level = w1x_logger.level

    try:
        with tempfile.TemporaryDirectory(prefix="w1x-firstrun-") as directory:
            sandbox = Path(directory)
            config.DATA_DIR = sandbox
            config.CHAT_DIR = sandbox / "chats"
            config.CURRENT_CHAT_PATH = sandbox / "current-chat.json"
            config.FACTS_PATH = sandbox / "memory-facts.json"
            config.CONFIG_FILE_PATH = sandbox / "config.json"

            def initially_empty_models(*, show_error: bool = True) -> list[str]:
                models.LAST_LIST_ERROR = None
                if not config.CONFIG_FILE_PATH.exists():
                    return []
                try:
                    return installed_models(show_error=show_error)
                except TypeError:
                    return installed_models()

            models.installed_models = initially_empty_models
            models.LAST_LIST_ERROR = None
            try:
                app_mod.main()
            finally:
                for h in list(w1x_logger.handlers):
                    if h not in original_handlers:
                        try:
                            h.close()
                        except Exception:
                            pass
                w1x_logger.handlers[:] = original_handlers
                w1x_logger.setLevel(original_level)
                prompts_mod.set_undo_persist_callback(previous_undo_callback)
                config.ACTIVE_SESSION_DATA.clear()
                config.ACTIVE_SESSION_DATA.update(original_session_data)
                for name, path in original_paths.items():
                    setattr(config, name, path)
                models.installed_models = installed_models
                models.LAST_LIST_ERROR = previous_last_error
    finally:
        if inserted_sys_path:
            try:
                sys.path.remove(str(app_dir))
            except ValueError:
                pass


if __name__ == "__main__":
    main()

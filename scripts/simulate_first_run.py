"""Run the CLI with temporary settings and an initially empty model list."""
import logging
import sys
import tempfile
from pathlib import Path


def main() -> None:
    src_dir = Path(__file__).resolve().parents[1] / "src"
    inserted_sys_path = False
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
        inserted_sys_path = True

    import w1x.config as config
    import w1x.core.models as models
    import w1x.ui.app as app_mod
    import w1x.ui.prompts as prompts_mod

    path_names = ("DATA_DIR", "CHAT_DIR", "CURRENT_CHAT_PATH", "FACTS_PATH", "CONFIG_FILE_PATH")
    original_paths = {name: getattr(config, name) for name in path_names}
    original_session_binding = prompts_mod.get_session_binding()
    installed_models = models.installed_models
    previous_last_error = models.get_last_list_error()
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
                models.set_last_list_error(None)
                if not config.CONFIG_FILE_PATH.exists():
                    return []
                try:
                    return installed_models(show_error=show_error)
                except TypeError:
                    return installed_models()

            models.installed_models = initially_empty_models
            models.set_last_list_error(None)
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
                prompts_mod.restore_session_binding(original_session_binding)
                for name, path in original_paths.items():
                    setattr(config, name, path)
                models.installed_models = installed_models
                models.set_last_list_error(previous_last_error)
    finally:
        if inserted_sys_path:
            try:
                sys.path.remove(str(src_dir))
            except ValueError:
                pass


if __name__ == "__main__":
    main()

"""W1x — Персональный локальный ИИ."""

__version__ = "3.6.0"
__all__ = ["main"]


def main() -> None:
    """Точка входа CLI-приложения W1x с отложенным импортом тяжелых зависимостей."""
    from .app import main as _app_main

    _app_main()

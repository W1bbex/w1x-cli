"""W1x — personal local AI terminal assistant."""
from __future__ import annotations

__version__ = "3.7.1"
__all__ = ["main"]


def main() -> None:
    """CLI entry point with lazy import of heavy dependencies."""
    from .ui.app import main as _app_main

    _app_main()

#!/usr/bin/env python3
"""W1x CLI — Fast & Intelligent Terminal AI Client for Ollama.

Run directly with: python main.py
"""
from __future__ import annotations

import sys
from pathlib import Path

# Add src/ directory to sys.path for direct execution via python main.py
SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from w1x.ui.app import main  # noqa: E402

if __name__ == "__main__":
    main()

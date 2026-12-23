"""Shared Ollama client wrappers with explicit network timeouts."""
from __future__ import annotations

from typing import Any

import httpx

METADATA_TIMEOUT_SECONDS = 15.0
PRELOAD_TIMEOUT_SECONDS = 60.0
CHAT_TIMEOUT = httpx.Timeout(connect=10.0, read=180.0, write=30.0, pool=10.0)
PULL_TIMEOUT = httpx.Timeout(connect=10.0, read=300.0, write=30.0, pool=10.0)


def _make_client(timeout: float | httpx.Timeout) -> Any:
    from ollama import Client

    return Client(timeout=timeout)


def chat(*args: Any, **kwargs: Any) -> Any:
    """Invoke Ollama chat with an explicit streaming timeout."""
    return _make_client(CHAT_TIMEOUT).chat(*args, **kwargs)


def generate(*args: Any, **kwargs: Any) -> Any:
    """Invoke Ollama generate (preload/unload) with an explicit timeout."""
    return _make_client(PRELOAD_TIMEOUT_SECONDS).generate(*args, **kwargs)


def ps(*args: Any, **kwargs: Any) -> Any:
    """Invoke Ollama ps with an explicit metadata timeout."""
    return _make_client(METADATA_TIMEOUT_SECONDS).ps(*args, **kwargs)


def list_models(*args: Any, **kwargs: Any) -> Any:
    """Invoke Ollama list with an explicit metadata timeout."""
    return _make_client(METADATA_TIMEOUT_SECONDS).list(*args, **kwargs)


def pull(*args: Any, **kwargs: Any) -> Any:
    """Invoke Ollama pull with an explicit streaming timeout."""
    return _make_client(PULL_TIMEOUT).pull(*args, **kwargs)

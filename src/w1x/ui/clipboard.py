"""Cross-platform clipboard helpers (Windows, macOS, Linux)."""
from __future__ import annotations

import logging
import subprocess
import sys
import time
from typing import Any

_logger = logging.getLogger("w1x")


def _open_clipboard_with_retry(user32: Any, retries: int = 5) -> bool:
    for attempt in range(retries):
        if user32.OpenClipboard(None):
            return True
        if attempt + 1 < retries:
            time.sleep(0.01)
    return False


def _read_clipboard_win32() -> str | None:
    try:
        import ctypes
        from ctypes import wintypes

        ctypes_mod: Any = ctypes
        user32 = ctypes_mod.windll.user32
        kernel32 = ctypes_mod.windll.kernel32
        user32.IsClipboardFormatAvailable.argtypes = [wintypes.UINT]
        user32.IsClipboardFormatAvailable.restype = wintypes.BOOL
        user32.OpenClipboard.argtypes = [wintypes.HWND]
        user32.OpenClipboard.restype = wintypes.BOOL
        user32.CloseClipboard.argtypes = []
        user32.CloseClipboard.restype = wintypes.BOOL
        user32.GetClipboardData.argtypes = [wintypes.UINT]
        user32.GetClipboardData.restype = wintypes.HANDLE
        kernel32.GlobalLock.argtypes = [wintypes.HGLOBAL]
        kernel32.GlobalLock.restype = ctypes.c_void_p
        kernel32.GlobalSize.argtypes = [wintypes.HGLOBAL]
        kernel32.GlobalSize.restype = ctypes.c_size_t
        kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
        kernel32.GlobalUnlock.restype = wintypes.BOOL

        if not user32.IsClipboardFormatAvailable(13):
            return ""
        if not _open_clipboard_with_retry(user32):
            return ""
        try:
            handle = user32.GetClipboardData(13)
            if not handle:
                return ""
            text_ptr = kernel32.GlobalLock(handle)
            if not text_ptr:
                return ""
            try:
                byte_size = int(kernel32.GlobalSize(handle) or 0)
                if byte_size > 0:
                    max_chars = byte_size // ctypes.sizeof(ctypes.c_wchar)
                    raw_text = ctypes.wstring_at(text_ptr, max_chars)
                    return raw_text.split("\x00", 1)[0]
                return ctypes.wstring_at(text_ptr)
            finally:
                kernel32.GlobalUnlock(handle)
        finally:
            user32.CloseClipboard()
    except Exception as err:
        _logger.debug("Win32 clipboard read failed: %s", err)
        return None


def _read_clipboard_command(cmds: tuple[list[str], ...]) -> str | None:
    for cmd in cmds:
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=True,
                timeout=2.0,
            )
            return proc.stdout
        except Exception as err:
            _logger.debug("Clipboard command %s failed: %s", cmd[0], err)
    return None


def read_clipboard_text() -> str:
    """Read text from clipboard with Windows, macOS, Linux, and tkinter fallback."""
    if sys.platform == "win32":
        result = _read_clipboard_win32()
        if result is not None:
            return result
    elif sys.platform == "darwin":
        result = _read_clipboard_command((["pbpaste"],))
        if result is not None:
            return result
    else:
        result = _read_clipboard_command(
            (
                ["wl-paste", "--no-newline"],
                ["xclip", "-o", "-selection", "clipboard"],
                ["xsel", "--clipboard", "--output"],
            )
        )
        if result is not None:
            return result

    try:
        import tkinter

        root = tkinter.Tk()
        root.withdraw()
        try:
            root.update()
            return root.clipboard_get()
        finally:
            root.destroy()
    except Exception as err:
        _logger.debug("tkinter clipboard read fallback failed: %s", err)
        return ""


def _win32_copy_to_clipboard(text: str) -> bool:
    """Copy text to the Windows clipboard via the Win32 Unicode API."""
    try:
        import ctypes
        from ctypes import wintypes

        ctypes_mod: Any = ctypes
        user32 = ctypes_mod.windll.user32
        kernel32 = ctypes_mod.windll.kernel32

        CF_UNICODETEXT = 13
        GMEM_MOVEABLE = 0x0002

        kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
        kernel32.GlobalAlloc.restype = wintypes.HGLOBAL
        kernel32.GlobalLock.argtypes = [wintypes.HGLOBAL]
        kernel32.GlobalLock.restype = ctypes.c_void_p
        kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
        kernel32.GlobalUnlock.restype = wintypes.BOOL
        kernel32.GlobalFree.argtypes = [wintypes.HGLOBAL]
        kernel32.GlobalFree.restype = wintypes.HGLOBAL

        user32.OpenClipboard.argtypes = [wintypes.HWND]
        user32.OpenClipboard.restype = wintypes.BOOL
        user32.EmptyClipboard.argtypes = []
        user32.EmptyClipboard.restype = wintypes.BOOL
        user32.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]
        user32.SetClipboardData.restype = wintypes.HANDLE
        user32.CloseClipboard.argtypes = []
        user32.CloseClipboard.restype = wintypes.BOOL

        encoded = (text + "\0").encode("utf-16le")
        if not _open_clipboard_with_retry(user32):
            return False
        try:
            user32.EmptyClipboard()
            handle = kernel32.GlobalAlloc(GMEM_MOVEABLE, len(encoded))
            if not handle:
                return False
            ptr = kernel32.GlobalLock(handle)
            if not ptr:
                kernel32.GlobalFree(handle)
                return False
            try:
                ctypes_mod.memmove(ptr, encoded, len(encoded))
            except Exception:
                kernel32.GlobalUnlock(handle)
                kernel32.GlobalFree(handle)
                raise
            kernel32.GlobalUnlock(handle)
            res = user32.SetClipboardData(CF_UNICODETEXT, handle)
            if not res:
                kernel32.GlobalFree(handle)
                return False
            return True
        finally:
            user32.CloseClipboard()
    except Exception as err:
        _logger.debug("Win32 clipboard write failed: %s", err)
        return False


def copy_to_clipboard(text: str) -> None:
    """Copy text to the clipboard across Windows, macOS, and Linux."""
    if sys.platform == "win32":
        if _win32_copy_to_clipboard(text):
            return
        try:
            subprocess.run(
                [
                    "powershell.exe",
                    "-NoProfile",
                    "-Command",
                    "[Console]::InputEncoding = [System.Text.Encoding]::UTF8; $input | Set-Clipboard",
                ],
                input=text.encode("utf-8"),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
                timeout=5.0,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            return
        except Exception as err:
            _logger.debug("PowerShell clipboard write fallback failed: %s", err)
    elif sys.platform == "darwin":
        try:
            subprocess.run(
                ["pbcopy"],
                input=text,
                text=True,
                encoding="utf-8",
                errors="replace",
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
                timeout=2.0,
            )
            return
        except Exception as err:
            _logger.debug("pbcopy clipboard write failed: %s", err)
    else:
        for cmd in (
            ["wl-copy"],
            ["xclip", "-selection", "clipboard"],
            ["xsel", "--clipboard", "--input"],
        ):
            try:
                subprocess.run(
                    cmd,
                    input=text,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=True,
                    timeout=2.0,
                )
                return
            except Exception as err:
                _logger.debug("Clipboard write command %s failed: %s", cmd[0], err)
                continue

    try:
        import tkinter

        root = tkinter.Tk()
        root.withdraw()
        try:
            root.clipboard_clear()
            root.clipboard_append(text)
            root.update()
        finally:
            root.destroy()
        return
    except Exception as exc:
        raise RuntimeError("Буфер обмена недоступен в текущем окружении.") from exc


_read_clipboard_text = read_clipboard_text

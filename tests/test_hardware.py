"""Тесты определения железа и Win32 ctypes ABI в w1x.core.hardware."""
import ctypes
import platform
import subprocess
import sys
from types import SimpleNamespace

import pytest

from w1x.core import hardware


def test_win32_global_memory_status_ex_declares_argtypes_and_restype(monkeypatch):
    called: list[int] = []

    class FakeGlobalMemoryStatusEx:
        argtypes = None
        restype = None

        def __call__(self, ptr):
            called.append(1)
            mem_obj = ptr._obj
            mem_obj.ullTotalPhys = 16 * (1024**3)
            return 1

    fake_fn = FakeGlobalMemoryStatusEx()
    fake_kernel32 = SimpleNamespace(GlobalMemoryStatusEx=fake_fn)
    fake_windll = SimpleNamespace(kernel32=fake_kernel32)
    fake_wintypes = SimpleNamespace(BOOL=ctypes.c_long)

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "windll", fake_windll, raising=False)
    monkeypatch.setitem(sys.modules, "ctypes.wintypes", fake_wintypes)
    monkeypatch.setattr(
        hardware.subprocess,
        "check_output",
        lambda *_a, **_kw: (_ for _ in ()).throw(FileNotFoundError()),
    )

    hw = hardware.detect_hardware()
    assert called == [1]
    assert fake_fn.restype is ctypes.c_long
    assert fake_fn.argtypes is not None and len(fake_fn.argtypes) == 1
    assert hw["ram_gb"] == 16.0


def test_win32_real_global_memory_status_ex_signature_on_windows():
    if sys.platform != "win32":
        pytest.skip("Win32 ctypes signature check applies only to Windows")
    from ctypes import wintypes

    ctypes_mod = ctypes
    fn = ctypes_mod.windll.kernel32.GlobalMemoryStatusEx
    hardware.detect_hardware()
    assert fn.restype == wintypes.BOOL
    assert fn.argtypes is not None and len(fn.argtypes) == 1



def test_hardware_multi_gpu_formatting(monkeypatch):
    fake_output = (
        "NVIDIA GeForce RTX 3080, 10240\n"
        "NVIDIA GeForce RTX 3080, 10240\n"
    )
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(subprocess, "check_output", lambda *args, **kwargs: fake_output)

    info = hardware.detect_hardware()
    assert "2x" in info["gpu_name"]
    assert info["vram_gb"] == 10.0


def test_hardware_apple_silicon_returns_unified_memory(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(platform, "machine", lambda: "arm64")

    def fake_sysctl(cmd, *args, **kwargs):
        if "hw.memsize" in cmd:
            return str(16 * (1024**3))
        if "machdep.cpu.brand_string" in cmd:
            return "Apple M2 Pro"
        raise FileNotFoundError(cmd)

    monkeypatch.setattr(subprocess, "check_output", fake_sysctl)

    info = hardware.detect_hardware()
    assert info["gpu_name"] == "Apple Silicon (Unified Memory)"
    assert info["ram_gb"] == 16.0
    assert info["vram_gb"] == 16.0


def test_detect_hardware_passes_utf8_encoding_to_subprocess(monkeypatch):
    seen_kwargs: list[dict] = []

    def fake_check_output(cmd, **kwargs):
        seen_kwargs.append(kwargs)
        return "NVIDIA RTX 4070, 12288\n"

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(subprocess, "check_output", fake_check_output)
    info = hardware.detect_hardware()
    assert info["gpu_name"] == "NVIDIA RTX 4070"
    assert seen_kwargs and seen_kwargs[0].get("encoding") == "utf-8"
    assert seen_kwargs[0].get("errors") == "replace"


def test_detect_hardware_heterogeneous_multigpu_is_order_invariant(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")

    outputs = iter(
        [
            "NVIDIA RTX 3060, 12288\nNVIDIA RTX 4090, 24576\n",
            "NVIDIA RTX 4090, 24576\nNVIDIA RTX 3060, 12288\n",
        ]
    )
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: next(outputs))

    hw1 = hardware.detect_hardware()
    hw2 = hardware.detect_hardware()
    assert hw1["gpu_name"] == hw2["gpu_name"]
    assert "NVIDIA RTX 4090 (24GB)" in hw1["gpu_name"]
    assert "NVIDIA RTX 3060 (12GB)" in hw1["gpu_name"]
    assert hw1["vram_gb"] == 24.0
    assert hw2["vram_gb"] == 24.0

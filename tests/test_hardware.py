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


def test_windows_ram_probe_failure_falls_back_to_default(monkeypatch):
    def fake_fail(_ptr):
        raise OSError("GlobalMemoryStatusEx failed")

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(
        ctypes,
        "windll",
        SimpleNamespace(kernel32=SimpleNamespace(GlobalMemoryStatusEx=fake_fail)),
        raising=False,
    )
    monkeypatch.setattr(
        hardware.subprocess,
        "check_output",
        lambda *_a, **_kw: (_ for _ in ()).throw(FileNotFoundError()),
    )

    hw = hardware.detect_hardware()
    assert hw["ram_gb"] == 8.0
    assert hw["gpu_name"] == "Не определена"


def test_macos_intel_and_sysctl_errors_fall_through(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")

    def fake_sysctl_partial(cmd, *_a, **_kw):
        if "hw.memsize" in cmd:
            return "not-a-number"
        if "machdep.cpu.brand_string" in cmd:
            raise OSError("brand unavailable")
        raise FileNotFoundError("no nvidia-smi")

    monkeypatch.setattr(subprocess, "check_output", fake_sysctl_partial)
    hw = hardware.detect_hardware()
    assert hw["gpu_name"] == "Не определена"
    assert hw["ram_gb"] == 8.0

    def fake_sysctl_fail(cmd, *_a, **_kw):
        raise OSError("sysctl failed")

    monkeypatch.setattr(subprocess, "check_output", fake_sysctl_fail)
    hw2 = hardware.detect_hardware()
    assert hw2["gpu_name"] == "Не определена"
    assert hw2["ram_gb"] == 8.0


def test_linux_proc_meminfo_and_malformed_nvidia_output(monkeypatch):
    import io

    monkeypatch.setattr(sys, "platform", "linux")
    real_open = open

    def fake_open(path, *args, **kwargs):
        if path == "/proc/meminfo":
            return io.StringIO("Buffers: 100 kB\nMemTotal: 16384000 kB\n")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr("builtins.open", fake_open)
    monkeypatch.setattr(
        subprocess,
        "check_output",
        lambda *_a, **_kw: "malformed line\nNVIDIA Fake, N/A\n",
    )

    hw = hardware.detect_hardware()
    assert hw["ram_gb"] == 15.6
    assert hw["gpu_name"] == "Не определена"
    assert hw["vram_gb"] == 0.0


@pytest.mark.parametrize(
    ("vram_min", "size_gb", "hw", "expected"),
    [
        (0.0, 4.0, {"gpu_name": "RTX 4090", "vram_gb": 24.0, "ram_gb": 32.0}, "custom"),
        (4.0, 0.0, {"gpu_name": "RTX 4090", "vram_gb": 24.0, "ram_gb": 32.0}, "custom"),
        (8.0, 8.0, {"gpu_name": "Apple Silicon (Unified Memory)", "vram_gb": 16.0, "ram_gb": 16.0}, "green"),
        (15.0, 15.0, {"gpu_name": "Apple Silicon (Unified Memory)", "vram_gb": 16.0, "ram_gb": 16.0}, "red"),
        (6.0, 6.0, {"gpu_name": "RTX 3080", "vram_gb": 10.0, "ram_gb": 16.0}, "green"),
        (12.0, 12.0, {"gpu_name": "RTX 3080", "vram_gb": 10.0, "ram_gb": 16.0}, "orange"),
        (30.0, 30.0, {"gpu_name": "RTX 3080", "vram_gb": 10.0, "ram_gb": 16.0}, "red"),
    ],
)
def test_classify_model_fit_tiers(vram_min, size_gb, hw, expected):
    assert hardware.classify_model_fit(vram_min, size_gb, hw) == expected

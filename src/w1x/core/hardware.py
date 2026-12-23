"""Hardware detection (VRAM/RAM) and model compatibility classification."""
from __future__ import annotations

import ctypes
import logging
import platform
import subprocess
import sys
from typing import Any

from ..types import HardwareInfo

_logger = logging.getLogger("w1x")


def _probe_windows_ram_gb() -> float | None:
    try:
        from ctypes import wintypes

        class _Mem(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_uint32),
                ("dwMemoryLoad", ctypes.c_uint32),
                ("ullTotalPhys", ctypes.c_uint64),
                ("ullAvailPhys", ctypes.c_uint64),
                ("ullTotalPageFile", ctypes.c_uint64),
                ("ullAvailPageFile", ctypes.c_uint64),
                ("ullTotalVirtual", ctypes.c_uint64),
                ("ullAvailVirtual", ctypes.c_uint64),
                ("sullAvailExtendedVirtual", ctypes.c_uint64),
            ]

        stat = _Mem()
        stat.dwLength = ctypes.sizeof(_Mem)
        ctypes_mod: Any = ctypes
        fn = ctypes_mod.windll.kernel32.GlobalMemoryStatusEx
        fn.argtypes = [ctypes.POINTER(_Mem)]
        fn.restype = wintypes.BOOL
        if fn(ctypes.byref(stat)):
            return float(round(stat.ullTotalPhys / (1024 ** 3), 1))
    except Exception as err:
        _logger.debug("Windows RAM probe failed: %s", err)
    return None


def _run_sysctl(key: str) -> str:
    return subprocess.check_output(
        ["sysctl", "-n", key],
        text=True,
        encoding="utf-8",
        errors="replace",
        stderr=subprocess.DEVNULL,
        timeout=5,
    ).strip()


def _probe_macos_hardware(hw: HardwareInfo) -> bool:
    """Populate macOS hardware info; return True for Apple Silicon unified memory."""
    try:
        mem_raw = _run_sysctl("hw.memsize")
        if mem_raw.isascii() and mem_raw.isdigit():
            hw["ram_gb"] = round(int(mem_raw) / (1024 ** 3), 1)
        try:
            brand = _run_sysctl("machdep.cpu.brand_string")
        except Exception as err:
            _logger.debug("macOS CPU brand probe failed: %s", err)
            brand = ""
        if platform.machine().lower() == "arm64" or "apple" in brand.lower():
            hw["gpu_name"] = "Apple Silicon (Unified Memory)"
            hw["vram_gb"] = hw["ram_gb"]
            return True
    except Exception as err:
        _logger.debug("macOS hardware probe failed: %s", err)
    return False


def _probe_linux_ram_gb() -> float | None:
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return round(int(line.split()[1]) / (1024 ** 2), 1)
    except Exception as err:
        _logger.debug("Linux /proc/meminfo probe failed: %s", err)
    return None


def _format_nvidia_gpus(gpu_names: list[str], gpu_vrams: list[int]) -> tuple[str, float]:
    if len(gpu_names) == 1:
        return gpu_names[0], round(gpu_vrams[0] / 1024, 1)
    if len(set(gpu_names)) == 1 and len(set(gpu_vrams)) == 1:
        return f"{len(gpu_names)}x {gpu_names[0]}", round(gpu_vrams[0] / 1024, 1)
    paired = sorted(zip(gpu_names, gpu_vrams, strict=True), key=lambda item: (-item[1], item[0]))
    name = " + ".join(f"{gpu} ({vram / 1024:.0f}GB)" for gpu, vram in paired)
    return name, round(max(gpu_vrams) / 1024, 1)


def _probe_nvidia_gpus(hw: HardwareInfo) -> None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except Exception as err:
        _logger.debug("nvidia-smi probe unavailable: %s", err)
        return
    gpu_names: list[str] = []
    gpu_vrams: list[int] = []
    for raw_line in out.strip().splitlines():
        parts = [p.strip() for p in raw_line.split(",")]
        if len(parts) >= 2 and parts[1].isascii() and parts[1].isdigit():
            gpu_names.append(parts[0])
            gpu_vrams.append(int(parts[1]))
    if gpu_names and gpu_vrams:
        hw["gpu_name"], hw["vram_gb"] = _format_nvidia_gpus(gpu_names, gpu_vrams)


def detect_hardware() -> HardwareInfo:
    """Detect available RAM and VRAM on Windows, macOS, or Linux."""
    hw: HardwareInfo = {"gpu_name": "Не определена", "vram_gb": 0.0, "ram_gb": 8.0}
    if sys.platform == "win32":
        ram_gb = _probe_windows_ram_gb()
        if ram_gb is not None:
            hw["ram_gb"] = ram_gb
    elif sys.platform == "darwin":
        if _probe_macos_hardware(hw):
            return hw
    else:
        ram_gb = _probe_linux_ram_gb()
        if ram_gb is not None:
            hw["ram_gb"] = ram_gb
    _probe_nvidia_gpus(hw)
    return hw


def classify_model_fit(vram_min: float, size_gb: float, hw: HardwareInfo) -> str:
    """Classify model load tier: green, orange, red, or custom."""
    if size_gb <= 0 or vram_min <= 0:
        return "custom"
    raw_vram = hw.get("vram_gb")
    raw_ram = hw.get("ram_gb")
    raw_gpu = hw.get("gpu_name")
    vram_gb = 0.0 if raw_vram is None else float(raw_vram)
    ram_gb = 8.0 if raw_ram is None else float(raw_ram)
    gpu_name = "" if raw_gpu is None else str(raw_gpu)
    if "Apple Silicon" in gpu_name:
        return "green" if vram_min <= max(0.0, ram_gb - 2.5) else "red"
    eff_vram = max(0.0, vram_gb - 1.0)
    eff_total = eff_vram + max(0.0, ram_gb - 3.5)
    if eff_vram > 0 and vram_min <= eff_vram:
        return "green"
    if vram_min <= eff_total:
        return "orange"
    return "red"

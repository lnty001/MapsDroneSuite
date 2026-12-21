"""GPU detection and array backend selection.

MapsDrone looks for an installed GPU at start-up and routes heavy numeric work
(IDW, kriging, grid differencing, point filtering) to it when possible:

* NVIDIA CUDA through CuPy (preferred) or PyTorch
* AMD / Intel / Apple through PyTorch (ROCm / XPU / MPS) or OpenCL detection
* Falls back to multi-threaded NumPy on the CPU

Every algorithm in ``mapsdrone.core`` is written against the ``xp`` array
namespace returned by :func:`backend`, so the same code runs on CPU and GPU.
"""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
from dataclasses import dataclass, field

import numpy as np


@dataclass
class GPUInfo:
    available: bool = False
    vendor: str = "none"
    name: str = "CPU only"
    memory_mb: int = 0
    backend: str = "numpy"  # numpy | cupy | torch
    driver: str = ""
    devices: list = field(default_factory=list)
    notes: list = field(default_factory=list)

    def summary(self) -> str:
        if not self.available:
            cores = os.cpu_count() or 1
            return f"CPU ({cores} threads, NumPy)"
        mem = f", {self.memory_mb / 1024:.1f} GB" if self.memory_mb else ""
        return f"{self.name}{mem} [{self.backend}]"


_INFO: GPUInfo | None = None
_FORCE_CPU = os.environ.get("MAPSDRONE_FORCE_CPU", "0") == "1"


def _probe_nvidia_smi(info: GPUInfo):
    exe = shutil.which("nvidia-smi")
    if not exe:
        return
    try:
        out = subprocess.run(
            [exe, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        ).stdout.strip()
    except Exception as exc:  # pragma: no cover - hardware dependent
        info.notes.append(f"nvidia-smi failed: {exc}")
        return
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            info.devices.append({"vendor": "NVIDIA", "name": parts[0], "memory_mb": int(float(parts[1])), "driver": parts[2]})


def _probe_opencl(info: GPUInfo):
    try:
        import pyopencl as cl  # type: ignore
    except Exception:
        return
    try:
        for plat in cl.get_platforms():
            for dev in plat.get_devices():
                if dev.type & cl.device_type.GPU:
                    info.devices.append({"vendor": plat.vendor, "name": dev.name.strip(),
                                         "memory_mb": int(dev.global_mem_size / 2**20), "driver": dev.driver_version})
    except Exception as exc:  # pragma: no cover
        info.notes.append(f"OpenCL probe failed: {exc}")


def detect(force_refresh: bool = False) -> GPUInfo:
    """Detect the best compute device on this machine."""
    global _INFO
    if _INFO is not None and not force_refresh:
        return _INFO
    info = GPUInfo()
    _probe_nvidia_smi(info)
    _probe_opencl(info)

    if not _FORCE_CPU:
        # 1. CuPy (CUDA / ROCm)
        try:
            import cupy as cp  # type: ignore
            n = cp.cuda.runtime.getDeviceCount()
            if n > 0:
                props = cp.cuda.runtime.getDeviceProperties(0)
                info.available = True
                info.backend = "cupy"
                info.vendor = "NVIDIA" if not getattr(cp.cuda.runtime, "is_hip", False) else "AMD"
                info.name = props["name"].decode() if isinstance(props["name"], bytes) else str(props["name"])
                info.memory_mb = int(props["totalGlobalMem"] / 2**20)
        except Exception as exc:
            info.notes.append(f"CuPy unavailable: {type(exc).__name__}")
        # 2. PyTorch (CUDA, ROCm, Apple MPS, Intel XPU)
        if not info.available:
            try:
                import torch  # type: ignore
                if torch.cuda.is_available():
                    info.available, info.backend = True, "torch"
                    info.name = torch.cuda.get_device_name(0)
                    info.vendor = "AMD" if getattr(torch.version, "hip", None) else "NVIDIA"
                    info.memory_mb = int(torch.cuda.get_device_properties(0).total_memory / 2**20)
                elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                    info.available, info.backend, info.vendor, info.name = True, "torch", "Apple", "Apple GPU (MPS)"
                elif hasattr(torch, "xpu") and torch.xpu.is_available():
                    info.available, info.backend, info.vendor = True, "torch", "Intel"
                    info.name = torch.xpu.get_device_name(0)
            except Exception as exc:
                info.notes.append(f"PyTorch unavailable: {type(exc).__name__}")

    if not info.available and info.devices:
        d = info.devices[0]
        info.notes.append(
            f"GPU '{d['name']}' found but no GPU array library installed. "
            "Install CuPy (pip install cupy-cuda12x) or PyTorch to enable acceleration.")
    info.notes.append(f"Host: {platform.system()} {platform.machine()}, {os.cpu_count()} CPU threads")
    _INFO = info
    return info


def backend():
    """Return (xp, name): an array namespace with the NumPy API."""
    info = detect()
    if info.available and info.backend == "cupy":
        import cupy as cp  # type: ignore
        return cp, "cupy"
    return np, "numpy"


def to_device(a):
    xp, name = backend()
    return xp.asarray(a) if name != "numpy" else np.asarray(a)


def to_host(a):
    if hasattr(a, "get"):
        return a.get()
    if hasattr(a, "cpu"):
        return a.cpu().numpy()
    return np.asarray(a)


def batched_solve(A, b):
    """Solve many small linear systems, on GPU when available (used by kriging)."""
    info = detect()
    if info.available and info.backend == "cupy":
        import cupy as cp  # type: ignore
        return cp.linalg.solve(cp.asarray(A), cp.asarray(b)).get()
    if info.available and info.backend == "torch":
        import torch  # type: ignore
        dev = "cuda" if torch.cuda.is_available() else ("mps" if info.vendor == "Apple" else "cpu")
        dtype = torch.float32 if dev == "mps" else torch.float64
        At = torch.as_tensor(A, dtype=dtype, device=dev)
        bt = torch.as_tensor(b, dtype=dtype, device=dev)
        return torch.linalg.solve(At, bt).cpu().numpy().astype(np.float64)
    return np.linalg.solve(A, b)


def odm_gpu_flag() -> bool:
    """True when OpenDroneMap should use its GPU docker image (CUDA feature extraction)."""
    info = detect()
    return info.available and info.vendor == "NVIDIA" or any(d.get("vendor") == "NVIDIA" for d in info.devices)

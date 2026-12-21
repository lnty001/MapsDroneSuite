"""GPU detection and array backend selection.

MapsDrone looks for an installed GPU at start-up and routes heavy numeric work
(IDW, kriging, grid differencing, point filtering) to it when possible:

* NVIDIA CUDA through CuPy or PyTorch when installed (running from source)
* Any GPU with an OpenCL driver (NVIDIA GeForce/RTX/Quadro, AMD Radeon, Intel Arc/Iris)
  through OpenCV's OpenCL engine; this needs nothing but the normal graphics driver,
  so it also works in the packaged Windows app
* AMD / Intel / Apple through PyTorch (ROCm / XPU / MPS)
* Falls back to multi-threaded NumPy/OpenCV on the CPU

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
    backend: str = "numpy"  # numpy | cupy | torch | opencl
    driver: str = ""
    devices: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    opencl: bool = False     # OpenCV image operations run on the GPU through OpenCL

    def summary(self) -> str:
        if not self.available:
            cores = os.cpu_count() or 1
            return f"CPU ({cores} threads, NumPy)"
        mem = f", {self.memory_mb / 1024:.1f} GB" if self.memory_mb else ""
        api = {"cupy": "CUDA", "torch": "PyTorch", "opencl": "OpenCL"}.get(self.backend, self.backend)
        if self.opencl and self.backend != "opencl":
            api += " + OpenCL"
        return f"{self.name}{mem} [{api}]"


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


_OCL_GPU = 4  # cv2.ocl.Device.TYPE_GPU


def _probe_opencv_ocl(info: GPUInfo):
    """OpenCL devices through OpenCV (works with the stock graphics driver of any vendor)."""
    try:
        import cv2
        if not cv2.ocl.haveOpenCL():
            return None
        cv2.ocl.setUseOpenCL(True)
        dev = cv2.ocl.Device.getDefault()
        allow_cpu = os.environ.get("MAPSDRONE_OPENCL_CPU", "0") == "1"   # testing on machines without a GPU
        if not dev.available() or (not (dev.type() & _OCL_GPU) and not allow_cpu):
            cv2.ocl.setUseOpenCL(False)
            return None
        d = {"vendor": dev.vendorName().strip(), "name": dev.name().strip(), "memory_mb": int(dev.globalMemSize() / 2**20),
             "driver": dev.driverVersion().strip(), "api": "OpenCL"}
        if not any(x["name"] == d["name"] for x in info.devices):
            info.devices.append(d)
        return d
    except Exception as exc:  # pragma: no cover - driver dependent
        info.notes.append(f"OpenCL probe failed: {type(exc).__name__}: {exc}")
        return None


def opencl_enabled() -> bool:
    """True when OpenCV image operations (remap, filters, matching) should run on the GPU via OpenCL."""
    info = detect()
    return info.opencl and not _FORCE_CPU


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

    ocl = None if _FORCE_CPU else _probe_opencv_ocl(info)
    if ocl:
        info.opencl = True
        if not info.available:
            info.available, info.backend = True, "opencl"
            info.name, info.vendor, info.memory_mb, info.driver = ocl["name"], ocl["vendor"], ocl["memory_mb"], ocl["driver"]
        info.notes.append(f"OpenCL GPU acceleration: {ocl['name']} ({ocl['vendor']}, driver {ocl['driver']})")
    if not info.available and info.devices:
        d = info.devices[0]
        info.notes.append(
            f"GPU '{d['name']}' found but its OpenCL driver is not available. Update the graphics driver "
            "(NVIDIA / AMD / Intel) to enable GPU acceleration.")
    if len(info.devices) > 1:
        info.notes.append("GPUs found: " + "; ".join(f"{d['name']} ({d.get('memory_mb', 0) // 1024} GB)" for d in info.devices))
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

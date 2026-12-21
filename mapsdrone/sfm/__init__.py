"""MapsDrone native photogrammetry engine.

Raw drone images -> camera calibration -> features -> matching -> structure from motion
-> bundle adjustment with GNSS/RTK and GCPs -> dense multi-view matching -> point cloud,
DSM, DTM and true orthophoto. Everything runs inside MapsDrone (no external programs),
on the GPU when one is available.
"""
from .pipeline import PhotogrammetryOptions, run_pipeline  # noqa: F401

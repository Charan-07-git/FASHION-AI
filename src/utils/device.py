"""
Device utilities — auto-detect CUDA, report GPU info.
"""
from __future__ import annotations

import torch


def get_device(preferred: str = "cuda") -> torch.device:
    """Return the best available torch.device."""
    if preferred == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_device_info() -> dict:
    """Return a dict with GPU / device details."""
    info: dict = {"device": str(get_device()), "cuda_available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        info["gpu_memory_gb"] = round(props.total_memory / (1024 ** 3), 2)
        info["gpu_compute_capability"] = f"{props.major}.{props.minor}"
    return info

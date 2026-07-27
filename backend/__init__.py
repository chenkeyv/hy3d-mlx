"""Exact-FP16 MLX building blocks for Hy3D-MLX.

Submodules are intentionally not imported here.  Keeping package import light lets
metadata and preprocessing tools operate without initializing an MLX Metal device.
"""

from __future__ import annotations

__all__ = [
    "dinov2",
    "dit",
    "layers",
    "preprocess",
    "scheduler",
    "weights",
]

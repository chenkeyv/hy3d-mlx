# Copyright (C) 2025 Tencent. All rights reserved.
#
# Licensed under the Tencent Hunyuan 3D 2.0 Community License Agreement.
#
# Modified in 2026: translated the official image and multiview preprocessing
# path to a file-oriented NumPy/OpenCV implementation for MLX. The DINO stage
# preserves the official FP16 cast before resize and normalization.
#
# Source: Tencent-Hunyuan/Hunyuan3D-2
# commit f8db63096c8282cb27354314d896feba5ba6ff8a
# hy3dgen/shapegen/preprocessors.py
# hy3dgen/shapegen/models/conditioner.py

"""Official Hunyuan3D-2 image preprocessing for the MLX backend."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image


VIEW_TO_INDEX = {
    "front": 0,
    "left": 1,
    "back": 2,
    "right": 3,
}
DINOV2_MEAN_FP16 = np.asarray([0.485, 0.456, 0.406], dtype=np.float16)
DINOV2_STD_FP16 = np.asarray([0.229, 0.224, 0.225], dtype=np.float16)


def array_to_tensor(array: np.ndarray) -> np.ndarray:
    """Convert HWC uint8 data to one NCHW float32 tensor in ``[-1, 1]``."""

    value = np.asarray(array).astype(np.float32)
    value = value / 255.0 * 2.0 - 1.0
    return np.ascontiguousarray(np.transpose(value, (2, 0, 1))[None])


def recenter(
    image: np.ndarray,
    border_ratio: float = 0.15,
) -> tuple[np.ndarray, np.ndarray]:
    """Recenter an RGB/RGBA image on the official white square canvas."""

    if not 0.0 <= border_ratio < 1.0:
        raise ValueError("Border ratio must be in [0, 1)")
    value = np.asarray(image)
    if value.ndim != 3 or value.shape[-1] not in (3, 4):
        raise ValueError("Image must be HWC RGB or RGBA data")
    if value.dtype != np.uint8:
        value = np.clip(value, 0, 255).astype(np.uint8)

    if value.shape[-1] == 4:
        alpha = value[..., 3]
    else:
        alpha = np.full(value.shape[:2], 255, dtype=np.uint8)
        value = np.concatenate([value, alpha[..., None]], axis=-1)

    height, width, channels = value.shape
    canvas_size = max(height, width)
    result = np.zeros(
        (canvas_size, canvas_size, channels),
        dtype=np.uint8,
    )
    coordinates = np.nonzero(alpha)
    if not coordinates[0].size:
        raise ValueError("Input image is empty")
    row_min, row_max = coordinates[0].min(), coordinates[0].max()
    column_min, column_max = coordinates[1].min(), coordinates[1].max()
    subject_height = int(row_max - row_min)
    subject_width = int(column_max - column_min)
    if subject_height == 0 or subject_width == 0:
        raise ValueError("Input image is empty")

    desired_size = int(canvas_size * (1.0 - border_ratio))
    scale = desired_size / max(subject_height, subject_width)
    resized_height = int(subject_height * scale)
    resized_width = int(subject_width * scale)
    if resized_height < 1 or resized_width < 1:
        raise ValueError("Recenter operation produced an empty subject")
    row_start = (canvas_size - resized_height) // 2
    column_start = (canvas_size - resized_width) // 2
    row_end = row_start + resized_height
    column_end = column_start + resized_width

    # The official crop intentionally uses the exclusive extrema shown here.
    cropped = value[row_min:row_max, column_min:column_max]
    result[row_start:row_end, column_start:column_end] = cv2.resize(
        cropped,
        (resized_width, resized_height),
        interpolation=cv2.INTER_AREA,
    )

    background = np.full(
        (canvas_size, canvas_size, 3),
        255,
        dtype=np.uint8,
    )
    result_alpha = result[..., 3:].astype(np.float32) / 255.0
    rgb = result[..., :3] * result_alpha + background * (1.0 - result_alpha)
    mask = np.clip(result_alpha * 255.0, 0, 255).astype(np.uint8)
    return np.clip(rgb, 0, 255).astype(np.uint8), mask


def _source_array(image: Any) -> tuple[np.ndarray, bool]:
    if isinstance(image, (str, Path)):
        value = cv2.imread(str(Path(image)), cv2.IMREAD_UNCHANGED)
        if value is None:
            raise FileNotFoundError(f"Could not read image: {image}")
        return value, True
    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGBA")), False
    value = np.asarray(image)
    return value, False


def load_image_with_mask(
    image: Any,
    *,
    size: int = 512,
    border_ratio: float = 0.15,
) -> tuple[np.ndarray, np.ndarray]:
    """Load one source and return image/mask tensors in official NCHW layout."""

    if size < 1:
        raise ValueError("Image size must be positive")
    source, source_is_opencv = _source_array(image)
    recentered, mask = recenter(source, border_ratio=border_ratio)
    if source_is_opencv:
        recentered = cv2.cvtColor(recentered, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(
        recentered,
        (size, size),
        interpolation=cv2.INTER_CUBIC,
    )
    resized_mask = cv2.resize(
        mask,
        (size, size),
        interpolation=cv2.INTER_NEAREST,
    )
    if resized_mask.ndim == 2:
        resized_mask = resized_mask[..., None]
    return array_to_tensor(resized), array_to_tensor(resized_mask)


def load_image(
    image: Any,
    *,
    size: int = 512,
    border_ratio: float = 0.15,
) -> np.ndarray:
    """Load one source as ``[1, 3, size, size]`` float32 in ``[-1, 1]``."""

    pixels, _ = load_image_with_mask(
        image,
        size=size,
        border_ratio=border_ratio,
    )
    return pixels


def preprocess_multiview(
    images: Mapping[str, Any],
    *,
    size: int = 512,
    border_ratio: float = 0.15,
) -> tuple[np.ndarray, np.ndarray, tuple[int, ...]]:
    """Preprocess and angularly sort a mapping of official view-tagged images."""

    if not images:
        raise ValueError("At least one multiview image is required")
    unknown = sorted(set(images) - set(VIEW_TO_INDEX))
    if unknown:
        raise ValueError(f"Unsupported view tags: {unknown}")
    ordered = sorted(images.items(), key=lambda item: VIEW_TO_INDEX[item[0]])
    image_tensors = []
    mask_tensors = []
    view_indices = []
    for view, image in ordered:
        pixels, mask = load_image_with_mask(
            image,
            size=size,
            border_ratio=border_ratio,
        )
        image_tensors.append(pixels)
        mask_tensors.append(mask)
        view_indices.append(VIEW_TO_INDEX[view])
    return (
        np.ascontiguousarray(np.concatenate(image_tensors, axis=0)[None]),
        np.ascontiguousarray(np.concatenate(mask_tensors, axis=0)[None]),
        tuple(view_indices),
    )


def dino_transform_fp16(
    image_chw_m1p1: np.ndarray,
    *,
    image_size: int = 518,
) -> np.ndarray:
    """Apply the official FP16-before-resize DINO transform as NHWC data."""

    image = np.asarray(image_chw_m1p1)
    if image.ndim != 3 or image.shape[0] != 3:
        raise ValueError(f"Expected DINO input [3,H,W], got {image.shape}")
    if image_size < 1:
        raise ValueError("DINO image size must be positive")
    if not np.isfinite(image).all():
        raise ValueError("DINO input contains NaN or Inf")

    image_01_fp16 = (
        (image.astype(np.float32) + 1.0) / 2.0
    ).astype(np.float16)
    image_hwc_fp32 = np.transpose(image_01_fp16, (1, 2, 0)).astype(np.float32)
    resized_fp16 = cv2.resize(
        image_hwc_fp32,
        (image_size, image_size),
        interpolation=cv2.INTER_LINEAR,
    ).astype(np.float16)
    centered_fp16 = (resized_fp16 - DINOV2_MEAN_FP16).astype(np.float16)
    normalized_fp16 = (centered_fp16 / DINOV2_STD_FP16).astype(np.float16)
    return np.ascontiguousarray(normalized_fp16[None])


# Descriptive alias for callers comparing directly with the official backend.
official_dino_transform_numpy = dino_transform_fp16


__all__ = [
    "DINOV2_MEAN_FP16",
    "DINOV2_STD_FP16",
    "VIEW_TO_INDEX",
    "array_to_tensor",
    "dino_transform_fp16",
    "load_image",
    "load_image_with_mask",
    "official_dino_transform_numpy",
    "preprocess_multiview",
    "recenter",
]

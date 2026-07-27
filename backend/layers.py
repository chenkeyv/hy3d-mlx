# Copyright (C) 2025 Tencent. All rights reserved.
# Copyright 2023 Meta AI and The Hugging Face Inc. team. All rights reserved.
#
# Tencent-derived portions are licensed under the Tencent Hunyuan 3D 2.0
# Community License Agreement. DINOv2-derived portions are licensed under the
# Apache License, Version 2.0.
#
# MODIFIED FILE NOTICE: translated the numerical behavior required by the
# official PyTorch and Transformers implementations to Apple MLX in 2026.
# FP16 inputs use FP32 normalization and activation intermediates to match the
# source frameworks' inference behavior.
#
# Sources:
# - Tencent-Hunyuan/Hunyuan3D-2, commit f8db63096c8282cb27354314d896feba5ba6ff8a
#   hy3dgen/shapegen/models/denoisers/hunyuan3ddit.py
#   hy3dgen/shapegen/models/autoencoders/attention_blocks.py
# - huggingface/transformers 4.48.3, transformers/models/dinov2/modeling_dinov2.py

"""Framework-level numerical operations shared by the official translations."""

from __future__ import annotations

import math
from collections.abc import Sequence

import mlx.core as mx
import mlx.nn as nn


def gelu_tanh(value: mx.array) -> mx.array:
    """Evaluate PyTorch's tanh-approximated GELU with FP32 intermediates."""

    output_dtype = value.dtype
    work = value.astype(mx.float32)
    polynomial = work + 0.044715 * mx.power(work, 3)
    cdf = 1.0 + mx.tanh(math.sqrt(2.0 / math.pi) * polynomial)
    return (work * 0.5 * cdf).astype(output_dtype)


def gelu_erf(value: mx.array) -> mx.array:
    """Evaluate the exact GELU used by the official VAE and DINOv2 MLPs."""

    output_dtype = value.dtype
    work = value.astype(mx.float32)
    gaussian_cdf = 0.5 * (1.0 + mx.erf(work * (1.0 / math.sqrt(2.0))))
    return (work * gaussian_cdf).astype(output_dtype)


class GELU(nn.Module):
    """Parameter-free GELU module mirroring ``torch.nn.GELU``."""

    def __init__(self, *, approximate: str = "none"):
        super().__init__()
        if approximate not in {"none", "tanh"}:
            raise ValueError(f"Unsupported GELU approximation: {approximate!r}")
        self.approximate = approximate

    def __call__(self, value: mx.array) -> mx.array:
        if self.approximate == "tanh":
            return gelu_tanh(value)
        return gelu_erf(value)


class LayerNorm(nn.Module):
    """LayerNorm with PyTorch-compatible FP32 statistic accumulation."""

    def __init__(self, dims: int, eps: float = 1e-6, affine: bool = True):
        super().__init__()
        if dims <= 0:
            raise ValueError("LayerNorm dimensions must be positive")
        if eps <= 0:
            raise ValueError("LayerNorm epsilon must be positive")
        self.dims = dims
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = mx.ones((dims,))
            self.bias = mx.zeros((dims,))

    def __call__(self, value: mx.array) -> mx.array:
        output_dtype = value.dtype
        work = value.astype(mx.float32)
        centered = work - mx.mean(work, axis=-1, keepdims=True)
        variance = mx.mean(mx.square(centered), axis=-1, keepdims=True)
        normalized = centered * mx.rsqrt(variance + self.eps)
        if self.affine:
            normalized = (
                normalized * self.weight.astype(mx.float32)
                + self.bias.astype(mx.float32)
            )
        return normalized.astype(output_dtype)


def scaled_dot_product_attention(
    query: mx.array,
    key: mx.array,
    value: mx.array,
    *,
    scale: float | None = None,
) -> mx.array:
    """Apply SDPA to tensors laid out as batch, heads, tokens, width."""

    attention_scale = scale
    if attention_scale is None:
        attention_scale = query.shape[-1] ** -0.5
    return mx.fast.scaled_dot_product_attention(
        query,
        key,
        value,
        scale=attention_scale,
    )


# Retain the short public name used by the backend tests and model modules.
sdpa = scaled_dot_product_attention


def apply_sequential(
    modules: Sequence[nn.Module],
    value: mx.array,
) -> mx.array:
    """Apply an MLX module list in the same order as PyTorch Sequential."""

    output = value
    for module in modules:
        output = module(output)
    return output


__all__ = [
    "GELU",
    "LayerNorm",
    "apply_sequential",
    "gelu_erf",
    "gelu_tanh",
    "scaled_dot_product_attention",
    "sdpa",
]

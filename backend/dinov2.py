# Copyright 2023 Meta AI and The Hugging Face Inc. team. All rights reserved.
# Copyright (C) 2025 Tencent. All rights reserved.
#
# DINOv2-derived portions are licensed under the Apache License, Version 2.0.
# Tencent-derived portions are licensed under the Tencent Hunyuan 3D 2.0
# Community License Agreement.
#
# Modified in 2026: clean-room MLX translation of the inference-only DINOv2
# conditioner used by Tencent's official Hunyuan3D-2 multiview pipeline.
#
# Sources:
# - Tencent-Hunyuan/Hunyuan3D-2, commit f8db63096c8282cb27354314d896feba5ba6ff8a
#   hy3dgen/shapegen/models/conditioner.py
# - huggingface/transformers 4.48.3
#   transformers/models/dinov2/configuration_dinov2.py
#   transformers/models/dinov2/modeling_dinov2.py

"""Inference-only MLX DINOv2 for Tencent's fixed-resolution conditioner.

The module hierarchy intentionally matches the parameter names emitted by
Transformers 4.48.3.  Images use MLX's channels-last ``NHWC`` layout; the
checkpoint loader performs the sole required layout change on the patch
convolution (PyTorch ``OIHW`` to MLX ``OHWI``).
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .layers import LayerNorm, gelu_erf


OFFICIAL_IMAGE_SIZE = 518
OFFICIAL_VIEW_COUNT = 4
_INITIALIZER_RANGE = 0.02


@dataclass(frozen=True)
class Dinov2ModelOutput:
    """Inference subset of Transformers' DINOv2 base-model output."""

    last_hidden_state: mx.array
    pooler_output: mx.array


@dataclass(frozen=True)
class _Dinov2Config:
    hidden_size: int
    num_attention_heads: int
    num_hidden_layers: int
    intermediate_size: int
    image_size: int
    patch_size: int
    num_channels: int
    use_swiglu_ffn: bool
    layer_norm_eps: float
    layerscale_value: float
    qkv_bias: bool


def _validate_config(config: _Dinov2Config) -> None:
    positive = {
        "hidden_size": config.hidden_size,
        "num_attention_heads": config.num_attention_heads,
        "num_hidden_layers": config.num_hidden_layers,
        "intermediate_size": config.intermediate_size,
        "image_size": config.image_size,
        "patch_size": config.patch_size,
        "num_channels": config.num_channels,
    }
    for name, value in positive.items():
        if value <= 0:
            raise ValueError(f"{name} must be positive")
    if config.hidden_size % config.num_attention_heads:
        raise ValueError("hidden_size must be divisible by num_attention_heads")
    if config.image_size % config.patch_size:
        raise ValueError("image_size must be divisible by patch_size")
    if config.layer_norm_eps <= 0:
        raise ValueError("layer_norm_eps must be positive")


class Dinov2PatchEmbeddings(nn.Module):
    """Convert a channels-last image to a sequence of non-overlapping patches."""

    def __init__(self, config: _Dinov2Config) -> None:
        super().__init__()
        self.image_size = config.image_size
        self.patch_size = config.patch_size
        self.num_channels = config.num_channels
        self.num_patches = (config.image_size // config.patch_size) ** 2
        self.projection = nn.Conv2d(
            config.num_channels,
            config.hidden_size,
            kernel_size=config.patch_size,
            stride=config.patch_size,
            bias=True,
        )

    def __call__(self, pixel_values: mx.array) -> mx.array:
        if pixel_values.ndim != 4:
            raise ValueError("pixel_values must have shape (batch, height, width, channels)")
        _, height, width, channels = pixel_values.shape
        if channels != self.num_channels:
            raise ValueError(
                f"Expected {self.num_channels} image channels but received {channels}"
            )
        if height != self.image_size or width != self.image_size:
            raise ValueError(
                f"Expected a fixed {self.image_size}x{self.image_size} image "
                f"but received {height}x{width}"
            )
        embeddings = self.projection(pixel_values)
        return embeddings.reshape(embeddings.shape[0], -1, embeddings.shape[-1])


class Dinov2Embeddings(nn.Module):
    """Construct the CLS, optional mask, patch, and position embeddings."""

    def __init__(self, config: _Dinov2Config) -> None:
        super().__init__()
        self.cls_token = (
            mx.random.normal((1, 1, config.hidden_size)) * _INITIALIZER_RANGE
        )
        self.mask_token = mx.zeros((1, config.hidden_size))
        self.patch_embeddings = Dinov2PatchEmbeddings(config)
        self.position_embeddings = (
            mx.random.normal(
                (1, self.patch_embeddings.num_patches + 1, config.hidden_size)
            )
            * _INITIALIZER_RANGE
        )

    def __call__(
        self,
        pixel_values: mx.array,
        bool_masked_pos: mx.array | None = None,
    ) -> mx.array:
        target_dtype = self.patch_embeddings.projection.weight.dtype
        embeddings = self.patch_embeddings(pixel_values.astype(target_dtype))

        if bool_masked_pos is not None:
            expected = embeddings.shape[:2]
            if bool_masked_pos.shape != expected:
                raise ValueError(
                    f"bool_masked_pos has shape {bool_masked_pos.shape}; expected {expected}"
                )
            embeddings = mx.where(
                bool_masked_pos[..., None],
                self.mask_token.astype(embeddings.dtype)[None, ...],
                embeddings,
            )

        batch_size = embeddings.shape[0]
        cls_tokens = mx.broadcast_to(
            self.cls_token.astype(embeddings.dtype),
            (batch_size, 1, embeddings.shape[-1]),
        )
        embeddings = mx.concatenate([cls_tokens, embeddings], axis=1)
        return embeddings + self.position_embeddings.astype(embeddings.dtype)


class Dinov2SelfAttention(nn.Module):
    def __init__(self, config: _Dinov2Config) -> None:
        super().__init__()
        self.num_attention_heads = config.num_attention_heads
        self.attention_head_size = config.hidden_size // config.num_attention_heads
        self.all_head_size = config.hidden_size
        self.query = nn.Linear(
            config.hidden_size, config.hidden_size, bias=config.qkv_bias
        )
        self.key = nn.Linear(
            config.hidden_size, config.hidden_size, bias=config.qkv_bias
        )
        self.value = nn.Linear(
            config.hidden_size, config.hidden_size, bias=config.qkv_bias
        )

    def _transpose_for_scores(self, values: mx.array) -> mx.array:
        batch_size, sequence_length, _ = values.shape
        values = values.reshape(
            batch_size,
            sequence_length,
            self.num_attention_heads,
            self.attention_head_size,
        )
        return values.transpose(0, 2, 1, 3)

    def __call__(self, hidden_states: mx.array) -> mx.array:
        query = self._transpose_for_scores(self.query(hidden_states))
        key = self._transpose_for_scores(self.key(hidden_states))
        value = self._transpose_for_scores(self.value(hidden_states))
        context = mx.fast.scaled_dot_product_attention(
            query,
            key,
            value,
            scale=1.0 / math.sqrt(self.attention_head_size),
        )
        context = context.transpose(0, 2, 1, 3)
        return context.reshape(context.shape[0], context.shape[1], self.all_head_size)


class Dinov2SelfOutput(nn.Module):
    def __init__(self, config: _Dinov2Config) -> None:
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size, bias=True)

    def __call__(
        self,
        hidden_states: mx.array,
        input_tensor: mx.array | None = None,
    ) -> mx.array:
        del input_tensor
        return self.dense(hidden_states)


class Dinov2Attention(nn.Module):
    def __init__(self, config: _Dinov2Config) -> None:
        super().__init__()
        self.attention = Dinov2SelfAttention(config)
        self.output = Dinov2SelfOutput(config)

    def __call__(self, hidden_states: mx.array) -> mx.array:
        return self.output(self.attention(hidden_states), hidden_states)


class Dinov2LayerScale(nn.Module):
    def __init__(self, config: _Dinov2Config) -> None:
        super().__init__()
        self.lambda1 = mx.full((config.hidden_size,), config.layerscale_value)

    def __call__(self, hidden_states: mx.array) -> mx.array:
        return hidden_states * self.lambda1


class Dinov2MLP(nn.Module):
    def __init__(self, config: _Dinov2Config) -> None:
        super().__init__()
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size, bias=True)
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size, bias=True)

    def __call__(self, hidden_states: mx.array) -> mx.array:
        return self.fc2(gelu_erf(self.fc1(hidden_states)))


class Dinov2SwiGLUFFN(nn.Module):
    def __init__(self, config: _Dinov2Config) -> None:
        super().__init__()
        self.weights_in = nn.Linear(
            config.hidden_size, 2 * config.intermediate_size, bias=True
        )
        self.weights_out = nn.Linear(
            config.intermediate_size, config.hidden_size, bias=True
        )

    def __call__(self, hidden_states: mx.array) -> mx.array:
        gate, value = mx.split(self.weights_in(hidden_states), 2, axis=-1)
        return self.weights_out(nn.silu(gate) * value)


class Dinov2Layer(nn.Module):
    def __init__(self, config: _Dinov2Config) -> None:
        super().__init__()
        self.norm1 = LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.attention = Dinov2Attention(config)
        self.layer_scale1 = Dinov2LayerScale(config)
        self.norm2 = LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mlp = (
            Dinov2SwiGLUFFN(config)
            if config.use_swiglu_ffn
            else Dinov2MLP(config)
        )
        self.layer_scale2 = Dinov2LayerScale(config)

    def __call__(self, hidden_states: mx.array) -> mx.array:
        attention_output = self.attention(self.norm1(hidden_states))
        hidden_states = hidden_states + self.layer_scale1(attention_output)
        layer_output = self.mlp(self.norm2(hidden_states))
        return hidden_states + self.layer_scale2(layer_output)


class Dinov2Encoder(nn.Module):
    def __init__(self, config: _Dinov2Config) -> None:
        super().__init__()
        self.layer = [Dinov2Layer(config) for _ in range(config.num_hidden_layers)]

    def __call__(self, hidden_states: mx.array) -> mx.array:
        for layer_module in self.layer:
            hidden_states = layer_module(hidden_states)
        return hidden_states


class Dinov2Model(nn.Module):
    """Bare DINOv2 transformer returning its final normalized token sequence."""

    def __init__(
        self,
        *,
        hidden_size: int,
        num_heads: int,
        num_layers: int,
        intermediate_size: int,
        image_size: int,
        patch_size: int,
        num_channels: int,
        use_swiglu_ffn: bool,
        layer_norm_eps: float,
        layerscale_value: float,
        qkv_bias: bool,
    ) -> None:
        super().__init__()
        config = _Dinov2Config(
            hidden_size=hidden_size,
            num_attention_heads=num_heads,
            num_hidden_layers=num_layers,
            intermediate_size=intermediate_size,
            image_size=image_size,
            patch_size=patch_size,
            num_channels=num_channels,
            use_swiglu_ffn=use_swiglu_ffn,
            layer_norm_eps=layer_norm_eps,
            layerscale_value=layerscale_value,
            qkv_bias=qkv_bias,
        )
        _validate_config(config)
        self.embeddings = Dinov2Embeddings(config)
        self.encoder = Dinov2Encoder(config)
        self.layernorm = LayerNorm(hidden_size, eps=layer_norm_eps)
        self.image_size = image_size
        self.hidden_size = hidden_size
        self.num_patches = (image_size // patch_size) ** 2

    def __call__(
        self,
        pixel_values: mx.array,
        bool_masked_pos: mx.array | None = None,
    ) -> Dinov2ModelOutput:
        embeddings = self.embeddings(pixel_values, bool_masked_pos=bool_masked_pos)
        sequence_output = self.layernorm(self.encoder(embeddings))
        return Dinov2ModelOutput(
            last_hidden_state=sequence_output,
            pooler_output=sequence_output[:, 0, :],
        )


class DinoImageEncoder(nn.Module):
    """Tencent conditioner wrapper around the fixed 518-pixel DINOv2 body."""

    def __init__(self, **model_config: object) -> None:
        super().__init__()
        image_size = int(model_config.get("image_size", 0))
        if image_size != OFFICIAL_IMAGE_SIZE:
            raise ValueError(
                f"Tencent's official conditioner requires image_size={OFFICIAL_IMAGE_SIZE}"
            )
        self.model = Dinov2Model(**model_config)
        self.model.eval()
        self.model.freeze()

    def __call__(self, image: mx.array) -> mx.array:
        return self.model(image).last_hidden_state

    def unconditional_embedding(
        self,
        batch_size: int,
        *,
        num_views: int = 1,
    ) -> mx.array:
        if batch_size <= 0 or num_views <= 0:
            raise ValueError("batch_size and num_views must be positive")
        return mx.zeros(
            (
                batch_size,
                num_views * (self.model.num_patches + 1),
                self.model.hidden_size,
            ),
            dtype=self.model.layernorm.weight.dtype,
        )


def get_1d_sincos_pos_embed_from_grid(
    embed_dim: int,
    pos: np.ndarray,
) -> np.ndarray:
    """Reproduce Tencent's NumPy sinusoidal view-embedding construction."""

    if embed_dim <= 0 or embed_dim % 2:
        raise ValueError("embed_dim must be a positive even integer")
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.0
    omega = 1.0 / (10000**omega)
    values = np.einsum("m,d->md", np.asarray(pos).reshape(-1), omega)
    return np.concatenate([np.sin(values), np.cos(values)], axis=1)


def add_view_embedding(
    hidden_states: mx.array,
    view_index: int,
    *,
    view_count: int = OFFICIAL_VIEW_COUNT,
) -> mx.array:
    """Add Tencent's fixed sinusoidal embedding for one multiview image."""

    if hidden_states.ndim != 3:
        raise ValueError("hidden_states must have shape (batch, tokens, hidden_size)")
    if view_count <= 0 or not 0 <= view_index < view_count:
        raise ValueError(f"view_index must be in [0, {view_count})")
    hidden_size = hidden_states.shape[-1]
    positions = np.arange(view_count, dtype=np.float32)
    embedding = get_1d_sincos_pos_embed_from_grid(hidden_size, positions)
    selected = embedding[view_index : view_index + 1].astype(np.float32)
    view_embedding = mx.array(selected)[None, ...].astype(hidden_states.dtype)
    return hidden_states + view_embedding


__all__ = [
    "DinoImageEncoder",
    "Dinov2Attention",
    "Dinov2Embeddings",
    "Dinov2Encoder",
    "Dinov2Layer",
    "Dinov2LayerScale",
    "Dinov2MLP",
    "Dinov2Model",
    "Dinov2ModelOutput",
    "Dinov2PatchEmbeddings",
    "Dinov2SelfAttention",
    "Dinov2SelfOutput",
    "Dinov2SwiGLUFFN",
    "OFFICIAL_IMAGE_SIZE",
    "OFFICIAL_VIEW_COUNT",
    "add_view_embedding",
    "get_1d_sincos_pos_embed_from_grid",
]

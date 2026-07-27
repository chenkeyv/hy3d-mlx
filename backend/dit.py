# Copyright (C) 2025 Tencent. All rights reserved.
#
# Licensed under the Tencent Hunyuan 3D 2.0 Community License Agreement.
#
# MODIFIED FILE NOTICE: translated Tencent's Hunyuan3DDiT inference classes
# from PyTorch/einops to Apple MLX in 2026. The class and parameter hierarchy
# follows the official checkpoint; tensor layout changes are explicit below.
#
# Source: Tencent-Hunyuan/Hunyuan3D-2
# commit f8db63096c8282cb27354314d896feba5ba6ff8a
# hy3dgen/shapegen/models/denoisers/hunyuan3ddit.py
#
# The architecture incorporates insights from the FLUX neural network
# architecture, as credited by Tencent's official NOTICE file.

"""Inference-only MLX translation of Tencent's official Hunyuan3DDiT."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from .layers import GELU, LayerNorm, apply_sequential, sdpa


def timestep_embedding(
    timesteps: mx.array,
    dim: int = 256,
    max_period: float = 10_000,
    time_factor: float = 1_000.0,
) -> mx.array:
    """Translate Tencent's sinusoidal timestep embedding exactly."""

    if dim <= 0:
        raise ValueError("Timestep embedding dimension must be positive")
    if max_period <= 0:
        raise ValueError("Timestep embedding max period must be positive")

    result_dtype = timesteps.dtype
    half_width = dim // 2
    scaled_time = timesteps.astype(mx.float32) * time_factor
    if half_width:
        frequency_steps = mx.arange(half_width, dtype=mx.float32) / half_width
        frequencies = mx.exp(-math.log(max_period) * frequency_steps)
        phase = scaled_time[:, None] * frequencies[None, :]
        result = mx.concatenate((mx.cos(phase), mx.sin(phase)), axis=-1)
    else:
        result = mx.zeros((timesteps.shape[0], 0), dtype=mx.float32)
    if dim % 2:
        padding = mx.zeros((result.shape[0], 1), dtype=mx.float32)
        result = mx.concatenate((result, padding), axis=-1)
    return result.astype(result_dtype)


class MLPEmbedder(nn.Module):
    """Official linear-SiLU-linear time/guidance projection."""

    def __init__(self, in_dim: int, hidden_dim: int):
        super().__init__()
        self.in_layer = nn.Linear(in_dim, hidden_dim, bias=True)
        self.out_layer = nn.Linear(hidden_dim, hidden_dim, bias=True)

    def __call__(self, value: mx.array) -> mx.array:
        return self.out_layer(nn.silu(self.in_layer(value)))


class RMSNorm(nn.Module):
    """Tencent RMSNorm, including its FP32 normalization and cast order."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        if dim <= 0:
            raise ValueError("RMSNorm dimensions must be positive")
        if eps <= 0:
            raise ValueError("RMSNorm epsilon must be positive")
        self.scale = mx.ones((dim,))
        self.eps = eps

    def __call__(self, value: mx.array) -> mx.array:
        result_dtype = value.dtype
        work = value.astype(mx.float32)
        mean_square = mx.mean(mx.square(work), axis=-1, keepdims=True)
        unit_rms = work * mx.rsqrt(mean_square + self.eps)
        return unit_rms.astype(result_dtype) * self.scale


def _qkv_heads(projected: mx.array, num_heads: int) -> tuple[mx.array, ...]:
    """Implement official ``B L (K H D) -> K B H L D`` arrangement."""

    batch_size, token_count, packed_width = projected.shape
    divisor = 3 * num_heads
    if packed_width % divisor:
        raise ValueError("Projected QKV width is incompatible with the head count")
    head_width = packed_width // divisor
    packed = projected.reshape(
        batch_size,
        token_count,
        3,
        num_heads,
        head_width,
    )
    packed = packed.transpose(2, 0, 3, 1, 4)
    return packed[0], packed[1], packed[2]


def attention(query: mx.array, key: mx.array, value: mx.array) -> mx.array:
    """Official attention result laid out as batch, tokens, joined heads."""

    attended = sdpa(query, key, value)
    batch_size, num_heads, token_count, head_width = attended.shape
    return attended.transpose(0, 2, 1, 3).reshape(
        batch_size,
        token_count,
        num_heads * head_width,
    )


class QKNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.query_norm = RMSNorm(dim)
        self.key_norm = RMSNorm(dim)

    def __call__(
        self,
        query: mx.array,
        key: mx.array,
        value: mx.array,
    ) -> tuple[mx.array, mx.array]:
        normalized_query = self.query_norm(query).astype(value.dtype)
        normalized_key = self.key_norm(key).astype(value.dtype)
        return normalized_query, normalized_key


class SelfAttention(nn.Module):
    """Official QKV, QK-normalization, attention, and output projection."""

    def __init__(self, dim: int, num_heads: int = 8, qkv_bias: bool = False):
        super().__init__()
        if dim % num_heads:
            raise ValueError("Attention width must be divisible by its head count")
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.norm = QKNorm(dim // num_heads)
        self.proj = nn.Linear(dim, dim, bias=True)

    def components(
        self,
        hidden_states: mx.array,
    ) -> tuple[mx.array, mx.array, mx.array]:
        query, key, value = _qkv_heads(self.qkv(hidden_states), self.num_heads)
        query, key = self.norm(query, key, value)
        return query, key, value

    def __call__(self, hidden_states: mx.array) -> mx.array:
        query, key, value = self.components(hidden_states)
        return self.proj(attention(query, key, value))


@dataclass
class ModulationOut:
    shift: mx.array
    scale: mx.array
    gate: mx.array


class Modulation(nn.Module):
    def __init__(self, dim: int, double: bool):
        super().__init__()
        self.is_double = double
        self.multiplier = 6 if double else 3
        self.lin = nn.Linear(dim, self.multiplier * dim, bias=True)

    def __call__(
        self,
        vector: mx.array,
    ) -> tuple[ModulationOut, ModulationOut | None]:
        chunks = mx.split(
            self.lin(nn.silu(vector))[:, None, :],
            self.multiplier,
            axis=-1,
        )
        primary = ModulationOut(*chunks[:3])
        secondary = ModulationOut(*chunks[3:]) if self.is_double else None
        return primary, secondary


class DoubleStreamBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        mlp_ratio: float,
        qkv_bias: bool = False,
    ):
        super().__init__()
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.num_heads = num_heads

        self.img_mod = Modulation(hidden_size, double=True)
        self.img_norm1 = LayerNorm(hidden_size, eps=1e-6, affine=False)
        self.img_attn = SelfAttention(hidden_size, num_heads, qkv_bias)
        self.img_norm2 = LayerNorm(hidden_size, eps=1e-6, affine=False)
        self.img_mlp = [
            nn.Linear(hidden_size, mlp_hidden_dim, bias=True),
            GELU(approximate="tanh"),
            nn.Linear(mlp_hidden_dim, hidden_size, bias=True),
        ]

        self.txt_mod = Modulation(hidden_size, double=True)
        self.txt_norm1 = LayerNorm(hidden_size, eps=1e-6, affine=False)
        self.txt_attn = SelfAttention(hidden_size, num_heads, qkv_bias)
        self.txt_norm2 = LayerNorm(hidden_size, eps=1e-6, affine=False)
        self.txt_mlp = [
            nn.Linear(hidden_size, mlp_hidden_dim, bias=True),
            GELU(approximate="tanh"),
            nn.Linear(mlp_hidden_dim, hidden_size, bias=True),
        ]

    def __call__(
        self,
        image: mx.array,
        text: mx.array,
        vector: mx.array,
    ) -> tuple[mx.array, mx.array]:
        image_mod1, image_mod2 = self.img_mod(vector)
        text_mod1, text_mod2 = self.txt_mod(vector)
        if image_mod2 is None or text_mod2 is None:
            raise RuntimeError("Double-stream modulation requires two outputs")

        image_normalized = self.img_norm1(image)
        image_modulated = (
            (1.0 + image_mod1.scale) * image_normalized + image_mod1.shift
        )
        image_query, image_key, image_value = self.img_attn.components(
            image_modulated
        )

        text_normalized = self.txt_norm1(text)
        text_modulated = (
            (1.0 + text_mod1.scale) * text_normalized + text_mod1.shift
        )
        text_query, text_key, text_value = self.txt_attn.components(text_modulated)

        joined_query = mx.concatenate((text_query, image_query), axis=2)
        joined_key = mx.concatenate((text_key, image_key), axis=2)
        joined_value = mx.concatenate((text_value, image_value), axis=2)
        joined_attention = attention(joined_query, joined_key, joined_value)
        text_count = text.shape[1]
        text_attention = joined_attention[:, :text_count]
        image_attention = joined_attention[:, text_count:]

        image = image + image_mod1.gate * self.img_attn.proj(image_attention)
        image_mlp_input = (
            (1.0 + image_mod2.scale) * self.img_norm2(image) + image_mod2.shift
        )
        image = image + image_mod2.gate * apply_sequential(
            self.img_mlp,
            image_mlp_input,
        )

        text = text + text_mod1.gate * self.txt_attn.proj(text_attention)
        text_mlp_input = (
            (1.0 + text_mod2.scale) * self.txt_norm2(text) + text_mod2.shift
        )
        text = text + text_mod2.gate * apply_sequential(
            self.txt_mlp,
            text_mlp_input,
        )
        return image, text


class SingleStreamBlock(nn.Module):
    """Tencent's parallel attention/MLP single-stream DiT block."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qk_scale: float | None = None,
    ):
        super().__init__()
        if hidden_size % num_heads:
            raise ValueError("Attention width must be divisible by its head count")
        self.hidden_dim = hidden_size
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.scale = qk_scale or (hidden_size // num_heads) ** -0.5
        self.mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.linear1 = nn.Linear(
            hidden_size,
            hidden_size * 3 + self.mlp_hidden_dim,
            bias=True,
        )
        self.linear2 = nn.Linear(
            hidden_size + self.mlp_hidden_dim,
            hidden_size,
            bias=True,
        )
        self.norm = QKNorm(hidden_size // num_heads)
        self.pre_norm = LayerNorm(hidden_size, eps=1e-6, affine=False)
        self.mlp_act = GELU(approximate="tanh")
        self.modulation = Modulation(hidden_size, double=False)

    def __call__(self, hidden_states: mx.array, vector: mx.array) -> mx.array:
        modulation, secondary = self.modulation(vector)
        if secondary is not None:
            raise RuntimeError("Single-stream modulation returned a second output")

        modulated = (
            (1.0 + modulation.scale) * self.pre_norm(hidden_states)
            + modulation.shift
        )
        projected = self.linear1(modulated)
        qkv_width = 3 * self.hidden_size
        qkv = projected[..., :qkv_width]
        mlp = projected[..., qkv_width:]
        query, key, value = _qkv_heads(qkv, self.num_heads)
        query, key = self.norm(query, key, value)
        attended = attention(query, key, value)
        combined = mx.concatenate((attended, self.mlp_act(mlp)), axis=-1)
        return hidden_states + modulation.gate * self.linear2(combined)


class LastLayer(nn.Module):
    def __init__(self, hidden_size: int, patch_size: int, out_channels: int):
        super().__init__()
        self.norm_final = LayerNorm(hidden_size, eps=1e-6, affine=False)
        self.linear = nn.Linear(
            hidden_size,
            patch_size * patch_size * out_channels,
            bias=True,
        )
        # A direct MLX module list retains official Sequential indices 0 and 1.
        self.adaLN_modulation = [
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True),
        ]

    def __call__(self, hidden_states: mx.array, vector: mx.array) -> mx.array:
        shift, scale = mx.split(
            apply_sequential(self.adaLN_modulation, vector),
            2,
            axis=1,
        )
        normalized = self.norm_final(hidden_states)
        modulated = (1.0 + scale[:, None, :]) * normalized + shift[:, None, :]
        return self.linear(modulated)


class Hunyuan3DDiT(nn.Module):
    """Official FLUX-style double/single-stream Hunyuan3D denoiser."""

    def __init__(
        self,
        in_channels: int = 64,
        context_in_dim: int = 1536,
        hidden_size: int = 1024,
        mlp_ratio: float = 4.0,
        num_heads: int = 16,
        depth: int = 16,
        depth_single_blocks: int = 32,
        axes_dim: Sequence[int] = (64,),
        theta: int = 10_000,
        qkv_bias: bool = True,
        time_factor: float = 1_000.0,
        guidance_embed: bool = False,
        **_: Any,
    ):
        super().__init__()
        if hidden_size % num_heads:
            raise ValueError("DiT hidden width must be divisible by its head count")
        if sum(axes_dim) != hidden_size // num_heads:
            raise ValueError(
                "The configured positional axes must sum to the attention head width"
            )

        self.in_channels = in_channels
        self.context_in_dim = context_in_dim
        self.hidden_size = hidden_size
        self.mlp_ratio = mlp_ratio
        self.num_heads = num_heads
        self.depth = depth
        self.depth_single_blocks = depth_single_blocks
        self.axes_dim = tuple(axes_dim)
        self.theta = theta
        self.qkv_bias = qkv_bias
        self.time_factor = time_factor
        self.out_channels = in_channels
        self.guidance_embed = guidance_embed

        self.latent_in = nn.Linear(in_channels, hidden_size, bias=True)
        self.time_in = MLPEmbedder(256, hidden_size)
        self.cond_in = nn.Linear(context_in_dim, hidden_size, bias=True)
        if guidance_embed:
            self.guidance_in = MLPEmbedder(256, hidden_size)

        self.double_blocks = [
            DoubleStreamBlock(
                hidden_size,
                num_heads,
                mlp_ratio,
                qkv_bias,
            )
            for _ in range(depth)
        ]
        self.single_blocks = [
            SingleStreamBlock(hidden_size, num_heads, mlp_ratio)
            for _ in range(depth_single_blocks)
        ]
        self.final_layer = LastLayer(hidden_size, 1, self.out_channels)

    def __call__(
        self,
        x: mx.array,
        timesteps: mx.array,
        contexts: mx.array | Mapping[str, mx.array],
        *,
        guidance: mx.array | None = None,
        **_: Any,
    ) -> mx.array:
        condition = contexts["main"] if isinstance(contexts, Mapping) else contexts
        latent = self.latent_in(x)

        # The pinned official forward call supplies ``time_factor`` as the third
        # positional argument, which selects max_period while the helper keeps
        # its own 1000x input scaling. Preserve that observable source behavior.
        time_features = timestep_embedding(
            timesteps,
            256,
            max_period=self.time_factor,
        ).astype(latent.dtype)
        vector = self.time_in(time_features)
        if self.guidance_embed:
            if guidance is None:
                raise ValueError(
                    "Guidance strength is required for the distilled DiT model"
                )
            guidance_features = timestep_embedding(
                guidance,
                256,
                max_period=self.time_factor,
            ).astype(latent.dtype)
            vector = vector + self.guidance_in(guidance_features)

        condition = self.cond_in(condition)
        for block in self.double_blocks:
            latent, condition = block(latent, condition, vector)

        condition_length = condition.shape[1]
        latent = mx.concatenate((condition, latent), axis=1)
        for block in self.single_blocks:
            latent = block(latent, vector)
        latent = latent[:, condition_length:]
        return self.final_layer(latent, vector)


__all__ = [
    "DoubleStreamBlock",
    "Hunyuan3DDiT",
    "LastLayer",
    "MLPEmbedder",
    "Modulation",
    "ModulationOut",
    "QKNorm",
    "RMSNorm",
    "SelfAttention",
    "SingleStreamBlock",
    "attention",
    "timestep_embedding",
]

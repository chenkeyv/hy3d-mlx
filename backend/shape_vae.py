# Tencent Hunyuan 3D 2.0 is licensed under the Tencent Hunyuan 3D 2.0
# Community License Agreement, Copyright (C) 2025 Tencent. All Rights Reserved.
#
# MODIFIED FILE NOTICE: this MLX translation implements the decode-only
# ShapeVAE and vanilla dense-volume path from Tencent's official Hunyuan3D-2
# sources pinned at revision f8db63096c8282cb27354314d896feba5ba6ff8a:
#
#   hy3dgen/shapegen/models/autoencoders/model.py
#   hy3dgen/shapegen/models/autoencoders/attention_blocks.py
#   hy3dgen/shapegen/models/autoencoders/attention_processors.py
#   hy3dgen/shapegen/models/autoencoders/volume_decoders.py
#
# The point-cloud encoder, adaptive/sparse volume decoders, and surface
# extraction are outside this inference-only MLX module.

"""Official-source ShapeVAE decoding and vanilla dense-volume evaluation.

The checkpoint-backed path is ``post_kl -> Transformer -> geo_decoder``.
Fourier frequencies reproduce the official non-persistent buffer: they are
kept as Python numbers and therefore do not become checkpoint parameters.
"""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Real

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .layers import GELU, LayerNorm, sdpa


def _require_positive_integer(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _require_zero_drop_path(value: float) -> None:
    if float(value) != 0.0:
        raise ValueError("Decode-only ShapeVAE does not support stochastic depth")


def _normalize_bounds(
    bounds: Real | Sequence[Real],
) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(bounds, bool):
        raise ValueError("ShapeVAE bounds must be numeric")
    if isinstance(bounds, Real):
        radius = float(bounds)
        coordinates = (-radius, -radius, -radius, radius, radius, radius)
    else:
        coordinates = tuple(float(coordinate) for coordinate in bounds)
        if len(coordinates) != 6:
            raise ValueError("ShapeVAE bounds must contain exactly six values")

    lower = np.asarray(coordinates[:3], dtype=np.float32)
    upper = np.asarray(coordinates[3:], dtype=np.float32)
    if not np.isfinite(lower).all() or not np.isfinite(upper).all():
        raise ValueError("ShapeVAE bounds must be finite")
    if np.any(upper <= lower):
        raise ValueError("ShapeVAE maximum bounds must exceed minimum bounds")
    return lower, upper


class FourierEmbedder(nn.Module):
    """Sine/cosine position embedding used for geometry queries."""

    def __init__(
        self,
        num_freqs: int = 6,
        logspace: bool = True,
        input_dim: int = 3,
        include_input: bool = True,
        include_pi: bool = True,
    ) -> None:
        super().__init__()
        if isinstance(num_freqs, bool) or not isinstance(num_freqs, int):
            raise ValueError("Fourier frequency count must be an integer")
        if num_freqs < 0:
            raise ValueError("Fourier frequency count must not be negative")
        _require_positive_integer("Fourier input dimension", input_dim)

        if logspace:
            frequency_values = np.float32(2.0) ** np.arange(
                num_freqs,
                dtype=np.float32,
            )
        else:
            frequency_values = np.linspace(
                np.float32(1.0),
                np.float32(2.0 ** (num_freqs - 1)),
                num_freqs,
                dtype=np.float32,
            )
        if include_pi:
            frequency_values *= np.float32(np.pi)

        # PyTorch registers this buffer as non-persistent.  A tuple gives MLX
        # the same behavior: no ``frequencies`` entry appears in parameters().
        self.frequencies = tuple(float(item) for item in frequency_values)
        self.include_input = bool(include_input)
        self.num_freqs = num_freqs
        self.out_dim = self.get_dims(input_dim)

    def get_dims(self, input_dim: int) -> int:
        input_terms = 1 if self.include_input or self.num_freqs == 0 else 0
        return input_dim * (self.num_freqs * 2 + input_terms)

    def __call__(self, x: mx.array) -> mx.array:
        if self.num_freqs == 0:
            return x

        frequencies = mx.array(self.frequencies, dtype=mx.float32)
        products = (x[..., None] * frequencies).reshape(*x.shape[:-1], -1)
        if self.include_input:
            return mx.concatenate((x, mx.sin(products), mx.cos(products)), axis=-1)
        return mx.concatenate((mx.sin(products), mx.cos(products)), axis=-1)


class MLP(nn.Module):
    def __init__(
        self,
        *,
        width: int,
        expand_ratio: int = 4,
        output_width: int | None = None,
        drop_path_rate: float = 0.0,
    ) -> None:
        super().__init__()
        _require_positive_integer("MLP width", width)
        _require_positive_integer("MLP expansion ratio", expand_ratio)
        if output_width is not None:
            _require_positive_integer("MLP output width", output_width)
        _require_zero_drop_path(drop_path_rate)

        expanded_width = width * expand_ratio
        self.width = width
        self.c_fc = nn.Linear(width, expanded_width)
        self.c_proj = nn.Linear(
            expanded_width,
            width if output_width is None else output_width,
        )
        self.gelu = GELU()

    def __call__(self, x: mx.array) -> mx.array:
        return self.c_proj(self.gelu(self.c_fc(x)))


class QKVMultiheadCrossAttention(nn.Module):
    def __init__(
        self,
        *,
        heads: int,
        n_data: int | None = None,
        width: int,
        qk_norm: bool = False,
    ) -> None:
        super().__init__()
        _require_positive_integer("Cross-attention head count", heads)
        _require_positive_integer("Cross-attention width", width)
        if width % heads != 0:
            raise ValueError(
                f"Cross-attention width {width} is not divisible by {heads}"
            )
        if n_data is not None:
            _require_positive_integer("Cross-attention data length", n_data)

        self.heads = heads
        self.n_data = n_data
        self.width = width
        self.head_width = width // heads
        if qk_norm:
            self.q_norm = LayerNorm(self.head_width, eps=1e-6, affine=True)
            self.k_norm = LayerNorm(self.head_width, eps=1e-6, affine=True)
        else:
            self.q_norm = None
            self.k_norm = None

    def __call__(self, q: mx.array, kv: mx.array) -> mx.array:
        if q.ndim != 3 or kv.ndim != 3:
            raise ValueError("Cross-attention inputs must both have rank three")
        batch_size, context_length, query_width = q.shape
        data_batch, data_length, projected_data_width = kv.shape
        if data_batch != batch_size:
            raise ValueError(
                f"Cross-attention batch mismatch: {batch_size} != {data_batch}"
            )
        if query_width != self.width:
            raise ValueError(
                f"Cross-attention query width {query_width} does not match "
                f"{self.width}"
            )
        if projected_data_width != self.width * 2:
            raise ValueError(
                "Cross-attention key/value width must be twice the query width"
            )
        if self.n_data is not None and data_length != self.n_data:
            raise ValueError(
                f"Cross-attention data length {data_length} does not match "
                f"{self.n_data}"
            )

        q = q.reshape(
            batch_size,
            context_length,
            self.heads,
            self.head_width,
        )
        kv = kv.reshape(
            batch_size,
            data_length,
            self.heads,
            self.head_width * 2,
        )
        k, v = mx.split(kv, 2, axis=-1)
        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q = q.transpose(0, 2, 1, 3)
        k = k.transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)
        attended = sdpa(q, k, v)
        return attended.transpose(0, 2, 1, 3).reshape(
            batch_size,
            context_length,
            self.width,
        )


class MultiheadCrossAttention(nn.Module):
    def __init__(
        self,
        *,
        width: int,
        heads: int,
        qkv_bias: bool = True,
        n_data: int | None = None,
        data_width: int | None = None,
        qk_norm: bool = False,
        kv_cache: bool = False,
    ) -> None:
        super().__init__()
        _require_positive_integer("Cross-attention width", width)
        _require_positive_integer("Cross-attention head count", heads)
        source_width = width if data_width is None else data_width
        _require_positive_integer("Cross-attention data width", source_width)
        if kv_cache:
            raise ValueError("The vanilla dense decoder does not use a KV cache")

        self.n_data = n_data
        self.width = width
        self.heads = heads
        self.data_width = source_width
        self.c_q = nn.Linear(width, width, bias=qkv_bias)
        self.c_kv = nn.Linear(source_width, width * 2, bias=qkv_bias)
        self.c_proj = nn.Linear(width, width)
        self.attention = QKVMultiheadCrossAttention(
            heads=heads,
            n_data=n_data,
            width=width,
            qk_norm=qk_norm,
        )

    def __call__(self, x: mx.array, data: mx.array) -> mx.array:
        projected_query = self.c_q(x)
        projected_data = self.c_kv(data)
        attended = self.attention(projected_query, projected_data)
        return self.c_proj(attended)


class ResidualCrossAttentionBlock(nn.Module):
    def __init__(
        self,
        *,
        n_data: int | None = None,
        width: int,
        heads: int,
        mlp_expand_ratio: int = 4,
        data_width: int | None = None,
        qkv_bias: bool = True,
        qk_norm: bool = False,
    ) -> None:
        super().__init__()
        normalized_data_width = width if data_width is None else data_width
        self.attn = MultiheadCrossAttention(
            n_data=n_data,
            width=width,
            heads=heads,
            data_width=normalized_data_width,
            qkv_bias=qkv_bias,
            qk_norm=qk_norm,
        )
        self.ln_1 = LayerNorm(width, eps=1e-6, affine=True)
        self.ln_2 = LayerNorm(normalized_data_width, eps=1e-6, affine=True)
        self.ln_3 = LayerNorm(width, eps=1e-6, affine=True)
        self.mlp = MLP(width=width, expand_ratio=mlp_expand_ratio)

    def __call__(self, x: mx.array, data: mx.array) -> mx.array:
        x = x + self.attn(self.ln_1(x), self.ln_2(data))
        return x + self.mlp(self.ln_3(x))


class QKVMultiheadAttention(nn.Module):
    def __init__(
        self,
        *,
        heads: int,
        n_ctx: int,
        width: int,
        qk_norm: bool = False,
    ) -> None:
        super().__init__()
        _require_positive_integer("Self-attention head count", heads)
        _require_positive_integer("Self-attention context length", n_ctx)
        _require_positive_integer("Self-attention width", width)
        if width % heads != 0:
            raise ValueError(
                f"Self-attention width {width} is not divisible by {heads}"
            )

        self.heads = heads
        self.n_ctx = n_ctx
        self.width = width
        self.head_width = width // heads
        if qk_norm:
            self.q_norm = LayerNorm(self.head_width, eps=1e-6, affine=True)
            self.k_norm = LayerNorm(self.head_width, eps=1e-6, affine=True)
        else:
            self.q_norm = None
            self.k_norm = None

    def __call__(self, qkv: mx.array) -> mx.array:
        if qkv.ndim != 3:
            raise ValueError("Self-attention QKV input must have rank three")
        batch_size, context_length, projected_width = qkv.shape
        if context_length != self.n_ctx:
            raise ValueError(
                f"Self-attention context length {context_length} does not match "
                f"{self.n_ctx}"
            )
        if projected_width != self.width * 3:
            raise ValueError(
                f"Self-attention QKV width {projected_width} does not match "
                f"{self.width * 3}"
            )

        qkv = qkv.reshape(
            batch_size,
            context_length,
            self.heads,
            self.head_width * 3,
        )
        q, k, v = mx.split(qkv, 3, axis=-1)
        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q = q.transpose(0, 2, 1, 3)
        k = k.transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)
        attended = sdpa(q, k, v)
        return attended.transpose(0, 2, 1, 3).reshape(
            batch_size,
            context_length,
            self.width,
        )


class MultiheadAttention(nn.Module):
    def __init__(
        self,
        *,
        n_ctx: int,
        width: int,
        heads: int,
        qkv_bias: bool,
        qk_norm: bool = False,
        drop_path_rate: float = 0.0,
    ) -> None:
        super().__init__()
        _require_zero_drop_path(drop_path_rate)
        self.n_ctx = n_ctx
        self.width = width
        self.heads = heads
        self.c_qkv = nn.Linear(width, width * 3, bias=qkv_bias)
        self.c_proj = nn.Linear(width, width)
        self.attention = QKVMultiheadAttention(
            heads=heads,
            n_ctx=n_ctx,
            width=width,
            qk_norm=qk_norm,
        )

    def __call__(self, x: mx.array) -> mx.array:
        projected = self.c_qkv(x)
        attended = self.attention(projected)
        return self.c_proj(attended)


class ResidualAttentionBlock(nn.Module):
    def __init__(
        self,
        *,
        n_ctx: int,
        width: int,
        heads: int,
        qkv_bias: bool = True,
        qk_norm: bool = False,
        drop_path_rate: float = 0.0,
    ) -> None:
        super().__init__()
        self.attn = MultiheadAttention(
            n_ctx=n_ctx,
            width=width,
            heads=heads,
            qkv_bias=qkv_bias,
            qk_norm=qk_norm,
            drop_path_rate=drop_path_rate,
        )
        self.ln_1 = LayerNorm(width, eps=1e-6, affine=True)
        self.mlp = MLP(width=width, drop_path_rate=drop_path_rate)
        self.ln_2 = LayerNorm(width, eps=1e-6, affine=True)

    def __call__(self, x: mx.array) -> mx.array:
        x = x + self.attn(self.ln_1(x))
        return x + self.mlp(self.ln_2(x))


class Transformer(nn.Module):
    def __init__(
        self,
        *,
        n_ctx: int,
        width: int,
        layers: int,
        heads: int,
        qkv_bias: bool = True,
        qk_norm: bool = False,
        drop_path_rate: float = 0.0,
    ) -> None:
        super().__init__()
        _require_positive_integer("Transformer context length", n_ctx)
        _require_positive_integer("Transformer width", width)
        _require_positive_integer("Transformer head count", heads)
        if isinstance(layers, bool) or not isinstance(layers, int) or layers < 0:
            raise ValueError("Transformer layer count must be a non-negative integer")
        if width % heads != 0:
            raise ValueError(
                f"Transformer width {width} is not divisible by {heads} heads"
            )
        _require_zero_drop_path(drop_path_rate)

        self.n_ctx = n_ctx
        self.width = width
        self.layers = layers
        self.resblocks = [
            ResidualAttentionBlock(
                n_ctx=n_ctx,
                width=width,
                heads=heads,
                qkv_bias=qkv_bias,
                qk_norm=qk_norm,
                drop_path_rate=drop_path_rate,
            )
            for _ in range(layers)
        ]

    def __call__(self, x: mx.array) -> mx.array:
        for block in self.resblocks:
            x = block(x)
        return x


class CrossAttentionDecoder(nn.Module):
    def __init__(
        self,
        *,
        num_latents: int,
        out_channels: int,
        fourier_embedder: FourierEmbedder,
        width: int,
        heads: int,
        mlp_expand_ratio: int = 4,
        downsample_ratio: int = 1,
        enable_ln_post: bool = True,
        qkv_bias: bool = True,
        qk_norm: bool = False,
        label_type: str = "binary",
    ) -> None:
        super().__init__()
        _require_positive_integer("Geometry latent count", num_latents)
        _require_positive_integer("Geometry output channels", out_channels)
        _require_positive_integer("Geometry width", width)
        _require_positive_integer("Geometry head count", heads)
        _require_positive_integer("Geometry downsample ratio", downsample_ratio)
        if width % heads != 0:
            raise ValueError(
                f"Geometry width {width} is not divisible by {heads} heads"
            )

        self.enable_ln_post = bool(enable_ln_post)
        self.fourier_embedder = fourier_embedder
        self.downsample_ratio = downsample_ratio
        self.query_proj = nn.Linear(fourier_embedder.out_dim, width)
        if downsample_ratio != 1:
            self.latents_proj = nn.Linear(width * downsample_ratio, width)

        # This conditional is part of the official decoder contract.  The
        # pinned Turbo configuration disables ln_post and cross-attention QK
        # normalization while retaining QK normalization in the Transformer.
        decoder_qk_norm = qk_norm if self.enable_ln_post else False
        self.cross_attn_decoder = ResidualCrossAttentionBlock(
            n_data=num_latents,
            width=width,
            mlp_expand_ratio=mlp_expand_ratio,
            heads=heads,
            qkv_bias=qkv_bias,
            qk_norm=decoder_qk_norm,
        )
        if self.enable_ln_post:
            # torch.nn.LayerNorm's default epsilon is 1e-5 here.
            self.ln_post = LayerNorm(width, eps=1e-5, affine=True)
        self.output_proj = nn.Linear(width, out_channels)
        self.label_type = label_type

    def __call__(
        self,
        queries: mx.array | None = None,
        query_embeddings: mx.array | None = None,
        latents: mx.array | None = None,
    ) -> mx.array:
        if latents is None:
            raise ValueError("Geometry decoder requires latents")
        if query_embeddings is None:
            if queries is None:
                raise ValueError("Geometry decoder requires queries")
            embedded_queries = self.fourier_embedder(queries).astype(latents.dtype)
            query_embeddings = self.query_proj(embedded_queries)
        if self.downsample_ratio != 1:
            latents = self.latents_proj(latents)

        decoded = self.cross_attn_decoder(query_embeddings, latents)
        if self.enable_ln_post:
            decoded = self.ln_post(decoded)
        return self.output_proj(decoded)


def generate_dense_grid_points(
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
    octree_resolution: int,
    indexing: str = "ij",
) -> tuple[np.ndarray, list[int], np.ndarray]:
    """Generate the inclusive dense query lattice used by Tencent's decoder."""

    resolution = _require_positive_integer(
        "Dense volume resolution",
        octree_resolution,
    )
    if indexing != "ij":
        raise ValueError("The official dense geometry path requires ij indexing")

    lower = np.asarray(bbox_min, dtype=np.float32)
    upper = np.asarray(bbox_max, dtype=np.float32)
    if lower.shape != (3,) or upper.shape != (3,):
        raise ValueError("Dense volume bounds must each have three coordinates")
    if not np.isfinite(lower).all() or not np.isfinite(upper).all():
        raise ValueError("Dense volume bounds must be finite")
    if np.any(upper <= lower):
        raise ValueError("Dense volume maximum bounds must exceed minimum bounds")

    length = upper - lower
    x = np.linspace(lower[0], upper[0], resolution + 1, dtype=np.float32)
    y = np.linspace(lower[1], upper[1], resolution + 1, dtype=np.float32)
    z = np.linspace(lower[2], upper[2], resolution + 1, dtype=np.float32)
    xs, ys, zs = np.meshgrid(x, y, z, indexing=indexing)
    xyz = np.stack((xs, ys, zs), axis=-1)
    grid_size = [resolution + 1, resolution + 1, resolution + 1]
    return xyz, grid_size, length


class VanillaVolumeDecoder:
    """Evaluate every point of a dense grid with the geometry decoder."""

    def __call__(
        self,
        latents: mx.array,
        geo_decoder: CrossAttentionDecoder,
        bounds: Real | Sequence[Real] = 1.01,
        num_chunks: int = 10_000,
        octree_resolution: int | None = None,
        enable_pbar: bool = True,
    ) -> np.ndarray:
        del enable_pbar  # Kept for source-compatible call sites; no tqdm dependency.
        if latents.ndim != 3:
            raise ValueError("Dense volume latents must have rank three")
        batch_size = latents.shape[0]
        if batch_size < 1:
            raise ValueError("Dense volume decoding requires a non-empty batch")
        chunk_size = _require_positive_integer(
            "Dense volume query chunk size",
            num_chunks,
        )
        if octree_resolution is None:
            raise ValueError("Dense volume resolution is required")

        bbox_min, bbox_max = _normalize_bounds(bounds)
        xyz_samples, grid_size, _ = generate_dense_grid_points(
            bbox_min=bbox_min,
            bbox_max=bbox_max,
            octree_resolution=octree_resolution,
            indexing="ij",
        )
        query_points = xyz_samples.reshape(-1, 3)

        # Allocate the final host tensor once.  In particular, do not retain a
        # Python list of one MLX/NumPy output per chunk.
        grid_values = np.empty(
            (batch_size, query_points.shape[0]),
            dtype=np.float32,
        )
        for start in range(0, query_points.shape[0], chunk_size):
            stop = min(start + chunk_size, query_points.shape[0])
            chunk = mx.array(query_points[start:stop], dtype=latents.dtype)
            batch_queries = mx.broadcast_to(
                chunk[None, ...],
                (batch_size, stop - start, 3),
            )
            logits = geo_decoder(queries=batch_queries, latents=latents)
            logits_fp32 = logits.astype(mx.float32)

            # Intentional MLX memory boundary: complete this chunk before its
            # host copy so lazy graphs from successive chunks cannot accumulate.
            mx.eval(logits_fp32)
            host_logits = np.asarray(logits_fp32)
            expected_shape = (batch_size, stop - start, 1)
            if host_logits.shape != expected_shape:
                raise ValueError(
                    f"Geometry decoder returned {host_logits.shape}, expected "
                    f"{expected_shape}"
                )
            grid_values[:, start:stop] = host_logits[..., 0]

        return grid_values.reshape((batch_size, *grid_size))


class ShapeVAE(nn.Module):
    """Decode-only MLX translation of Tencent's official ShapeVAE."""

    def __init__(
        self,
        *,
        num_latents: int,
        embed_dim: int,
        width: int,
        heads: int,
        num_decoder_layers: int,
        num_encoder_layers: int = 8,
        pc_size: int = 5_120,
        pc_sharpedge_size: int = 5_120,
        point_feats: int = 3,
        downsample_ratio: int = 20,
        geo_decoder_downsample_ratio: int = 1,
        geo_decoder_mlp_expand_ratio: int = 4,
        geo_decoder_ln_post: bool = True,
        num_freqs: int = 8,
        include_pi: bool = True,
        qkv_bias: bool = True,
        qk_norm: bool = False,
        label_type: str = "binary",
        drop_path_rate: float = 0.0,
        scale_factor: float = 1.0,
        use_ln_post: bool = True,
        ckpt_path: object | None = None,
    ) -> None:
        super().__init__()
        _require_positive_integer("ShapeVAE latent count", num_latents)
        _require_positive_integer("ShapeVAE embedding width", embed_dim)
        _require_positive_integer("ShapeVAE transformer width", width)
        _require_positive_integer("ShapeVAE head count", heads)
        _require_positive_integer("ShapeVAE encoder layer count", num_encoder_layers)
        _require_positive_integer("ShapeVAE point-cloud size", pc_size)
        _require_positive_integer(
            "ShapeVAE sharp-edge point-cloud size",
            pc_sharpedge_size,
        )
        _require_positive_integer("ShapeVAE point feature count", point_feats)
        _require_positive_integer("ShapeVAE encoder downsample ratio", downsample_ratio)
        _require_positive_integer(
            "ShapeVAE geometry downsample ratio",
            geo_decoder_downsample_ratio,
        )
        if width % heads != 0:
            raise ValueError(
                f"ShapeVAE width {width} is not divisible by {heads} heads"
            )
        if width % geo_decoder_downsample_ratio != 0:
            raise ValueError(
                "ShapeVAE width must be divisible by geometry downsample ratio"
            )
        if heads % geo_decoder_downsample_ratio != 0:
            raise ValueError(
                "ShapeVAE heads must be divisible by geometry downsample ratio"
            )
        _require_zero_drop_path(drop_path_rate)
        if not np.isfinite(float(scale_factor)) or float(scale_factor) <= 0.0:
            raise ValueError("ShapeVAE scale factor must be finite and positive")
        if ckpt_path is not None:
            raise ValueError(
                "ShapeVAE checkpoint assignment must use the strict MLX loader"
            )

        # The corresponding official constructor uses these values to build
        # the training-only point encoder.  They remain ordinary metadata here.
        self.num_encoder_layers = num_encoder_layers
        self.pc_size = pc_size
        self.pc_sharpedge_size = pc_sharpedge_size
        self.point_feats = point_feats
        self.downsample_ratio = downsample_ratio
        self.use_ln_post = bool(use_ln_post)
        self.geo_decoder_ln_post = bool(geo_decoder_ln_post)
        self.scale_factor = float(scale_factor)
        self.latent_shape = (num_latents, embed_dim)

        self.fourier_embedder = FourierEmbedder(
            num_freqs=num_freqs,
            include_pi=include_pi,
        )
        self.post_kl = nn.Linear(embed_dim, width)
        self.transformer = Transformer(
            n_ctx=num_latents,
            width=width,
            layers=num_decoder_layers,
            heads=heads,
            qkv_bias=qkv_bias,
            qk_norm=qk_norm,
            drop_path_rate=drop_path_rate,
        )
        self.geo_decoder = CrossAttentionDecoder(
            num_latents=num_latents,
            out_channels=1,
            fourier_embedder=self.fourier_embedder,
            width=width // geo_decoder_downsample_ratio,
            heads=heads // geo_decoder_downsample_ratio,
            mlp_expand_ratio=geo_decoder_mlp_expand_ratio,
            downsample_ratio=geo_decoder_downsample_ratio,
            enable_ln_post=self.geo_decoder_ln_post,
            qkv_bias=qkv_bias,
            qk_norm=qk_norm,
            label_type=label_type,
        )

    def __call__(self, latents: mx.array) -> mx.array:
        return self.decode(latents)

    def decode(self, latents: mx.array) -> mx.array:
        """Map ``[batch, num_latents, embed_dim]`` latents to decoder KV."""

        if latents.ndim != 3:
            raise ValueError(f"ShapeVAE latent rank must be 3, got {latents.ndim}")
        if tuple(latents.shape[1:]) != self.latent_shape:
            raise ValueError(
                f"ShapeVAE latent shape {tuple(latents.shape[1:])} does not "
                f"match {self.latent_shape}"
            )
        latents = self.post_kl(latents)
        return self.transformer(latents)

    def query_grid(
        self,
        decoded_latents: mx.array,
        *,
        bounds: Real | Sequence[Real] = 1.01,
        octree_resolution: int = 256,
        num_chunks: int | None = 10_000,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        tuple[int, int, int],
    ]:
        """Evaluate the official vanilla inclusive ``(resolution + 1)^3`` grid."""

        if decoded_latents.ndim != 3 or decoded_latents.shape[0] != 1:
            raise ValueError("ShapeVAE mesh extraction requires one latent batch")
        resolution = _require_positive_integer(
            "ShapeVAE resolution",
            octree_resolution,
        )
        chunk_size = 10_000 if num_chunks is None else num_chunks
        chunk_size = _require_positive_integer(
            "ShapeVAE query chunk size",
            chunk_size,
        )
        bbox_min, bbox_max = _normalize_bounds(bounds)
        normalized_bounds = (*bbox_min.tolist(), *bbox_max.tolist())

        batch_grid = VanillaVolumeDecoder()(
            decoded_latents,
            self.geo_decoder,
            bounds=normalized_bounds,
            num_chunks=chunk_size,
            octree_resolution=resolution,
            enable_pbar=False,
        )
        grid_size = (resolution + 1, resolution + 1, resolution + 1)
        return batch_grid[0], bbox_min, bbox_max, grid_size


__all__ = [
    "CrossAttentionDecoder",
    "FourierEmbedder",
    "MLP",
    "MultiheadAttention",
    "MultiheadCrossAttention",
    "QKVMultiheadAttention",
    "QKVMultiheadCrossAttention",
    "ResidualAttentionBlock",
    "ResidualCrossAttentionBlock",
    "ShapeVAE",
    "Transformer",
    "VanillaVolumeDecoder",
    "generate_dense_grid_points",
]

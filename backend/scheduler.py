# Copyright 2024 Stability AI, Katherine Crowson and The Hugging Face Team.
# All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Copyright (C) 2025 Tencent. All rights reserved.
# Tencent modifications are licensed under the Tencent Hunyuan 3D 2.0
# Community License Agreement.
#
# Modified in 2026: translated Tencent's consistency flow-matching schedule and
# Euler step to NumPy/MLX, retaining FP32 update accumulation and FP16 outputs.
#
# Source: Tencent-Hunyuan/Hunyuan3D-2
# commit f8db63096c8282cb27354314d896feba5ba6ff8a
# hy3dgen/shapegen/schedulers.py
# hy3dgen/shapegen/pipelines.py

"""Consistency flow-matching schedule for exact-FP16 MLX inference."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np


def consistency_sigmas(
    num_inference_steps: int,
    *,
    pcm_timesteps: int = 100,
    num_train_timesteps: int = 1_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the official PCM sigma subset and its terminal-one extension."""

    if num_inference_steps < 1:
        raise ValueError("Inference step count must be positive")
    if pcm_timesteps < 1:
        raise ValueError("PCM timestep count must be positive")
    if num_train_timesteps < pcm_timesteps:
        raise ValueError("Training timesteps must be at least the PCM timestep count")

    base_sigmas = np.linspace(0.0, 1.0, num_train_timesteps)
    step_ratio = num_train_timesteps // pcm_timesteps
    euler_timesteps = (
        np.arange(1, pcm_timesteps) * step_ratio
    ).round().astype(np.int64) - 1
    euler_timesteps = np.asarray([0, *euler_timesteps.tolist()])
    pcm_sigmas = base_sigmas[euler_timesteps]
    inference_indices = np.floor(
        np.linspace(
            0,
            pcm_timesteps,
            num=num_inference_steps,
            endpoint=False,
        )
    ).astype(np.int64)
    sigmas = pcm_sigmas[inference_indices].astype(np.float32)
    sigmas_full = np.concatenate(
        [sigmas, np.ones(1, dtype=np.float32)]
    )
    return sigmas, sigmas_full


def euler_step(
    sample: Any,
    model_output: Any,
    sigma: float | np.floating[Any],
    sigma_next: float | np.floating[Any],
) -> Any:
    """Run one official Euler update and return the model-output dtype."""

    import mlx.core as mx

    step_size = mx.array(
        np.float32(sigma_next) - np.float32(sigma),
        dtype=mx.float32,
    )
    previous_sample = sample.astype(mx.float32) + (
        step_size * model_output.astype(mx.float32)
    )
    return previous_sample.astype(model_output.dtype)


def denoise(
    model: Callable[..., Any],
    condition: Any,
    latent_shape: Sequence[int],
    *,
    sigmas: tuple[np.ndarray, np.ndarray],
    seed: int,
    guidance_scale: float,
) -> Any:
    """Translate the official distilled-guidance diffusion loop to MLX."""

    import mlx.core as mx

    sigma_values, sigma_values_full = sigmas
    if len(sigma_values_full) != len(sigma_values) + 1:
        raise ValueError("Full sigma schedule must contain one terminal value")
    shape = tuple(latent_shape)
    latents = mx.random.normal(
        shape,
        dtype=mx.float32,
        key=mx.random.key(seed),
    ).astype(mx.float16)
    batch_size = shape[0]
    guidance = mx.full(
        (batch_size,),
        guidance_scale,
        dtype=mx.float16,
    )

    for step_index, sigma in enumerate(sigma_values):
        # The official scheduler exposes sigma*1000 as ``t`` and the pipeline
        # divides by num_train_timesteps before calling the model. Its model
        # input is therefore the normalized sigma represented here.
        normalized_timestep = mx.full(
            (batch_size,),
            np.float32(sigma),
            dtype=mx.float16,
        )
        model_output = model(
            latents,
            normalized_timestep,
            condition,
            guidance=guidance,
        )
        latents = euler_step(
            latents,
            model_output,
            sigma,
            sigma_values_full[step_index + 1],
        )
        # Materialize each official scheduler step so phase memory is bounded
        # instead of retaining one lazy graph for the full denoising chain.
        mx.eval(latents)
    return latents


__all__ = ["consistency_sigmas", "denoise", "euler_step"]

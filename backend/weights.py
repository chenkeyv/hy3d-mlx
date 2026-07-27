# Copyright (C) 2025 Tencent. All rights reserved.
# Copyright 2023 Meta AI and The Hugging Face Inc. team. All rights reserved.
#
# Tencent-derived portions are licensed under the Tencent Hunyuan 3D 2.0
# Community License Agreement. DINOv2-derived portions are licensed under the
# Apache License, Version 2.0.
#
# MODIFIED FILE NOTICE: translated the pinned official single-file checkpoint
# construction and state-dict loading contract to Apple MLX in 2026. The local
# loader adds fail-closed dtype, name, shape, and layout validation.
#
# Sources:
# - Tencent-Hunyuan/Hunyuan3D-2, commit f8db63096c8282cb27354314d896feba5ba6ff8a
#   hy3dgen/shapegen/pipelines.py
#   hy3dgen/shapegen/models/conditioner.py
#   hy3dgen/shapegen/models/denoisers/hunyuan3ddit.py
# - huggingface/transformers 4.48.3, transformers/models/dinov2/modeling_dinov2.py

"""Exact-FP16 checkpoint construction and assignment for official modules."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np
from safetensors import safe_open
import yaml

from .dinov2 import DinoImageEncoder
from .dit import Hunyuan3DDiT


Component = Literal["conditioner", "dit"]
CONDITIONER_PREFIX = "conditioner.main_image_encoder."
DIT_PREFIX = "model."
DINO_PATCH_WEIGHT = "model.embeddings.patch_embeddings.projection.weight"


@dataclass(frozen=True)
class LayoutRule:
    source: str
    target: str
    axes: tuple[int, ...]


@dataclass(frozen=True)
class ComponentSpec:
    prefix: str
    construct: Callable[[Mapping[str, Any]], nn.Module]
    layouts: Mapping[str, LayoutRule]


def load_config(path: str | Path) -> dict[str, Any]:
    """Read the official YAML configuration as one mapping."""

    loaded = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError("Model config must be a YAML mapping")
    return loaded


def _expect_mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a mapping")
    return value


def _dino_intermediate_size(config: Mapping[str, Any]) -> int:
    width = int(config["hidden_size"])
    expanded = int(width * float(config.get("mlp_ratio", 4.0)))
    if bool(config.get("use_swiglu_ffn", False)):
        expanded = (int(expanded * 2.0 / 3.0) + 7) // 8 * 8
    return expanded


def build_conditioner(config: Mapping[str, Any]) -> DinoImageEncoder:
    """Construct Tencent's configured multiview DINO image encoder."""

    conditioner = _expect_mapping(config.get("conditioner"), "conditioner")
    params = _expect_mapping(conditioner.get("params"), "conditioner.params")
    encoder = _expect_mapping(
        params.get("main_image_encoder"),
        "conditioner.params.main_image_encoder",
    )
    if encoder.get("type") != "DinoImageEncoderMV":
        raise ValueError("Exact multiview inference requires DinoImageEncoderMV")
    kwargs = _expect_mapping(encoder.get("kwargs"), "main_image_encoder.kwargs")
    dino = _expect_mapping(kwargs.get("config"), "main_image_encoder.config")

    zero_only = (
        "hidden_dropout_prob",
        "attention_probs_dropout_prob",
        "drop_path_rate",
    )
    nonzero = [name for name in zero_only if float(dino.get(name, 0.0)) != 0.0]
    if nonzero:
        raise ValueError(f"Inference-only DINO config has nonzero dropout: {nonzero}")
    if not bool(dino.get("use_swiglu_ffn", False)) and (
        dino.get("hidden_act", "gelu") != "gelu"
    ):
        raise ValueError("Only the official GELU DINO feed-forward path is supported")

    configured_size = int(dino["image_size"])
    wrapper_size = int(kwargs.get("image_size", configured_size))
    if wrapper_size != configured_size:
        raise ValueError("DINO wrapper and model image sizes differ")

    return DinoImageEncoder(
        hidden_size=int(dino["hidden_size"]),
        num_heads=int(dino["num_attention_heads"]),
        num_layers=int(dino["num_hidden_layers"]),
        intermediate_size=_dino_intermediate_size(dino),
        image_size=wrapper_size,
        patch_size=int(dino["patch_size"]),
        num_channels=int(dino.get("num_channels", 3)),
        use_swiglu_ffn=bool(dino.get("use_swiglu_ffn", False)),
        layer_norm_eps=float(dino.get("layer_norm_eps", 1e-6)),
        layerscale_value=float(dino.get("layerscale_value", 1.0)),
        qkv_bias=bool(dino.get("qkv_bias", True)),
    )


def build_dit(config: Mapping[str, Any]) -> Hunyuan3DDiT:
    """Construct the exact Hunyuan3DDiT target declared by official YAML."""

    model = _expect_mapping(config.get("model"), "model")
    target = str(model.get("target", ""))
    if target.rsplit(".", 1)[-1] != "Hunyuan3DDiT":
        raise ValueError(f"Unsupported exact-FP16 DiT target: {target}")
    parameters = dict(_expect_mapping(model.get("params"), "model.params"))
    return Hunyuan3DDiT(**parameters)


def _parameter_shapes(module: nn.Module) -> dict[str, tuple[int, ...]]:
    return {
        name: tuple(parameter.shape)
        for name, parameter in tree_flatten(module.parameters())
    }


def _weight_map(
    weights: Mapping[str, mx.array] | Iterable[tuple[str, mx.array]],
) -> dict[str, mx.array]:
    if isinstance(weights, Mapping):
        return dict(weights)
    result: dict[str, mx.array] = {}
    for name, value in weights:
        if name in result:
            raise KeyError(f"Duplicate checkpoint parameter: {name}")
        result[name] = value
    return result


def assign_strict(
    module: nn.Module,
    weights: Mapping[str, mx.array] | Iterable[tuple[str, mx.array]],
    *,
    component: str,
) -> int:
    """Apply a complete state dict only when every name and shape agrees."""

    expected = _parameter_shapes(module)
    supplied = _weight_map(weights)
    missing = sorted(expected.keys() - supplied.keys())
    unexpected = sorted(supplied.keys() - expected.keys())
    if missing or unexpected:
        raise KeyError(
            f"{component} parameter mismatch: "
            f"missing={missing[:8]} unexpected={unexpected[:8]}"
        )

    for name, wanted_shape in expected.items():
        actual_shape = tuple(supplied[name].shape)
        if actual_shape != wanted_shape:
            raise ValueError(
                f"{component}.{name} has shape {actual_shape}; "
                f"expected {wanted_shape}"
            )

    ordered_state = [(name, supplied[name]) for name in expected]
    module.load_weights(ordered_state, strict=True)
    return len(ordered_state)


def _component_specs() -> dict[Component, ComponentSpec]:
    return {
        "conditioner": ComponentSpec(
            prefix=CONDITIONER_PREFIX,
            construct=build_conditioner,
            layouts={
                DINO_PATCH_WEIGHT: LayoutRule(
                    source="OIHW",
                    target="OHWI",
                    axes=(0, 2, 3, 1),
                )
            },
        ),
        "dit": ComponentSpec(
            prefix=DIT_PREFIX,
            construct=build_dit,
            layouts={},
        ),
    }


def _read_component(
    checkpoint_path: str | Path,
    spec: ComponentSpec,
) -> tuple[dict[str, mx.array], int]:
    tensors: dict[str, mx.array] = {}
    source_bytes = 0
    with safe_open(Path(checkpoint_path), framework="numpy") as checkpoint:
        names = sorted(name for name in checkpoint.keys() if name.startswith(spec.prefix))
        if not names:
            raise KeyError(f"Checkpoint contains no {spec.prefix!r} tensors")
        for source_name in names:
            local_name = source_name.removeprefix(spec.prefix)
            if local_name in tensors:
                raise KeyError(f"Duplicate local checkpoint name: {local_name}")
            source_array = checkpoint.get_tensor(source_name)
            if source_array.dtype != np.float16:
                raise TypeError(
                    f"Exact-FP16 checkpoint tensor is not FP16: {source_name}"
                )
            source_bytes += int(source_array.nbytes)
            rule = spec.layouts.get(local_name)
            if rule is not None:
                if source_array.ndim != len(rule.axes):
                    raise ValueError(
                        f"Layout rule for {source_name} expects {len(rule.axes)} axes"
                    )
                source_array = np.transpose(source_array, rule.axes)
            contiguous = np.ascontiguousarray(source_array)
            tensors[local_name] = mx.array(contiguous)
    return tensors, source_bytes


def load_component(
    checkpoint_path: str | Path,
    config: Mapping[str, Any],
    *,
    component: Component,
) -> tuple[nn.Module, dict[str, Any]]:
    """Construct and strictly load one official single-file component."""

    try:
        spec = _component_specs()[component]
    except KeyError as error:
        raise ValueError(f"Unsupported component: {component}") from error

    state, source_bytes = _read_component(checkpoint_path, spec)
    module = spec.construct(config)
    assigned = assign_strict(module, state, component=component)
    del state
    mx.eval(module.parameters())

    conversions = [
        {
            "tensor": name,
            "source": rule.source,
            "target": rule.target,
        }
        for name, rule in spec.layouts.items()
    ]
    return module, {
        "component": component,
        "tensorCount": assigned,
        "tensorBytes": source_bytes,
        "sourceDtype": "float16",
        "activationDtype": "float16",
        "layoutConversions": conversions,
    }


def load_conditioner(
    checkpoint_path: str | Path,
    config: Mapping[str, Any],
) -> tuple[DinoImageEncoder, dict[str, Any]]:
    module, summary = load_component(
        checkpoint_path,
        config,
        component="conditioner",
    )
    if not isinstance(module, DinoImageEncoder):
        raise TypeError("Conditioner loader returned an unexpected module")
    return module, summary


def load_dit(
    checkpoint_path: str | Path,
    config: Mapping[str, Any],
) -> tuple[Hunyuan3DDiT, dict[str, Any]]:
    module, summary = load_component(
        checkpoint_path,
        config,
        component="dit",
    )
    if not isinstance(module, Hunyuan3DDiT):
        raise TypeError("DiT loader returned an unexpected module")
    return module, summary


__all__ = [
    "CONDITIONER_PREFIX",
    "DINO_PATCH_WEIGHT",
    "DIT_PREFIX",
    "assign_strict",
    "build_conditioner",
    "build_dit",
    "load_component",
    "load_conditioner",
    "load_config",
    "load_dit",
]

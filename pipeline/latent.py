#!/usr/bin/env python3
# Tencent Hunyuan 3D 2.0 is licensed under the Tencent Hunyuan 3D 2.0
# Community License Agreement, Copyright (C) 2025 Tencent. All Rights Reserved.
#
# MODIFIED FILE NOTICE: this file is a new file-based MLX runner translated
# from Tencent's official Hunyuan3D-2 conditioner, DiT, and scheduler paths.

"""Generate an exact-FP16 Hunyuan3D-2mv Turbo latent with the local MLX port."""

from __future__ import annotations

import argparse
import gc
import hashlib
import math
import os
import platform
import re
import resource
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

sys.dont_write_bytecode = True

TOOLS_ROOT = Path(__file__).resolve().parents[2]
if str(TOOLS_ROOT) not in sys.path:
    sys.path.insert(0, str(TOOLS_ROOT))

from hy3d_mlx.pipeline.provenance import (  # noqa: E402
    ProvenanceError,
    load_json,
    prepare_output_dir,
    regular_file_record,
    require_new_file_path,
    sha256_file,
    utc_now,
    verify_mlx_implementation,
    verify_model_manifest,
    write_json_atomic,
    write_verified_environment,
)


SCHEMA_VERSION = 2
LATENT_RUN_KIND = "hy3d-mlx-multiview-turbo-latent"
CONDITION_STAGE_KIND = "hy3d-mlx-multiview-conditioning"
DIT_STAGE_KIND = "hy3d-mlx-turbo-dit-latent"
DEFAULT_MAX_INFERENCE_SECONDS = 60 * 60
MAX_SWAP_GROWTH_BYTES = 2 * 1024**3
MINIMUM_FREE_MEMORY_PERCENT = 10
VIEWS = ("front", "left", "back")
EXPECTED_CONDITION_TOKENS_PER_VIEW = 1_370
EXPECTED_CONDITION_WIDTH = 1_536
EXPECTED_LATENT_SHAPE = (1, 3_072, 64)


class ContractError(ProvenanceError):
    """Raised when a pipeline input violates its recorded contract."""


def _image_summary(input_dir: Path, view: str) -> dict[str, Any]:
    from PIL import Image

    record = regular_file_record(input_dir, f"{view}.png")
    path = input_dir / f"{view}.png"
    with Image.open(path) as image:
        image.load()
        if image.format != "PNG":
            raise ContractError(f"Input view is not PNG: {path}")
        if image.mode not in {"RGB", "RGBA"}:
            raise ContractError(
                f"Input view must be RGB or RGBA: {path} ({image.mode})"
            )
        summary: dict[str, Any] = {
            "path": str(path),
            "bytes": record["bytes"],
            "sha256": record["sha256"],
            "format": image.format,
            "mode": image.mode,
            "size": list(image.size),
        }
        if image.mode == "RGBA":
            alpha = image.getchannel("A")
            histogram = alpha.histogram()
            width, height = image.size
            corners = (
                (0, 0),
                (width - 1, 0),
                (0, height - 1),
                (width - 1, height - 1),
            )
            summary.update(
                {
                    "alphaBBox": list(alpha.getbbox() or ()),
                    "transparentPixels": histogram[0],
                    "partiallyTransparentPixels": sum(histogram[1:255]),
                    "opaquePixels": histogram[255],
                    "cornerAlpha": [image.getpixel(point)[3] for point in corners],
                }
            )
        return summary


def validate_input_set(
    input_dir: Path,
    validation_report: Path | None = None,
    input_lock: Path | None = None,
) -> dict[str, Any]:
    """Validate three regular PNGs and, when supplied, their provenance records."""

    root = input_dir.expanduser().absolute()
    views = {view: _image_summary(root, view) for view in VIEWS}
    report: dict[str, Any] | None = None
    report_record: dict[str, Any] | None = None
    if validation_report is not None:
        report_path = validation_report.expanduser().absolute()
        report_record = regular_file_record(report_path.parent, report_path.name)
        report = load_json(report_path)
        if report.get("status") != "canonical-input-ready":
            raise ContractError("Input validation report is not ready")
        if report.get("views") != list(VIEWS):
            raise ContractError("Input validation report view order changed")
        recorded_files = report.get("files")
        if not isinstance(recorded_files, dict):
            raise ContractError("Input validation report has no files object")
        for view, actual in views.items():
            recorded = recorded_files.get(view)
            if not isinstance(recorded, dict):
                raise ContractError(f"Input report has no {view!r} record")
            if recorded.get("outputSHA256") != actual["sha256"]:
                raise ContractError(f"{view}.png does not match its report hash")
            for field in (
                "size",
                "alphaBBox",
                "transparentPixels",
                "partiallyTransparentPixels",
                "opaquePixels",
                "cornerAlpha",
            ):
                if field in recorded and recorded[field] != actual.get(field):
                    raise ContractError(f"{view}.png {field} does not match its report")

    lock: dict[str, Any] | None = None
    lock_record: dict[str, Any] | None = None
    if input_lock is not None:
        if report is None or report_record is None:
            raise ContractError("An input lock requires its validation report")
        lock_path = input_lock.expanduser().absolute()
        lock_record = regular_file_record(lock_path.parent, lock_path.name)
        lock = load_json(lock_path)
        if lock.get("status") != "canonical-input-locked":
            raise ContractError("Input lock is not canonical")
        if lock.get("validationReportSHA256") != report_record["sha256"]:
            raise ContractError("Input lock does not bind the supplied report")
        locked_views = lock.get("views")
        if not isinstance(locked_views, dict):
            raise ContractError("Input lock has no views object")
        for view, actual in views.items():
            recorded = locked_views.get(view)
            if not isinstance(recorded, dict):
                raise ContractError(f"Input lock has no {view!r} record")
            if recorded.get("sha256") != actual["sha256"]:
                raise ContractError(f"{view}.png does not match its lock hash")
            if "alphaBBox" in recorded and recorded["alphaBBox"] != actual.get(
                "alphaBBox"
            ):
                raise ContractError(f"{view}.png alpha bounds do not match its lock")

    result: dict[str, Any] = {
        "status": "multiview-input-verified",
        "validatedAt": utc_now(),
        "viewOrder": list(VIEWS),
        "views": views,
    }
    if report_record is not None:
        result["validationReport"] = {
            **report_record,
            "absolutePath": str(validation_report.expanduser().absolute()),
        }
    if lock_record is not None and lock is not None:
        result["inputLock"] = {
            **lock_record,
            "absolutePath": str(input_lock.expanduser().absolute()),
            "inputId": lock.get("inputId"),
        }
    return result


def run_optional(arguments: list[str]) -> dict[str, Any]:
    try:
        completed = subprocess.run(
            arguments,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    except OSError as error:
        return {
            "arguments": arguments,
            "error": f"{type(error).__name__}: {error}",
        }
    return {
        "arguments": arguments,
        "returnCode": completed.returncode,
        "stdout": completed.stdout.strip(),
        "stderr": completed.stderr.strip(),
    }


def _swap_used_bytes(output: str) -> int | None:
    match = re.search(r"\bused\s*=\s*([0-9.]+)([KMG])", output)
    if match is None:
        return None
    multiplier = {"K": 1024, "M": 1024**2, "G": 1024**3}[match.group(2)]
    return round(float(match.group(1)) * multiplier)


def _free_memory_percent(output: str) -> int | None:
    match = re.search(r"System-wide memory free percentage:\s*(\d+)%", output)
    return int(match.group(1)) if match is not None else None


def _process_rss_bytes() -> int | None:
    result = run_optional(["/bin/ps", "-o", "rss=", "-p", str(os.getpid())])
    if result.get("returnCode") != 0:
        return None
    try:
        return int(str(result["stdout"]).strip()) * 1024
    except (KeyError, TypeError, ValueError):
        return None


def memory_snapshot() -> dict[str, Any]:
    pressure = run_optional(["/usr/bin/memory_pressure", "-Q"])
    swap = run_optional(["/usr/sbin/sysctl", "-n", "vm.swapusage"])
    return {
        "processRssBytes": _process_rss_bytes(),
        "processMaxRssBytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "memoryPressure": {
            **pressure,
            "freePercent": _free_memory_percent(str(pressure.get("stdout", ""))),
        },
        "swap": {
            **swap,
            "usedBytes": _swap_used_bytes(str(swap.get("stdout", ""))),
        },
    }


def enforce_memory_gate(
    before: dict[str, Any],
    after: dict[str, Any],
    *,
    stage: str,
) -> None:
    free_percent = after.get("memoryPressure", {}).get("freePercent")
    if not isinstance(free_percent, int):
        raise RuntimeError(f"{stage} could not determine system memory pressure")
    if free_percent < MINIMUM_FREE_MEMORY_PERCENT:
        raise RuntimeError(
            f"{stage} left only {free_percent}% system memory free"
        )
    before_swap = before.get("swap", {}).get("usedBytes")
    after_swap = after.get("swap", {}).get("usedBytes")
    if not isinstance(before_swap, int) or not isinstance(after_swap, int):
        raise RuntimeError(f"{stage} could not determine swap usage")
    growth = after_swap - before_swap
    if growth > MAX_SWAP_GROWTH_BYTES:
        raise RuntimeError(
            f"{stage} increased swap by {growth} bytes; "
            f"limit is {MAX_SWAP_GROWTH_BYTES}"
        )


def exact_config_summary(config: dict[str, Any]) -> dict[str, Any]:
    """Fail if the downloaded Turbo config changes from the pinned contract."""

    try:
        model = config["model"]
        model_params = model["params"]
        vae_params = config["vae"]["params"]
        conditioner = config["conditioner"]["params"]["main_image_encoder"]
        dino = conditioner["kwargs"]["config"]
        scheduler = config["scheduler"]
        scheduler_params = scheduler["params"]
        processor = config["image_processor"]
        processor_params = processor["params"]
    except (KeyError, TypeError) as error:
        raise ContractError(f"Incomplete official model config: {error}") from error

    expected = {
        "modelTarget": (
            model.get("target"),
            "hy3dgen.shapegen.models.Hunyuan3DDiT",
        ),
        "inChannels": (model_params.get("in_channels"), 64),
        "contextWidth": (model_params.get("context_in_dim"), 1_536),
        "hiddenSize": (model_params.get("hidden_size"), 1_024),
        "heads": (model_params.get("num_heads"), 16),
        "doubleBlocks": (model_params.get("depth"), 16),
        "singleBlocks": (model_params.get("depth_single_blocks"), 32),
        "guidanceEmbed": (model_params.get("guidance_embed"), True),
        "latentTokens": (vae_params.get("num_latents"), 3_072),
        "latentWidth": (vae_params.get("embed_dim"), 64),
        "conditionerType": (conditioner.get("type"), "DinoImageEncoderMV"),
        "dinoWidth": (dino.get("hidden_size"), 1_536),
        "dinoLayers": (dino.get("num_hidden_layers"), 40),
        "dinoHeads": (dino.get("num_attention_heads"), 24),
        "dinoImageSize": (dino.get("image_size"), 518),
        "schedulerTarget": (
            scheduler.get("target"),
            "hy3dgen.shapegen.schedulers.ConsistencyFlowMatchEulerDiscreteScheduler",
        ),
        "trainTimesteps": (scheduler_params.get("num_train_timesteps"), 1_000),
        "pcmTimesteps": (scheduler_params.get("pcm_timesteps"), 100),
        "processorTarget": (
            processor.get("target"),
            "hy3dgen.shapegen.preprocessors.MVImageProcessorV2",
        ),
        "processorSize": (processor_params.get("size"), 512),
        "borderRatio": (processor_params.get("border_ratio"), 0.15),
    }
    mismatches = [
        f"{name}={actual!r}, expected {wanted!r}"
        for name, (actual, wanted) in expected.items()
        if actual != wanted
    ]
    if mismatches:
        raise ContractError(
            "Pinned multiview Turbo config changed: " + "; ".join(mismatches)
        )
    return {name: actual for name, (actual, _) in expected.items()}


def expected_condition_shape(
    views: tuple[str, ...] = VIEWS,
) -> tuple[int, int, int]:
    from hy3d_mlx.backend.preprocess import VIEW_TO_INDEX

    indices = [VIEW_TO_INDEX[view] for view in views]
    if indices != sorted(indices) or len(set(indices)) != len(indices):
        raise ValueError("Views must be unique and in canonical angular order")
    return (
        1,
        len(views) * EXPECTED_CONDITION_TOKENS_PER_VIEW,
        EXPECTED_CONDITION_WIDTH,
    )


def mlx_memory(mx: Any) -> dict[str, int]:
    details: dict[str, int] = {}
    for name in (
        "get_active_memory",
        "get_cache_memory",
        "get_peak_memory",
        "get_memory_limit",
    ):
        function = getattr(mx, name, None)
        if callable(function):
            try:
                details[name] = int(function())
            except (RuntimeError, ValueError):
                continue
    return details


def clear_mlx(mx: Any) -> None:
    gc.collect()
    function = getattr(mx, "clear_cache", None)
    if callable(function):
        function()


def tensor_summary(array: np.ndarray) -> dict[str, Any]:
    contiguous = np.ascontiguousarray(array)
    if not np.isfinite(contiguous).all():
        raise RuntimeError("Tensor contains NaN or Inf")
    values = contiguous.astype(np.float32)
    return {
        "shape": list(contiguous.shape),
        "dtype": str(contiguous.dtype),
        "finite": True,
        "minimum": float(values.min()),
        "maximum": float(values.max()),
        "mean": float(values.mean()),
        "standardDeviation": float(values.std()),
        "sha256": hashlib.sha256(contiguous.tobytes()).hexdigest(),
    }


def _conditioning_worker(args: argparse.Namespace) -> None:
    import mlx.core as mx
    import yaml
    from safetensors.numpy import save_file

    from hy3d_mlx.backend.dinov2 import add_view_embedding
    from hy3d_mlx.backend.preprocess import (
        VIEW_TO_INDEX,
        dino_transform_fp16,
        load_image,
    )
    from hy3d_mlx.backend.weights import load_component

    config = yaml.safe_load(args.config_path.read_text(encoding="utf-8"))
    exact_config_summary(config)
    before_load = memory_snapshot()
    started = time.perf_counter()
    dino, weights = load_component(
        args.checkpoint_path,
        config,
        component="conditioner",
    )
    after_load = memory_snapshot()
    reset_peak = getattr(mx, "reset_peak_memory", None)
    if callable(reset_peak):
        reset_peak()

    encoded_views: list[np.ndarray] = []
    view_records: list[dict[str, Any]] = []
    for view in VIEWS:
        view_started = time.perf_counter()
        image = load_image(
            args.input_dir / f"{view}.png",
            size=512,
            border_ratio=0.15,
        )
        pixels = mx.array(
            dino_transform_fp16(image[0], image_size=518)
        ).astype(mx.float16)
        hidden = add_view_embedding(dino(pixels), VIEW_TO_INDEX[view])
        mx.eval(hidden)
        encoded = np.asarray(hidden).copy()
        expected_view_shape = (
            1,
            EXPECTED_CONDITION_TOKENS_PER_VIEW,
            EXPECTED_CONDITION_WIDTH,
        )
        if encoded.shape != expected_view_shape:
            raise RuntimeError(
                f"Unexpected {view} conditioning shape: {encoded.shape}"
            )
        if encoded.dtype != np.float16 or not np.isfinite(encoded).all():
            raise RuntimeError(f"Invalid {view} conditioning tensor")
        encoded_views.append(encoded)
        view_records.append(
            {
                "view": view,
                "viewIndex": VIEW_TO_INDEX[view],
                "shape": list(encoded.shape),
                "seconds": time.perf_counter() - view_started,
                "mlxMemory": mlx_memory(mx),
            }
        )
        del image, pixels, hidden, encoded
        clear_mlx(mx)

    condition = np.concatenate(encoded_views, axis=1)
    if condition.shape != expected_condition_shape():
        raise RuntimeError(f"Unexpected multiview condition shape: {condition.shape}")
    if condition.dtype != np.float16 or not np.isfinite(condition).all():
        raise RuntimeError("Invalid multiview conditioning tensor")
    save_file({"condition": np.ascontiguousarray(condition)}, args.condition_path)
    result = {
        "schemaVersion": SCHEMA_VERSION,
        "status": "complete",
        "kind": CONDITION_STAGE_KIND,
        "timingsSeconds": {"total": time.perf_counter() - started},
        "weights": weights,
        "views": view_records,
        "output": {
            "path": args.condition_path.name,
            "bytes": args.condition_path.stat().st_size,
            "sha256": sha256_file(args.condition_path),
            "tensor": tensor_summary(condition),
        },
        "memory": {
            "beforeLoad": before_load,
            "afterLoad": after_load,
            "beforeExit": memory_snapshot(),
            "mlx": mlx_memory(mx),
        },
    }
    write_json_atomic(args.result_path, result)
    print(args.result_path.resolve())


def _dit_worker(args: argparse.Namespace) -> None:
    import mlx.core as mx
    import yaml
    from safetensors import safe_open
    from safetensors.numpy import save_file

    from hy3d_mlx.backend.scheduler import consistency_sigmas, denoise
    from hy3d_mlx.backend.weights import load_component

    config = yaml.safe_load(args.config_path.read_text(encoding="utf-8"))
    config_summary = exact_config_summary(config)
    with safe_open(args.condition_path, framework="numpy") as tensors:
        if list(tensors.keys()) != ["condition"]:
            raise ContractError("Condition SafeTensors has unexpected keys")
        condition = tensors.get_tensor("condition")
    if condition.shape != expected_condition_shape():
        raise ContractError(f"Unexpected saved condition shape: {condition.shape}")
    if condition.dtype != np.float16 or not np.isfinite(condition).all():
        raise ContractError("Saved condition is not finite FP16")

    before_load = memory_snapshot()
    started = time.perf_counter()
    dit, weights = load_component(
        args.checkpoint_path,
        config,
        component="dit",
    )
    after_load = memory_snapshot()
    reset_peak = getattr(mx, "reset_peak_memory", None)
    if callable(reset_peak):
        reset_peak()
    condition_mlx = mx.array(condition).astype(mx.float16)
    del condition

    scheduler_params = config["scheduler"]["params"]
    sigmas = consistency_sigmas(
        args.num_inference_steps,
        pcm_timesteps=int(scheduler_params["pcm_timesteps"]),
        num_train_timesteps=int(scheduler_params["num_train_timesteps"]),
    )
    inference_started = time.perf_counter()
    latent = denoise(
        dit,
        condition_mlx,
        EXPECTED_LATENT_SHAPE,
        sigmas=sigmas,
        seed=args.seed,
        guidance_scale=args.guidance_scale,
    )
    mx.eval(latent)
    inference_seconds = time.perf_counter() - inference_started
    latent_array = np.asarray(latent).copy()
    if latent_array.shape != EXPECTED_LATENT_SHAPE:
        raise RuntimeError(f"Unexpected MLX latent shape: {latent_array.shape}")
    if latent_array.dtype != np.float16:
        raise RuntimeError(
            f"Unexpected MLX latent dtype: {latent_array.dtype}; expected float16"
        )
    summary = tensor_summary(latent_array)
    save_file({"latent": np.ascontiguousarray(latent_array)}, args.latent_path)
    result = {
        "schemaVersion": SCHEMA_VERSION,
        "status": "complete",
        "kind": DIT_STAGE_KIND,
        "config": config_summary,
        "timingsSeconds": {
            "inference": inference_seconds,
            "total": time.perf_counter() - started,
        },
        "weights": weights,
        "output": {
            "path": args.latent_path.name,
            "bytes": args.latent_path.stat().st_size,
            "sha256": sha256_file(args.latent_path),
            "tensor": summary,
        },
        "memory": {
            "beforeLoad": before_load,
            "afterLoad": after_load,
            "afterInference": memory_snapshot(),
            "mlx": mlx_memory(mx),
        },
        "rng": {
            "implementation": "mlx.core.random.normal",
            "seed": args.seed,
            "crossBackendBitIdentical": False,
        },
        "scheduler": {
            "implementation": "ConsistencyFlowMatchEulerDiscreteScheduler",
            "updateAccumulationDtype": "float32",
            "outputDtype": "float16",
        },
    }
    write_json_atomic(args.result_path, result)
    print(args.result_path.resolve())


def _worker_parser(kind: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--checkpoint-path", type=Path, required=True)
    parser.add_argument("--config-path", type=Path, required=True)
    parser.add_argument("--result-path", type=Path, required=True)
    if kind == "_condition_worker":
        parser.add_argument("--input-dir", type=Path, required=True)
        parser.add_argument("--condition-path", type=Path, required=True)
    else:
        parser.add_argument("--condition-path", type=Path, required=True)
        parser.add_argument("--latent-path", type=Path, required=True)
        parser.add_argument("--seed", type=int, required=True)
        parser.add_argument("--num-inference-steps", type=int, required=True)
        parser.add_argument("--guidance-scale", type=float, required=True)
    return parser


def _run_worker(arguments: list[str], *, timeout: float | None = None) -> None:
    completed = subprocess.run(arguments, check=False, timeout=timeout)
    if completed.returncode != 0:
        raise RuntimeError(
            f"MLX worker failed with exit code {completed.returncode}: {arguments!r}"
        )


def component_by_role(models: dict[str, Any], role: str) -> dict[str, Any]:
    matches = [
        item
        for item in models.get("components", [])
        if isinstance(item, dict) and item.get("role") == role
    ]
    if len(matches) != 1:
        raise ContractError(f"Expected one verified model component for {role}")
    return matches[0]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--validation-report", type=Path)
    parser.add_argument("--input-lock", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-manifest", type=Path, required=True)
    parser.add_argument("--official-upstream-repo-dir", type=Path, required=True)
    parser.add_argument("--environment-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=12_345)
    parser.add_argument("--num-inference-steps", type=int, default=5)
    parser.add_argument("--guidance-scale", type=float, default=5.0)
    parser.add_argument(
        "--max-inference-seconds",
        type=int,
        default=DEFAULT_MAX_INFERENCE_SECONDS,
    )
    args = parser.parse_args(argv)
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        parser.error("The Hy3D-MLX latent runner requires native arm64 macOS")
    if args.seed < 0:
        parser.error("The seed must be non-negative")
    if args.num_inference_steps < 1 or args.num_inference_steps > 8:
        parser.error("The MLX latent runner requires between 1 and 8 steps")
    if not math.isfinite(args.guidance_scale) or args.guidance_scale <= 0:
        parser.error("The guidance scale must be finite and positive")
    if args.max_inference_seconds < 60:
        parser.error("The MLX inference deadline must be at least 60 seconds")
    if args.input_lock is not None and args.validation_report is None:
        parser.error("--input-lock requires --validation-report")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if "PYTORCH_MPS_HIGH_WATERMARK_RATIO" in os.environ:
        raise SystemExit("PYTORCH_MPS_HIGH_WATERMARK_RATIO must remain unset")
    if "PYTORCH_MPS_LOW_WATERMARK_RATIO" in os.environ:
        raise SystemExit("PYTORCH_MPS_LOW_WATERMARK_RATIO must remain unset")

    environment_root = args.environment_root.expanduser().resolve()
    os.environ.setdefault("HF_HOME", str(environment_root / "huggingface"))
    os.environ.setdefault("XDG_CACHE_HOME", str(environment_root / "xdg-cache"))
    os.environ.setdefault("UV_CACHE_DIR", str(environment_root / "uv-cache"))
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

    output_dir = prepare_output_dir(args.output_dir)
    manifest_path = output_dir / "manifest.json"
    environment_path = output_dir / "environment.txt"
    condition_path = output_dir / "conditioning.safetensors"
    condition_result_path = output_dir / "conditioning.json"
    latent_path = output_dir / "latent.safetensors"
    dit_result_path = output_dir / "dit.json"
    for path, label in (
        (manifest_path, "manifest"),
        (environment_path, "environment record"),
        (condition_path, "conditioning tensor"),
        (condition_result_path, "conditioning record"),
        (latent_path, "latent tensor"),
        (dit_result_path, "DiT record"),
    ):
        require_new_file_path(path, label=label)

    input_summary = validate_input_set(
        args.input_dir,
        args.validation_report,
        args.input_lock,
    )
    initial_memory = memory_snapshot()
    enforce_memory_gate(initial_memory, initial_memory, stage="Hy3D-MLX preflight")
    payload: dict[str, Any] = {
        "schemaVersion": SCHEMA_VERSION,
        "status": "running",
        "startedAt": utc_now(),
        "kind": LATENT_RUN_KIND,
        "inputs": input_summary,
        "parameters": {
            "backend": "mlx-metal",
            "precisionContract": "exact-fp16",
            "activationDtype": "float16",
            "sourceWeightDtype": "float16",
            "seed": args.seed,
            "numInferenceSteps": args.num_inference_steps,
            "guidanceScale": args.guidance_scale,
            "outputType": "latent",
            "flashVdm": False,
            "phaseIsolation": "separate-processes",
            "maximumInferenceSeconds": args.max_inference_seconds,
        },
        "runtime": {
            "pythonVersion": platform.python_version(),
            "platform": platform.platform(),
            "memory": {"initial": initial_memory},
        },
    }
    write_json_atomic(manifest_path, payload)
    started = time.perf_counter()
    try:
        payload["mlxImplementation"] = verify_mlx_implementation(
            args.official_upstream_repo_dir
        )
        models = verify_model_manifest(args.model_manifest)
        payload["models"] = models
        environment_sha256 = write_verified_environment(
            environment_path,
            environment_root,
        )
        payload["runtime"]["environment"] = {
            "path": environment_path.name,
            "sha256": environment_sha256,
        }
        shape = component_by_role(models, "multiview-shape-turbo")
        model_dir = Path(shape["localPath"])
        config_path = model_dir / "config.yaml"
        checkpoint_path = model_dir / "model.fp16.safetensors"
        import yaml

        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        payload["config"] = exact_config_summary(config)
        payload["runtime"]["inferenceStartedAt"] = utc_now()
        payload["runtime"]["inferenceStartUnixSeconds"] = time.time()
        payload["runtime"]["activePhase"] = "conditioning"
        write_json_atomic(manifest_path, payload)

        common = [
            "--checkpoint-path",
            str(checkpoint_path.resolve()),
            "--config-path",
            str(config_path.resolve()),
        ]
        remaining = lambda: max(  # noqa: E731
            1.0,
            args.max_inference_seconds - (time.perf_counter() - started),
        )
        _run_worker(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "_condition_worker",
                *common,
                "--input-dir",
                str(args.input_dir.resolve()),
                "--condition-path",
                str(condition_path),
                "--result-path",
                str(condition_result_path),
            ],
            timeout=remaining(),
        )
        after_conditioning = memory_snapshot()
        enforce_memory_gate(
            initial_memory,
            after_conditioning,
            stage="Hy3D-MLX conditioning",
        )
        condition_result = load_json(condition_result_path)
        payload["runtime"]["memory"]["afterConditioningProcess"] = (
            after_conditioning
        )
        payload["runtime"]["activePhase"] = "dit"
        payload["stages"] = {"conditioning": condition_result}
        write_json_atomic(manifest_path, payload)

        _run_worker(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "_dit_worker",
                *common,
                "--condition-path",
                str(condition_path),
                "--latent-path",
                str(latent_path),
                "--result-path",
                str(dit_result_path),
                "--seed",
                str(args.seed),
                "--num-inference-steps",
                str(args.num_inference_steps),
                "--guidance-scale",
                str(args.guidance_scale),
            ],
            timeout=remaining(),
        )
        after_dit = memory_snapshot()
        enforce_memory_gate(initial_memory, after_dit, stage="Hy3D-MLX DiT")
        elapsed = time.perf_counter() - started
        if elapsed > args.max_inference_seconds:
            raise RuntimeError(
                f"Hy3D-MLX latent run exceeded {args.max_inference_seconds} seconds"
            )
        dit_result = load_json(dit_result_path)
        payload.update(
            {
                "status": "complete",
                "completedAt": utc_now(),
                "stages": {
                    "conditioning": condition_result,
                    "dit": dit_result,
                },
                "runtime": {
                    **payload["runtime"],
                    "activePhase": "complete",
                    "timingsSeconds": {"total": elapsed},
                    "memory": {
                        **payload["runtime"]["memory"],
                        "afterDitProcess": after_dit,
                    },
                },
                "outputs": {
                    "conditioning": condition_result["output"],
                    "latent": dit_result["output"],
                },
            }
        )
        write_json_atomic(manifest_path, payload)
        print(manifest_path.resolve())
    except BaseException as error:
        runtime = dict(payload.get("runtime", {}))
        memory = dict(runtime.get("memory", {}))
        memory["atFailure"] = memory_snapshot()
        runtime.update(
            {
                "elapsedSeconds": time.perf_counter() - started,
                "memory": memory,
            }
        )
        payload.pop("outputs", None)
        payload.update(
            {
                "status": "failed",
                "completedAt": utc_now(),
                "error": {
                    "type": type(error).__name__,
                    "message": str(error),
                    "traceback": traceback.format_exc(),
                },
                "runtime": runtime,
            }
        )
        write_json_atomic(manifest_path, payload)
        raise


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in {
        "_condition_worker",
        "_dit_worker",
    }:
        worker_kind = sys.argv.pop(1)
        worker_args = _worker_parser(worker_kind).parse_args()
        if worker_kind == "_condition_worker":
            _conditioning_worker(worker_args)
        else:
            _dit_worker(worker_args)
    else:
        main()


__all__ = [
    "CONDITION_STAGE_KIND",
    "DEFAULT_MAX_INFERENCE_SECONDS",
    "DIT_STAGE_KIND",
    "EXPECTED_CONDITION_TOKENS_PER_VIEW",
    "EXPECTED_CONDITION_WIDTH",
    "EXPECTED_LATENT_SHAPE",
    "LATENT_RUN_KIND",
    "SCHEMA_VERSION",
    "component_by_role",
    "exact_config_summary",
    "expected_condition_shape",
    "main",
    "mlx_memory",
    "parse_args",
    "tensor_summary",
]

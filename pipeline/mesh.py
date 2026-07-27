#!/usr/bin/env python3
# Tencent Hunyuan 3D 2.0 is licensed under the Tencent Hunyuan 3D 2.0
# Community License Agreement, Copyright (C) 2025 Tencent. All Rights Reserved.
#
# MODIFIED FILE NOTICE: this file is a new file-based MLX runner translated
# from Tencent's official Hunyuan3D-2 ShapeVAE dense-volume inference path in
# models/autoencoders/{model,volume_decoders,surface_extractors}.py.

"""Decode a verified schema-v2 Hy3D-MLX latent into a geometry-only GLB."""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import platform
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

from hy3d_mlx.pipeline.latent import (  # noqa: E402
    ContractError,
    DEFAULT_MAX_INFERENCE_SECONDS,
    EXPECTED_LATENT_SHAPE,
    LATENT_RUN_KIND,
    SCHEMA_VERSION,
    component_by_role,
    enforce_memory_gate,
    memory_snapshot,
    mlx_memory,
    tensor_summary,
)
from hy3d_mlx.pipeline.provenance import (  # noqa: E402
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


MESH_RUN_KIND = "hy3d-mlx-turbo-vae-dense-mesh"
EXPECTED_VAE_TENSOR_COUNT = 262
EXPECTED_VAE_CONFIG = {
    "target": "hy3dgen.shapegen.models.ShapeVAE",
    "num_latents": 3_072,
    "embed_dim": 64,
    "num_freqs": 8,
    "include_pi": False,
    "heads": 16,
    "width": 1_024,
    "num_decoder_layers": 16,
    "qkv_bias": False,
    "qk_norm": True,
    "scale_factor": 0.9990943042622529,
    "geo_decoder_mlp_expand_ratio": 1,
    "geo_decoder_downsample_ratio": 2,
    "geo_decoder_ln_post": False,
}

MESH_PROCESSING_CONTRACT = {
    "constructor": "trimesh.Trimesh",
    "process": True,
    "validate": False,
    "matchesPinnedUpstreamDefault": True,
    "removeDegenerateFaces": True,
    "removeUnreferencedVertices": True,
}

MESH_ACCEPTANCE_CONTRACT = {
    "minimumVertices": 1,
    "minimumFaces": 1,
    "finiteVertices": True,
    "connectedComponents": 1,
    "largestComponentFaceRatio": 1.0,
    "watertight": True,
    "windingConsistent": True,
    "boundaryEdges": 0,
    "nonManifoldEdges": 0,
    "isVolume": True,
}


def exact_vae_config_summary(config: dict[str, Any]) -> dict[str, Any]:
    target = config.get("target")
    params = config.get("params")
    if not isinstance(params, dict):
        raise ContractError("Turbo VAE config has no params object")
    actual = {"target": target, **params}
    mismatches = [
        f"{key}={actual.get(key)!r}, expected {value!r}"
        for key, value in EXPECTED_VAE_CONFIG.items()
        if actual.get(key) != value
    ]
    if mismatches:
        raise ContractError(
            "Pinned Turbo VAE config changed: " + "; ".join(mismatches)
        )
    return {key: actual[key] for key in EXPECTED_VAE_CONFIG}


def load_turbo_vae(
    checkpoint_path: Path,
    config: dict[str, Any],
) -> tuple[Any, Any, dict[str, Any]]:
    """Translate official ``VectsetVAE.from_single_file`` for direct FP16 keys."""

    import mlx.core as mx
    from safetensors import safe_open

    from hy3d_mlx.backend.shape_vae import ShapeVAE
    from hy3d_mlx.backend.weights import assign_strict

    constructor_args = config.get("params")
    if not isinstance(constructor_args, dict):
        raise ContractError("Turbo VAE config has no params object")
    vae = ShapeVAE(**constructor_args)
    state: list[tuple[str, Any]] = []
    source_bytes = 0
    with safe_open(checkpoint_path, framework="numpy") as checkpoint:
        tensor_names = sorted(checkpoint.keys())
        if len(tensor_names) != EXPECTED_VAE_TENSOR_COUNT:
            raise ContractError(
                f"Turbo VAE tensor count changed: "
                f"{len(tensor_names)} != {EXPECTED_VAE_TENSOR_COUNT}"
            )
        for tensor_name in tensor_names:
            source = checkpoint.get_tensor(tensor_name)
            if source.dtype != np.float16:
                raise ContractError(f"Turbo VAE tensor is not FP16: {tensor_name}")
            source_bytes += int(source.nbytes)
            state.append(
                (tensor_name, mx.array(np.ascontiguousarray(source)))
            )
    assigned = assign_strict(
        vae,
        state,
        component="turbo-shape-vae-dense-decoder",
    )
    if assigned != EXPECTED_VAE_TENSOR_COUNT:
        raise ContractError(
            f"Assigned Turbo VAE tensor count changed: "
            f"{assigned} != {EXPECTED_VAE_TENSOR_COUNT}"
        )
    del state
    mx.eval(vae.parameters())
    return (
        vae,
        mx,
        {
            "component": "turbo-shape-vae-dense-decoder",
            "tensorCount": assigned,
            "tensorBytes": source_bytes,
            "sourceDtype": "float16",
            "activationDtype": "float16",
            "layoutConversions": [],
        },
    )


def verify_latent_run(
    path: Path,
    *,
    expected_implementation: dict[str, Any],
    expected_models: dict[str, Any],
) -> dict[str, Any]:
    """Physically validate a new official latent and reject incompatible schemas."""

    root = path.expanduser().absolute()
    manifest_record = regular_file_record(root, "manifest.json")
    latent_record = regular_file_record(root, "latent.safetensors")
    manifest = load_json(root / "manifest.json")
    if manifest.get("schemaVersion") != SCHEMA_VERSION:
        raise ContractError("Source latent uses an incompatible manifest schema")
    if manifest.get("status") != "complete":
        raise ContractError("Source latent manifest is not complete")
    if manifest.get("kind") != LATENT_RUN_KIND:
        raise ContractError("Source latent uses an incompatible run kind")
    if manifest.get("mlxImplementation") != expected_implementation:
        raise ContractError("Source latent implementation does not match this runner")
    if manifest.get("models") != expected_models:
        raise ContractError("Source latent model provenance does not match this run")

    parameters = manifest.get("parameters")
    if not isinstance(parameters, dict):
        raise ContractError("Source latent manifest has no parameters object")
    expected_parameters = {
        "backend": "mlx-metal",
        "precisionContract": "exact-fp16",
        "activationDtype": "float16",
        "sourceWeightDtype": "float16",
        "numInferenceSteps": 5,
        "guidanceScale": 5.0,
        "outputType": "latent",
        "flashVdm": False,
        "phaseIsolation": "separate-processes",
    }
    for field, expected in expected_parameters.items():
        actual = parameters.get(field)
        if actual != expected or type(actual) is not type(expected):
            raise ContractError(
                f"Source latent {field} changed: {actual!r} != {expected!r}"
            )
    seed = parameters.get("seed")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ContractError("Source latent seed is invalid")

    outputs = manifest.get("outputs")
    output = outputs.get("latent") if isinstance(outputs, dict) else None
    if not isinstance(output, dict):
        raise ContractError("Source latent manifest has no latent output")
    if output.get("path") != "latent.safetensors":
        raise ContractError("Source latent path is not canonical")
    if output.get("bytes") != latent_record["bytes"]:
        raise ContractError("Source latent byte count mismatch")
    if output.get("sha256") != latent_record["sha256"]:
        raise ContractError("Source latent SHA-256 mismatch")

    from safetensors import safe_open

    with safe_open(root / "latent.safetensors", framework="numpy") as tensors:
        if list(tensors.keys()) != ["latent"]:
            raise ContractError("Source latent SafeTensors has unexpected keys")
        array = tensors.get_tensor("latent")
    if array.shape != EXPECTED_LATENT_SHAPE:
        raise ContractError(f"Source latent shape changed: {array.shape}")
    if array.dtype != np.float16 or not np.isfinite(array).all():
        raise ContractError("Source latent tensor is not finite FP16")
    actual_tensor = tensor_summary(array)
    if output.get("tensor") != actual_tensor:
        raise ContractError("Source latent physical tensor summary mismatch")

    stages = manifest.get("stages")
    dit_stage = stages.get("dit") if isinstance(stages, dict) else None
    if not isinstance(dit_stage, dict):
        raise ContractError("Source latent has no DiT stage record")
    if dit_stage.get("schemaVersion") != SCHEMA_VERSION:
        raise ContractError("Source latent DiT stage schema mismatch")
    from hy3d_mlx.pipeline.latent import DIT_STAGE_KIND

    if dit_stage.get("kind") != DIT_STAGE_KIND:
        raise ContractError("Source latent DiT stage kind mismatch")

    # A complete schema-v2 manifest is necessary but not sufficient for the
    # mesh stage: the source latent must also carry a passed Hy3D-MLX host
    # guard with the canonical memory and deadline limits.
    from hy3d_mlx.pipeline.validate import validate_guard

    guard = validate_guard(root, LATENT_RUN_KIND)

    return {
        "directory": str(root),
        "manifest": manifest_record,
        "guard": guard,
        "parameters": {
            **expected_parameters,
            "seed": seed,
        },
        "latent": {
            **output,
            "absolutePath": str(root / "latent.safetensors"),
        },
    }


def enforce_mesh_acceptance(summary: dict[str, Any]) -> None:
    failures = []
    for field, contract_field in (
        ("vertices", "minimumVertices"),
        ("faces", "minimumFaces"),
    ):
        actual = summary.get(field)
        minimum = MESH_ACCEPTANCE_CONTRACT[contract_field]
        if not isinstance(actual, int) or isinstance(actual, bool) or actual < minimum:
            failures.append(f"{field}={actual!r} (requires >= {minimum})")

    for field in (
        "finiteVertices",
        "connectedComponents",
        "largestComponentFaceRatio",
        "watertight",
        "windingConsistent",
        "boundaryEdges",
        "nonManifoldEdges",
        "isVolume",
    ):
        actual = summary.get(field)
        expected = MESH_ACCEPTANCE_CONTRACT[field]
        if actual != expected or type(actual) is not type(expected):
            failures.append(f"{field}={actual!r} (requires {expected!r})")
    if failures:
        raise RuntimeError("Mesh acceptance failed: " + "; ".join(failures))


def grid_to_mesh(
    grid: np.ndarray,
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
    grid_size: tuple[int, int, int],
    level: float,
) -> tuple[Any, dict[str, Any]]:
    import trimesh
    from skimage import measure

    if not np.isfinite(grid).all():
        raise RuntimeError("Dense VAE grid contains NaN or Inf")

    # Tencent MCSurfaceExtractor: Lewiner MC followed by box-space scaling.
    surface_vertices, surface_faces, _, _ = measure.marching_cubes(
        grid.astype(np.float32),
        level,
        method="lewiner",
    )
    grid_dimensions = np.asarray(grid_size, dtype=np.float32)
    box_extent = np.asarray(bbox_max) - np.asarray(bbox_min)
    surface_vertices = (
        surface_vertices / grid_dimensions * box_extent + np.asarray(bbox_min)
    ).astype(np.float32)
    surface_faces = np.ascontiguousarray(surface_faces)

    # Tencent export_to_trimesh reverses face winding before constructing a
    # default processed Trimesh. The cleanup that follows is this package's
    # explicit fail-closed publication contract.
    export_faces = np.ascontiguousarray(surface_faces[:, ::-1])
    source_vertex_count = int(surface_vertices.shape[0])
    source_face_count = int(export_faces.shape[0])
    mesh = trimesh.Trimesh(
        vertices=surface_vertices,
        faces=export_faces,
        process=True,
        validate=False,
    )
    vertices_merged = source_vertex_count - int(len(mesh.vertices))
    keep_faces = mesh.nondegenerate_faces()
    retained_face_count = int(np.count_nonzero(keep_faces))
    degenerate_count = int(len(mesh.faces) - retained_face_count)
    mesh.update_faces(keep_faces)
    before_unreferenced_cleanup = int(len(mesh.vertices))
    mesh.remove_unreferenced_vertices()
    unreferenced_removed = before_unreferenced_cleanup - int(len(mesh.vertices))
    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise RuntimeError("VAE surface extraction produced an empty mesh")
    if not np.isfinite(mesh.vertices).all():
        raise RuntimeError("VAE mesh contains non-finite vertices")
    extents = np.asarray(mesh.extents, dtype=np.float64)
    if not np.isfinite(extents).all() or np.any(extents <= 0):
        raise RuntimeError(f"VAE mesh has invalid extents: {extents.tolist()}")
    components = mesh.split(only_watertight=False)
    component_faces = [int(len(component.faces)) for component in components]
    largest_ratio = (
        max(component_faces) / len(mesh.faces) if component_faces else 0.0
    )
    edge_degrees = np.bincount(
        np.asarray(mesh.edges_unique_inverse, dtype=np.int64).reshape(-1)
    )
    summary = {
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "finiteVertices": True,
        "boundsMinimum": np.asarray(mesh.bounds[0], dtype=float).tolist(),
        "boundsMaximum": np.asarray(mesh.bounds[1], dtype=float).tolist(),
        "extents": extents.tolist(),
        "degenerateFacesRemoved": degenerate_count,
        "connectedComponents": len(components),
        "largestComponentFaceRatio": largest_ratio,
        "watertight": bool(mesh.is_watertight),
        "windingConsistent": bool(mesh.is_winding_consistent),
        "isVolume": bool(mesh.is_volume),
        "eulerNumber": int(mesh.euler_number),
        "boundaryEdges": int(np.count_nonzero(edge_degrees == 1)),
        "nonManifoldEdges": int(np.count_nonzero(edge_degrees > 2)),
        "processing": {
            **MESH_PROCESSING_CONTRACT,
            "trimeshVersion": str(trimesh.__version__),
            "sourceVertices": source_vertex_count,
            "sourceFaces": source_face_count,
            "verticesMerged": vertices_merged,
            "unreferencedVerticesRemoved": unreferenced_removed,
        },
    }
    enforce_mesh_acceptance(summary)
    return mesh, summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--latent-run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-manifest", type=Path, required=True)
    parser.add_argument("--official-upstream-repo-dir", type=Path, required=True)
    parser.add_argument("--environment-root", type=Path, required=True)
    parser.add_argument("--octree-resolution", type=int, default=380)
    parser.add_argument("--num-chunks", type=int, default=20_000)
    parser.add_argument("--box-v", type=float, default=1.01)
    parser.add_argument("--mc-level", type=float, default=0.0)
    parser.add_argument(
        "--max-inference-seconds",
        type=int,
        default=DEFAULT_MAX_INFERENCE_SECONDS,
    )
    args = parser.parse_args(argv)
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        parser.error("The Hy3D-MLX mesh runner requires native arm64 macOS")
    if args.octree_resolution < 32 or args.octree_resolution > 384:
        parser.error("Octree resolution must be between 32 and 384")
    if args.num_chunks < 1_000:
        parser.error("The point-query chunk size must be at least 1000")
    if not math.isfinite(args.box_v) or args.box_v <= 0:
        parser.error("The VAE bounds must be finite and positive")
    if not math.isfinite(args.mc_level):
        parser.error("The marching-cubes level must be finite")
    if args.max_inference_seconds < 60:
        parser.error("The MLX mesh deadline must be at least 60 seconds")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if "PYTORCH_MPS_HIGH_WATERMARK_RATIO" in os.environ:
        raise SystemExit("PYTORCH_MPS_HIGH_WATERMARK_RATIO must remain unset")
    if "PYTORCH_MPS_LOW_WATERMARK_RATIO" in os.environ:
        raise SystemExit("PYTORCH_MPS_LOW_WATERMARK_RATIO must remain unset")

    environment_root = args.environment_root.expanduser().resolve()
    os.environ.setdefault("UV_CACHE_DIR", str(environment_root / "uv-cache"))
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

    output_dir = prepare_output_dir(args.output_dir)
    manifest_path = output_dir / "manifest.json"
    environment_path = output_dir / "environment.txt"
    mesh_path = output_dir / "mesh.glb"
    for path, label in (
        (manifest_path, "manifest"),
        (environment_path, "environment record"),
        (mesh_path, "mesh artifact"),
    ):
        require_new_file_path(path, label=label)
    initial_memory = memory_snapshot()
    enforce_memory_gate(
        initial_memory,
        initial_memory,
        stage="Hy3D-MLX mesh preflight",
    )
    started = time.perf_counter()
    payload: dict[str, Any] = {
        "schemaVersion": SCHEMA_VERSION,
        "status": "running",
        "startedAt": utc_now(),
        "kind": MESH_RUN_KIND,
        "parameters": {
            "backend": "mlx-metal",
            "precisionContract": "exact-fp16",
            "activationDtype": "float16",
            "sourceWeightDtype": "float16",
            "octreeResolution": args.octree_resolution,
            "gridSize": [args.octree_resolution + 1] * 3,
            "numChunks": args.num_chunks,
            "boxV": args.box_v,
            "marchingCubesLevel": args.mc_level,
            "volumeQuery": "dense-vanilla",
            "flashVdmTopK": False,
            "meshProcessing": dict(MESH_PROCESSING_CONTRACT),
            "meshAcceptance": dict(MESH_ACCEPTANCE_CONTRACT),
            "maximumInferenceSeconds": args.max_inference_seconds,
        },
        "runtime": {
            "pythonVersion": platform.python_version(),
            "platform": platform.platform(),
            "activePhase": "preflight",
            "memory": {"initial": initial_memory},
        },
    }
    write_json_atomic(manifest_path, payload)
    try:
        implementation = verify_mlx_implementation(
            args.official_upstream_repo_dir
        )
        payload["mlxImplementation"] = implementation
        models = verify_model_manifest(args.model_manifest)
        payload["models"] = models
        payload["sourceLatentRun"] = verify_latent_run(
            args.latent_run_dir,
            expected_implementation=implementation,
            expected_models=models,
        )
        payload["runtime"]["environment"] = {
            "path": environment_path.name,
            "sha256": write_verified_environment(
                environment_path,
                environment_root,
            ),
        }
        vae_component = component_by_role(models, "flashvdm-turbo-vae")
        vae_dir = Path(vae_component["localPath"])
        config_path = vae_dir / "config.yaml"
        checkpoint_path = vae_dir / "model.fp16.safetensors"
        import yaml

        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        payload["vaeConfig"] = exact_vae_config_summary(config)
        payload["runtime"]["inferenceStartedAt"] = utc_now()
        payload["runtime"]["inferenceStartUnixSeconds"] = time.time()
        payload["runtime"]["activePhase"] = "vae-load"
        write_json_atomic(manifest_path, payload)

        before_load = memory_snapshot()
        load_started = time.perf_counter()
        vae, mx, weights = load_turbo_vae(checkpoint_path, config)
        load_seconds = time.perf_counter() - load_started
        after_load = memory_snapshot()
        enforce_memory_gate(
            initial_memory,
            after_load,
            stage="Hy3D-MLX Turbo VAE load",
        )
        payload["runtime"]["memory"].update(
            {"beforeVaeLoad": before_load, "afterVaeLoad": after_load}
        )
        payload["runtime"]["activePhase"] = "vae-decode"
        payload["runtime"]["weights"] = weights
        write_json_atomic(manifest_path, payload)

        from safetensors import safe_open

        latent_path = Path(payload["sourceLatentRun"]["latent"]["absolutePath"])
        with safe_open(latent_path, framework="numpy") as tensors:
            latent_array = tensors.get_tensor("latent")
        if latent_array.shape != EXPECTED_LATENT_SHAPE:
            raise ContractError("Source latent changed after verification")
        latent = mx.array(latent_array).astype(mx.float16)
        del latent_array
        decode_started = time.perf_counter()
        decoded = vae.decode(latent / vae.scale_factor)
        mx.eval(decoded)
        decode_seconds = time.perf_counter() - decode_started
        after_decode = memory_snapshot()
        enforce_memory_gate(
            initial_memory,
            after_decode,
            stage="Hy3D-MLX Turbo VAE decode",
        )
        payload["runtime"]["memory"]["afterVaeDecode"] = after_decode
        payload["runtime"]["activePhase"] = "grid-query"
        write_json_atomic(manifest_path, payload)

        grid_started = time.perf_counter()
        grid, bbox_min, bbox_max, grid_size = vae.query_grid(
            decoded,
            bounds=args.box_v,
            octree_resolution=args.octree_resolution,
            num_chunks=args.num_chunks,
        )
        grid_seconds = time.perf_counter() - grid_started
        after_grid = memory_snapshot()
        enforce_memory_gate(
            initial_memory,
            after_grid,
            stage="Hy3D-MLX dense grid query",
        )
        grid_summary = {
            "shape": list(grid.shape),
            "dtype": str(grid.dtype),
            "finite": bool(np.isfinite(grid).all()),
            "minimum": float(np.nanmin(grid)),
            "maximum": float(np.nanmax(grid)),
            "mean": float(np.nanmean(grid.astype(np.float64))),
            "standardDeviation": float(np.nanstd(grid.astype(np.float64))),
            "sha256": hashlib.sha256(
                np.ascontiguousarray(grid).tobytes()
            ).hexdigest(),
        }
        if not grid_summary["finite"]:
            raise RuntimeError("Dense VAE grid contains NaN or Inf")
        if not (
            grid_summary["minimum"]
            <= args.mc_level
            <= grid_summary["maximum"]
        ):
            raise RuntimeError(
                "Marching-cubes level is outside the decoded grid range"
            )
        payload["runtime"]["memory"]["afterGridQuery"] = after_grid
        payload["runtime"]["activePhase"] = "mesh-export"
        write_json_atomic(manifest_path, payload)

        mesh_started = time.perf_counter()
        mesh, mesh_summary = grid_to_mesh(
            grid,
            bbox_min,
            bbox_max,
            grid_size,
            args.mc_level,
        )
        mesh.export(mesh_path)
        mesh_seconds = time.perf_counter() - mesh_started
        if not mesh_path.is_file() or mesh_path.stat().st_size == 0:
            raise RuntimeError("GLB export did not produce a non-empty file")
        elapsed = time.perf_counter() - started
        if elapsed > args.max_inference_seconds:
            raise RuntimeError(
                f"Hy3D-MLX mesh run exceeded {args.max_inference_seconds} seconds"
            )
        payload.update(
            {
                "status": "complete",
                "completedAt": utc_now(),
                "runtime": {
                    **payload["runtime"],
                    "activePhase": "complete",
                    "timingsSeconds": {
                        "vaeLoad": load_seconds,
                        "vaeDecode": decode_seconds,
                        "gridQuery": grid_seconds,
                        "meshExport": mesh_seconds,
                        "total": elapsed,
                    },
                    "memory": {
                        **payload["runtime"]["memory"],
                        "atCompletion": memory_snapshot(),
                    },
                    "mlxMemory": mlx_memory(mx),
                },
                "outputs": {
                    "gridSummary": grid_summary,
                    "mesh": {
                        "path": mesh_path.name,
                        "bytes": mesh_path.stat().st_size,
                        "sha256": sha256_file(mesh_path),
                        **mesh_summary,
                    },
                },
            }
        )
        write_json_atomic(manifest_path, payload)
        print(manifest_path.resolve())
    except BaseException as error:
        payload.pop("outputs", None)
        runtime = dict(payload.get("runtime", {}))
        memory = dict(runtime.get("memory", {}))
        memory["atFailure"] = memory_snapshot()
        runtime.update(
            {
                "elapsedSeconds": time.perf_counter() - started,
                "memory": memory,
            }
        )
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
    main()


__all__ = [
    "EXPECTED_VAE_CONFIG",
    "EXPECTED_VAE_TENSOR_COUNT",
    "MESH_ACCEPTANCE_CONTRACT",
    "MESH_PROCESSING_CONTRACT",
    "MESH_RUN_KIND",
    "enforce_mesh_acceptance",
    "exact_vae_config_summary",
    "grid_to_mesh",
    "load_turbo_vae",
    "main",
    "parse_args",
    "verify_latent_run",
]

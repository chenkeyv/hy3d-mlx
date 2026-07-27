# Tencent Hunyuan 3D 2.0 is licensed under the Tencent Hunyuan 3D 2.0
# Community License Agreement, Copyright (C) 2025 Tencent. All Rights Reserved.
#
# MODIFIED FILE NOTICE: this file is new validation and orchestration code for
# an MLX translation of the official Tencent Hunyuan3D-2 inference pipeline.

"""Fail-closed schema-v2 validation for official-source MLX artifacts."""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import stat
from pathlib import Path
from typing import Any

import numpy as np

from hy3d_mlx.pipeline.provenance import (
    load_json,
    regular_file_record,
    verify_mlx_implementation,
    verify_model_manifest,
)


SCHEMA_VERSION = 2
LATENT_KIND = "hy3d-mlx-multiview-turbo-latent"
CONDITION_KIND = "hy3d-mlx-multiview-conditioning"
DIT_KIND = "hy3d-mlx-turbo-dit-latent"
MESH_KIND = "hy3d-mlx-turbo-vae-dense-mesh"
PARITY_KIND = "hy3d-mlx-official-pytorch-vs-mlx-multiview-conditioner-parity"
PREVIEW_KIND = "hy3d-mlx-file-only-mesh-preview"
RUN_KIND = "hy3d-mlx-geometry-run"
GUARD_KIND = "hy3d-mlx-host-guard"

CONDITION_SHAPE = (1, 4_110, 1_536)
LATENT_SHAPE = (1, 3_072, 64)
CANONICAL_THRESHOLDS = {
    "minimumCosineSimilarity": 0.9999,
    "maximumRootMeanSquaredError": 0.01,
    "maximumAbsoluteErrorPercentile99_99": 0.25,
    "outlierAbsoluteErrorThreshold": 0.5,
    "maximumOutlierFraction": 1e-5,
}
AXIS_CONTRACT = {
    "coordinateSystem": "right-handed",
    "horizontal": "X",
    "up": "+Y",
    "frontCamera": "+Z",
    "leftCamera": "+X",
    "backCamera": "-Z",
}


class ValidationError(ValueError):
    """Raised when a manifest or its physical artifact fails validation."""


def _absolute(path: Path) -> Path:
    return Path(os.path.abspath(os.path.expanduser(os.fspath(path))))


def _regular_directory(path: Path, context: str) -> Path:
    value = _absolute(path)
    try:
        metadata = value.lstat()
    except FileNotFoundError as error:
        raise ValidationError(f"Missing {context}: {value}") from error
    if stat.S_ISLNK(metadata.st_mode):
        raise ValidationError(f"Refusing symlinked {context}: {value}")
    if not stat.S_ISDIR(metadata.st_mode):
        raise ValidationError(f"Expected directory for {context}: {value}")
    for parent in value.parents:
        metadata = parent.lstat()
        if stat.S_ISLNK(metadata.st_mode):
            raise ValidationError(f"Refusing symlinked parent of {context}: {parent}")
    return value


def _mapping(value: Any, context: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValidationError(f"Expected object for {context}")
    return value


def _integer(value: Any, context: str, *, minimum: int | None = None) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValidationError(f"Expected integer for {context}")
    if minimum is not None and value < minimum:
        raise ValidationError(f"{context} must be at least {minimum}")
    return value


def _finite_number(value: Any, context: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValidationError(f"Expected number for {context}")
    result = float(value)
    if not math.isfinite(result):
        raise ValidationError(f"Expected finite number for {context}")
    return result


def _require_exact(actual: Any, expected: Any, context: str) -> None:
    if actual != expected or type(actual) is not type(expected):
        raise ValidationError(f"{context} changed: {actual!r} != {expected!r}")


def _reject_quantization_fields(value: Any, context: str = "manifest") -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            if "quantiz" in str(key).lower():
                raise ValidationError(f"Forbidden quantization field at {context}.{key}")
            _reject_quantization_fields(child, f"{context}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _reject_quantization_fields(child, f"{context}[{index}]")


def _file_from_record(
    root: Path,
    record: Any,
    *,
    context: str,
    expected_path: str,
) -> tuple[Path, dict[str, Any]]:
    value = _mapping(record, context)
    _require_exact(value.get("path"), expected_path, f"{context} path")
    physical = regular_file_record(root, expected_path)
    _require_exact(value.get("bytes"), physical["bytes"], f"{context} bytes")
    _require_exact(value.get("sha256"), physical["sha256"], f"{context} SHA-256")
    return root / expected_path, physical


def _load_tensor(
    path: Path,
    *,
    key: str,
    shape: tuple[int, ...],
) -> np.ndarray:
    from safetensors import safe_open

    with safe_open(path, framework="numpy") as tensors:
        keys = list(tensors.keys())
        if keys != [key]:
            raise ValidationError(f"Unexpected SafeTensors keys in {path}: {keys}")
        value = tensors.get_tensor(key)
    if value.shape != shape:
        raise ValidationError(f"Unexpected tensor shape in {path}: {value.shape}")
    if value.dtype != np.float16 or not np.isfinite(value).all():
        raise ValidationError(f"Tensor is not finite FP16: {path}")
    return np.ascontiguousarray(value)


def _validate_tensor_record(record: Any, array: np.ndarray, context: str) -> None:
    value = _mapping(record, context)
    contiguous = np.ascontiguousarray(array)
    numbers = contiguous.astype(np.float32)
    expected = {
        "shape": list(contiguous.shape),
        "dtype": "float16",
        "finite": True,
        "minimum": float(numbers.min()),
        "maximum": float(numbers.max()),
        "mean": float(numbers.mean()),
        "standardDeviation": float(numbers.std()),
        "sha256": hashlib.sha256(contiguous.tobytes()).hexdigest(),
    }
    _require_exact(value, expected, context)


def _validate_common(root: Path, expected_kind: str) -> tuple[dict[str, Any], dict[str, Any]]:
    manifest_record = regular_file_record(root, "manifest.json")
    manifest = load_json(root / "manifest.json")
    _require_exact(manifest.get("schemaVersion"), SCHEMA_VERSION, "schemaVersion")
    _require_exact(manifest.get("kind"), expected_kind, "manifest kind")
    _require_exact(manifest.get("status"), "complete", "manifest status")
    runtime = _mapping(manifest.get("runtime"), "runtime")
    _require_exact(runtime.get("activePhase"), "complete", "runtime active phase")
    if "outputs" not in manifest:
        raise ValidationError("Complete manifest has no outputs")
    _reject_quantization_fields(manifest)
    return manifest, manifest_record


def _validate_implementation_and_models(manifest: dict[str, Any]) -> None:
    implementation = _mapping(manifest.get("mlxImplementation"), "mlxImplementation")
    _require_exact(
        implementation.get("family"),
        "hy3d-mlx",
        "implementation family",
    )
    _require_exact(implementation.get("revision"), "v1", "implementation revision")
    _require_exact(
        implementation.get("precisionContract"),
        "exact-fp16",
        "implementation precision contract",
    )
    source = _mapping(implementation.get("officialSource"), "official source")
    source_path = source.get("path")
    if not isinstance(source_path, str) or not source_path:
        raise ValidationError("Official source provenance has no path")
    current = verify_mlx_implementation(Path(source_path))
    if implementation != current:
        raise ValidationError("MLX implementation provenance changed after the run")

    models = _mapping(manifest.get("models"), "models")
    model_manifest = models.get("manifest")
    if not isinstance(model_manifest, str) or not model_manifest:
        raise ValidationError("Model provenance has no manifest path")
    if verify_model_manifest(Path(model_manifest)) != models:
        raise ValidationError("Model provenance changed after the run")


def _validate_latent_parameters(parameters: Any) -> dict[str, Any]:
    value = _mapping(parameters, "latent parameters")
    expected = {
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
    for key, required in expected.items():
        _require_exact(value.get(key), required, f"latent parameter {key}")
    _integer(value.get("seed"), "latent seed", minimum=0)
    _integer(value.get("maximumInferenceSeconds"), "latent deadline", minimum=60)
    return value


def validate_latent_run(path: Path) -> dict[str, Any]:
    root = _regular_directory(path, "latent run")
    manifest, manifest_record = _validate_common(root, LATENT_KIND)
    _validate_implementation_and_models(manifest)
    parameters = _validate_latent_parameters(manifest.get("parameters"))
    outputs = _mapping(manifest.get("outputs"), "latent outputs")
    condition_record = _mapping(outputs.get("conditioning"), "conditioning output")
    latent_record = _mapping(outputs.get("latent"), "latent output")
    condition_path, condition_file = _file_from_record(
        root,
        condition_record,
        context="conditioning output",
        expected_path="conditioning.safetensors",
    )
    latent_path, latent_file = _file_from_record(
        root,
        latent_record,
        context="latent output",
        expected_path="latent.safetensors",
    )
    condition = _load_tensor(condition_path, key="condition", shape=CONDITION_SHAPE)
    latent = _load_tensor(latent_path, key="latent", shape=LATENT_SHAPE)
    _validate_tensor_record(condition_record.get("tensor"), condition, "conditioning tensor")
    _validate_tensor_record(latent_record.get("tensor"), latent, "latent tensor")

    stages = _mapping(manifest.get("stages"), "latent stages")
    conditioning = _mapping(stages.get("conditioning"), "conditioning stage")
    dit = _mapping(stages.get("dit"), "DiT stage")
    for stage, kind, context in (
        (conditioning, CONDITION_KIND, "conditioning stage"),
        (dit, DIT_KIND, "DiT stage"),
    ):
        _require_exact(stage.get("schemaVersion"), SCHEMA_VERSION, f"{context} schema")
        _require_exact(stage.get("status"), "complete", f"{context} status")
        _require_exact(stage.get("kind"), kind, f"{context} kind")
    _require_exact(conditioning.get("output"), condition_record, "conditioning stage output")
    _require_exact(dit.get("output"), latent_record, "DiT stage output")
    return {
        "kind": LATENT_KIND,
        "directory": str(root),
        "manifest": manifest_record,
        "parameters": parameters,
        "artifacts": {
            "conditioning": condition_file,
            "latent": latent_file,
        },
    }


def _validate_mesh_parameters(parameters: Any) -> dict[str, Any]:
    value = _mapping(parameters, "mesh parameters")
    expected = {
        "backend": "mlx-metal",
        "precisionContract": "exact-fp16",
        "activationDtype": "float16",
        "sourceWeightDtype": "float16",
        "numChunks": 20_000,
        "boxV": 1.01,
        "marchingCubesLevel": 0.0,
        "volumeQuery": "dense-vanilla",
        "flashVdmTopK": False,
    }
    for key, required in expected.items():
        _require_exact(value.get(key), required, f"mesh parameter {key}")
    resolution = _integer(value.get("octreeResolution"), "octree resolution", minimum=32)
    if resolution > 384:
        raise ValidationError("Octree resolution exceeds 384")
    _require_exact(value.get("gridSize"), [resolution + 1] * 3, "mesh grid size")
    _integer(value.get("maximumInferenceSeconds"), "mesh deadline", minimum=60)
    acceptance = _mapping(value.get("meshAcceptance"), "mesh acceptance")
    required_acceptance = {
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
    _require_exact(acceptance, required_acceptance, "mesh acceptance contract")
    processing = _mapping(value.get("meshProcessing"), "mesh processing")
    required_processing = {
        "constructor": "trimesh.Trimesh",
        "process": True,
        "validate": False,
        "removeDegenerateFaces": True,
        "removeUnreferencedVertices": True,
        "matchesPinnedUpstreamDefault": True,
    }
    _require_exact(processing, required_processing, "mesh processing contract")
    return value


def _physical_mesh(path: Path) -> dict[str, Any]:
    import trimesh

    loaded = trimesh.load(path, force="scene", process=False)
    if isinstance(loaded, trimesh.Scene):
        if not loaded.geometry:
            raise ValidationError("Mesh scene contains no geometry")
        mesh = loaded.to_geometry() if hasattr(loaded, "to_geometry") else loaded.dump(concatenate=True)
    elif isinstance(loaded, trimesh.Trimesh):
        mesh = loaded
    else:
        raise ValidationError(f"Unsupported mesh payload: {type(loaded)}")
    vertices = np.asarray(mesh.vertices)
    if len(vertices) == 0 or len(mesh.faces) == 0 or not np.isfinite(vertices).all():
        raise ValidationError("Mesh has empty or non-finite geometry")
    components = mesh.split(only_watertight=False)
    component_faces = [int(len(component.faces)) for component in components]
    edge_degrees = np.bincount(
        np.asarray(mesh.edges_unique_inverse, dtype=np.int64).reshape(-1)
    )
    return {
        "vertices": int(len(vertices)),
        "faces": int(len(mesh.faces)),
        "finiteVertices": True,
        "boundsMinimum": np.asarray(mesh.bounds[0], dtype=float).tolist(),
        "boundsMaximum": np.asarray(mesh.bounds[1], dtype=float).tolist(),
        "extents": np.asarray(mesh.extents, dtype=float).tolist(),
        "connectedComponents": len(components),
        "largestComponentFaceRatio": max(component_faces) / len(mesh.faces),
        "watertight": bool(mesh.is_watertight),
        "windingConsistent": bool(mesh.is_winding_consistent),
        "boundaryEdges": int(np.count_nonzero(edge_degrees == 1)),
        "nonManifoldEdges": int(np.count_nonzero(edge_degrees > 2)),
        "isVolume": bool(mesh.is_volume),
        "eulerNumber": int(mesh.euler_number),
    }


def validate_mesh_run(path: Path) -> dict[str, Any]:
    root = _regular_directory(path, "mesh run")
    manifest, manifest_record = _validate_common(root, MESH_KIND)
    _validate_implementation_and_models(manifest)
    parameters = _validate_mesh_parameters(manifest.get("parameters"))
    source = _mapping(manifest.get("sourceLatentRun"), "source latent run")
    source_directory = source.get("directory")
    if not isinstance(source_directory, str) or not source_directory:
        raise ValidationError("Mesh manifest has no source latent directory")
    latent_evidence = validate_guarded_run(Path(source_directory), LATENT_KIND)
    _require_exact(source.get("manifest"), latent_evidence["manifest"], "source latent manifest")
    _require_exact(source.get("guard"), latent_evidence["guard"], "source latent guard")

    outputs = _mapping(manifest.get("outputs"), "mesh outputs")
    mesh_record = _mapping(outputs.get("mesh"), "mesh output")
    mesh_path, mesh_file = _file_from_record(
        root,
        mesh_record,
        context="mesh output",
        expected_path="mesh.glb",
    )
    physical = _physical_mesh(mesh_path)
    for key, expected in physical.items():
        _require_exact(mesh_record.get(key), expected, f"mesh output {key}")
    processing = _mapping(mesh_record.get("processing"), "mesh output processing")
    processing_contract = parameters["meshProcessing"]
    for key, expected in processing_contract.items():
        _require_exact(processing.get(key), expected, f"mesh processing {key}")
    version = processing.get("trimeshVersion")
    if not isinstance(version, str) or not version:
        raise ValidationError("Mesh processing has no Trimesh version")
    source_vertices = _integer(
        processing.get("sourceVertices"), "source mesh vertices", minimum=1
    )
    source_faces = _integer(
        processing.get("sourceFaces"), "source mesh faces", minimum=1
    )
    vertices_merged = _integer(
        processing.get("verticesMerged"), "merged mesh vertices", minimum=0
    )
    unreferenced_removed = _integer(
        processing.get("unreferencedVerticesRemoved"),
        "unreferenced mesh vertices",
        minimum=0,
    )
    degenerate_removed = _integer(
        mesh_record.get("degenerateFacesRemoved"),
        "removed degenerate faces",
        minimum=0,
    )
    if source_vertices - vertices_merged - unreferenced_removed != physical["vertices"]:
        raise ValidationError("Mesh vertex-processing counts do not reconcile")
    if source_faces - degenerate_removed != physical["faces"]:
        raise ValidationError("Mesh face-processing counts do not reconcile")
    grid = _mapping(outputs.get("gridSummary"), "dense grid summary")
    _require_exact(
        grid.get("shape"), parameters["gridSize"], "dense grid shape"
    )
    _require_exact(grid.get("dtype"), "float32", "dense grid dtype")
    _require_exact(grid.get("finite"), True, "dense grid finiteness")
    grid_minimum = _finite_number(grid.get("minimum"), "dense grid minimum")
    grid_maximum = _finite_number(grid.get("maximum"), "dense grid maximum")
    _finite_number(grid.get("mean"), "dense grid mean")
    _finite_number(grid.get("standardDeviation"), "dense grid deviation")
    if not grid_minimum <= parameters["marchingCubesLevel"] <= grid_maximum:
        raise ValidationError("Marching-cubes level is outside the recorded dense grid")
    grid_sha = grid.get("sha256")
    if (
        not isinstance(grid_sha, str)
        or len(grid_sha) != 64
        or any(character not in "0123456789abcdef" for character in grid_sha)
    ):
        raise ValidationError("Dense grid SHA-256 is invalid")
    return {
        "kind": MESH_KIND,
        "directory": str(root),
        "manifest": manifest_record,
        "parameters": parameters,
        "sourceLatent": latent_evidence,
        "artifacts": {"mesh": mesh_file},
    }


def compare_fp16(
    reference: np.ndarray,
    candidate: np.ndarray,
    *,
    outlier_threshold: float = 0.5,
) -> dict[str, float]:
    if reference.shape != candidate.shape or reference.dtype != np.float16 or candidate.dtype != np.float16:
        raise ValidationError("Parity tensors must have matching FP16 shapes")
    if not np.isfinite(reference).all() or not np.isfinite(candidate).all():
        raise ValidationError("Parity tensors must be finite")
    left = reference.reshape(-1).astype(np.float64)
    right = candidate.reshape(-1).astype(np.float64)
    difference = left - right
    absolute = np.abs(difference)
    dot = float(np.dot(left, right))
    denominator = math.sqrt(float(np.dot(left, left)) * float(np.dot(right, right)))
    if denominator == 0:
        raise ValidationError("Parity cosine is undefined for zero-norm tensors")
    rmse = math.sqrt(float(np.dot(difference, difference)) / left.size)
    reference_rms = math.sqrt(float(np.dot(left, left)) / left.size)
    return {
        "cosineSimilarity": dot / denominator,
        "maximumAbsoluteError": float(absolute.max(initial=0.0)),
        "meanAbsoluteError": float(absolute.mean()),
        "rootMeanSquaredError": rmse,
        "relativeRootMeanSquaredError": rmse / reference_rms,
        "absoluteErrorPercentile99_99": float(np.quantile(absolute, 0.9999, method="linear")),
        "outlierAbsoluteErrorThreshold": outlier_threshold,
        "fractionAboveOutlierThreshold": float(np.count_nonzero(absolute > outlier_threshold) / left.size),
    }


def parity_passes(metrics: Any, thresholds: Any = CANONICAL_THRESHOLDS) -> bool:
    value = _mapping(metrics, "parity metrics")
    limit = _mapping(thresholds, "parity thresholds")
    required = (
        "cosineSimilarity",
        "maximumAbsoluteError",
        "meanAbsoluteError",
        "rootMeanSquaredError",
        "relativeRootMeanSquaredError",
        "absoluteErrorPercentile99_99",
        "outlierAbsoluteErrorThreshold",
        "fractionAboveOutlierThreshold",
    )
    numbers = {key: _finite_number(value.get(key), f"parity metric {key}") for key in required}
    if not -1.0 <= numbers["cosineSimilarity"] <= 1.0:
        return False
    if any(
        numbers[key] < 0
        for key in (
            "maximumAbsoluteError",
            "meanAbsoluteError",
            "rootMeanSquaredError",
            "relativeRootMeanSquaredError",
            "absoluteErrorPercentile99_99",
            "fractionAboveOutlierThreshold",
        )
    ):
        return False
    if numbers["outlierAbsoluteErrorThreshold"] <= 0:
        return False
    if numbers["fractionAboveOutlierThreshold"] > 1:
        return False
    return (
        numbers["cosineSimilarity"] >= limit["minimumCosineSimilarity"]
        and numbers["rootMeanSquaredError"] <= limit["maximumRootMeanSquaredError"]
        and numbers["absoluteErrorPercentile99_99"] <= limit["maximumAbsoluteErrorPercentile99_99"]
        and math.isclose(numbers["outlierAbsoluteErrorThreshold"], limit["outlierAbsoluteErrorThreshold"], rel_tol=0.0, abs_tol=1e-12)
        and numbers["fractionAboveOutlierThreshold"] <= limit["maximumOutlierFraction"]
    )


def validate_parity_run(path: Path) -> dict[str, Any]:
    root = _regular_directory(path, "parity run")
    manifest, manifest_record = _validate_common(root, PARITY_KIND)
    _validate_implementation_and_models(manifest)
    parameters = _mapping(manifest.get("parameters"), "parity parameters")
    expected_parameters = {
        "backend": "official-pytorch-mps-vs-mlx-metal",
        "precisionContract": "exact-fp16",
        "activationDtype": "float16",
        "sourceWeightDtype": "float16",
    }
    for key, expected in expected_parameters.items():
        _require_exact(parameters.get(key), expected, f"parity parameter {key}")
    _integer(
        parameters.get("maximumInferenceSeconds"),
        "parity deadline",
        minimum=60,
    )
    _require_exact(manifest.get("thresholds"), CANONICAL_THRESHOLDS, "parity thresholds")
    parity = _mapping(manifest.get("parity"), "parity result")
    _require_exact(parity.get("schemaVersion"), SCHEMA_VERSION, "parity schema")
    _require_exact(parity.get("status"), "pass", "parity status")
    _require_exact(parity.get("shape"), list(CONDITION_SHAPE), "parity shape")
    _require_exact(parity.get("dtype"), "float16", "parity dtype")
    _require_exact(parity.get("thresholds"), CANONICAL_THRESHOLDS, "embedded thresholds")

    outputs = _mapping(manifest.get("outputs"), "parity outputs")
    official_record = _mapping(outputs.get("officialConditioning"), "official conditioning")
    mlx_record = _mapping(outputs.get("mlxConditioning"), "MLX conditioning")
    parity_record = _mapping(outputs.get("parity"), "parity JSON")
    official_path, official_file = _file_from_record(
        root, official_record, context="official conditioning", expected_path="official-conditioning.safetensors"
    )
    mlx_path, mlx_file = _file_from_record(
        root, mlx_record, context="MLX conditioning", expected_path="mlx-conditioning.safetensors"
    )
    _, parity_file = _file_from_record(
        root, parity_record, context="parity JSON", expected_path="parity.json"
    )
    official = _load_tensor(official_path, key="condition", shape=CONDITION_SHAPE)
    mlx = _load_tensor(mlx_path, key="condition", shape=CONDITION_SHAPE)
    _validate_tensor_record(
        official_record.get("tensor"), official, "official conditioning tensor"
    )
    _validate_tensor_record(
        mlx_record.get("tensor"), mlx, "MLX conditioning tensor"
    )
    metrics = compare_fp16(
        official,
        mlx,
        outlier_threshold=CANONICAL_THRESHOLDS["outlierAbsoluteErrorThreshold"],
    )
    recorded_metrics = _mapping(parity.get("metrics"), "recorded parity metrics")
    for key, expected in metrics.items():
        actual = _finite_number(recorded_metrics.get(key), f"recorded metric {key}")
        if not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12):
            raise ValidationError(f"Recorded parity metric changed: {key}")
    if not parity_passes(recorded_metrics):
        raise ValidationError("Conditioner parity does not satisfy canonical thresholds")
    per_view = _mapping(parity.get("perViewMetrics"), "per-view parity metrics")
    tokens_per_view = CONDITION_SHAPE[1] // 3
    for index, view in enumerate(("front", "left", "back")):
        expected_metrics = compare_fp16(
            official[:, index * tokens_per_view : (index + 1) * tokens_per_view, :],
            mlx[:, index * tokens_per_view : (index + 1) * tokens_per_view, :],
            outlier_threshold=CANONICAL_THRESHOLDS[
                "outlierAbsoluteErrorThreshold"
            ],
        )
        recorded_view = _mapping(per_view.get(view), f"{view} parity metrics")
        for key, expected in expected_metrics.items():
            actual = _finite_number(recorded_view.get(key), f"{view} metric {key}")
            if not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12):
                raise ValidationError(f"Recorded per-view parity metric changed: {view}.{key}")
    stages = _mapping(manifest.get("stages"), "parity stages")
    official_stage = _mapping(stages.get("official"), "official parity stage")
    mlx_stage = _mapping(stages.get("mlx"), "MLX parity stage")
    for stage, kind, context in (
        (
            official_stage,
            "hunyuan3d-official-pytorch-mps-multiview-conditioning",
            "official parity stage",
        ),
        (mlx_stage, CONDITION_KIND, "MLX parity stage"),
    ):
        _require_exact(stage.get("schemaVersion"), SCHEMA_VERSION, f"{context} schema")
        _require_exact(stage.get("status"), "complete", f"{context} status")
        _require_exact(stage.get("kind"), kind, f"{context} kind")
    _require_exact(official_stage.get("output"), official_record, "official stage output")
    _require_exact(mlx_stage.get("output"), mlx_record, "MLX stage output")
    claims = _mapping(parity.get("claims"), "parity claims")
    _require_exact(claims.get("bitIdentical"), False, "parity bit-identical claim")
    _require_exact(load_json(root / "parity.json"), parity, "physical parity JSON")
    return {
        "kind": PARITY_KIND,
        "directory": str(root),
        "manifest": manifest_record,
        "parameters": parameters,
        "thresholds": dict(CANONICAL_THRESHOLDS),
        "artifacts": {
            "officialConditioning": official_file,
            "mlxConditioning": mlx_file,
            "parity": parity_file,
        },
    }


VALIDATORS = {
    LATENT_KIND: validate_latent_run,
    MESH_KIND: validate_mesh_run,
    PARITY_KIND: validate_parity_run,
}
SPECIAL_VALIDATORS = (PREVIEW_KIND, RUN_KIND)


def validate_run(path: Path, expected_kind: str | None = None) -> dict[str, Any]:
    root = _regular_directory(path, "run")
    manifest = load_json(root / "manifest.json")
    kind = manifest.get("kind")
    if expected_kind is not None and kind != expected_kind:
        raise ValidationError(f"Run kind mismatch: {kind!r} != {expected_kind!r}")
    validator = VALIDATORS.get(kind)
    if validator is None:
        raise ValidationError(f"Unsupported schema-v2 run kind: {kind!r}")
    return validator(root)


def validate_guard(path: Path, expected_child_kind: str) -> dict[str, Any]:
    root = _regular_directory(path, "guarded run")
    guard_record = regular_file_record(root, "guard.json")
    guard = load_json(root / "guard.json")
    _require_exact(guard.get("schemaVersion"), SCHEMA_VERSION, "guard schema")
    _require_exact(guard.get("kind"), GUARD_KIND, "guard kind")
    _require_exact(guard.get("status"), "complete", "guard status")
    _require_exact(
        guard.get("expectedChildKind"), expected_child_kind, "guard child kind"
    )
    _require_exact(guard.get("childReturnCode"), 0, "guard child return code")
    _require_exact(guard.get("terminationReason"), None, "guard termination reason")
    limits = _mapping(guard.get("limits"), "guard limits")
    required_limits = {
        "minimumFreeMemoryPercent": 10,
        "maximumSwapGrowthBytes": 2 * 1024**3,
        "deadlineScope": "entire-child-process",
        "mpsWatermarkOverridesRemoved": True,
    }
    for key, expected in required_limits.items():
        _require_exact(limits.get(key), expected, f"guard limit {key}")
    maximum_seconds = _integer(
        limits.get("maximumSeconds"), "guard maximum seconds", minimum=60
    )
    observed = _mapping(guard.get("observed"), "guard observations")
    minimum_free = _integer(
        observed.get("minimumFreeMemoryPercent"),
        "guard minimum free memory",
        minimum=0,
    )
    if minimum_free < required_limits["minimumFreeMemoryPercent"]:
        raise ValidationError("Guard observed memory below its required minimum")
    swap_growth = _integer(
        observed.get("maximumSwapGrowthBytes"),
        "guard maximum swap growth",
        minimum=0,
    )
    if swap_growth > required_limits["maximumSwapGrowthBytes"]:
        raise ValidationError("Guard observed swap growth above its limit")
    validation = _mapping(
        guard.get("childManifestValidation"), "guard child validation"
    )
    _require_exact(validation.get("status"), "passed", "guard validation status")
    evidence = validate_run(root, expected_child_kind)
    _require_exact(
        validation.get("manifest"), evidence.get("manifest"), "guard manifest binding"
    )
    manifest = load_json(root / "manifest.json")
    parameters = _mapping(manifest.get("parameters"), "guarded run parameters")
    _require_exact(
        parameters.get("maximumInferenceSeconds"),
        maximum_seconds,
        "guard deadline binding",
    )
    paths = _mapping(guard.get("paths"), "guard paths")
    log_value = paths.get("log")
    if not isinstance(log_value, str):
        raise ValidationError("Guard has no run-log path")
    log_path = _absolute(Path(log_value))
    if log_path != root / "run.log":
        raise ValidationError("Guard run-log path is not canonical")
    log_record = regular_file_record(root, "run.log")
    package_root = Path(__file__).resolve().parents[1]
    expected_tools = {
        "guard": regular_file_record(package_root, "pipeline/guard.py"),
        "validator": regular_file_record(package_root, "pipeline/validate.py"),
    }
    _require_exact(guard.get("tools"), expected_tools, "guard tool bindings")
    return {
        "kind": GUARD_KIND,
        "record": guard_record,
        "log": log_record,
        "limits": limits,
        "observed": {
            "minimumFreeMemoryPercent": minimum_free,
            "maximumSwapGrowthBytes": swap_growth,
        },
    }


def validate_guarded_run(
    path: Path, expected_kind: str | None = None
) -> dict[str, Any]:
    run = validate_run(path, expected_kind)
    guard = validate_guard(path, run["kind"])
    return {**run, "guard": guard}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument(
        "--expected-kind",
        choices=sorted((*VALIDATORS, *SPECIAL_VALIDATORS)),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.expected_kind == PREVIEW_KIND:
        from hy3d_mlx.pipeline.preview import validate_preview_record

        evidence = validate_preview_record(args.run_dir)
    elif args.expected_kind == RUN_KIND:
        from hy3d_mlx.pipeline.run import validate_geometry_run

        evidence = validate_geometry_run(args.run_dir)
    else:
        evidence = validate_run(args.run_dir, args.expected_kind)
    print(f"{evidence['kind']} OK: {evidence.get('directory', _absolute(args.run_dir))}")


if __name__ == "__main__":
    main()


__all__ = [
    "AXIS_CONTRACT",
    "CANONICAL_THRESHOLDS",
    "CONDITION_KIND",
    "CONDITION_SHAPE",
    "DIT_KIND",
    "GUARD_KIND",
    "LATENT_KIND",
    "LATENT_SHAPE",
    "MESH_KIND",
    "PARITY_KIND",
    "PREVIEW_KIND",
    "RUN_KIND",
    "SCHEMA_VERSION",
    "ValidationError",
    "compare_fp16",
    "parity_passes",
    "validate_latent_run",
    "validate_guard",
    "validate_guarded_run",
    "validate_mesh_run",
    "validate_parity_run",
    "validate_run",
]

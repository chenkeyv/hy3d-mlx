# Tencent Hunyuan 3D 2.0 is licensed under the Tencent Hunyuan 3D 2.0
# Community License Agreement, Copyright (C) 2025 Tencent. All Rights Reserved.
#
# MODIFIED FILE NOTICE: this file is new fresh-label orchestration for an MLX
# translation of the official Tencent Hunyuan3D-2 inference pipeline.

"""Run one fresh, guarded Hy3D-MLX latent, mesh, and preview chain."""

from __future__ import annotations

import argparse
import os
import platform
import re
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

from hy3d_mlx.pipeline.latent import validate_input_set
from hy3d_mlx.pipeline.preview import validate_preview_record
from hy3d_mlx.pipeline.provenance import (
    load_json,
    regular_file_record,
    require_new_file_path,
    utc_now,
    write_json_atomic,
)
from hy3d_mlx.pipeline.validate import (
    LATENT_KIND,
    MESH_KIND,
    PARITY_KIND,
    RUN_KIND,
    SCHEMA_VERSION,
    ValidationError,
    validate_guarded_run,
)


RUN_STATUS = "geometry-complete-likeness-pending"
MAX_INFERENCE_SECONDS = 60 * 60
RUN_LABEL_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def _absolute(path: Path) -> Path:
    return Path(os.path.abspath(os.path.expanduser(os.fspath(path))))


def _regular_or_create_directory(path: Path, context: str) -> Path:
    value = _absolute(path)
    missing: list[Path] = []
    cursor = value
    while True:
        try:
            metadata = cursor.lstat()
        except FileNotFoundError:
            missing.append(cursor)
            cursor = cursor.parent
            continue
        if stat.S_ISLNK(metadata.st_mode):
            raise ValidationError(f"Refusing symlinked {context}: {cursor}")
        if not stat.S_ISDIR(metadata.st_mode):
            raise ValidationError(f"Expected directory for {context}: {cursor}")
        if cursor == cursor.parent:
            break
        cursor = cursor.parent
    for candidate in reversed(missing):
        candidate.mkdir()
        metadata = candidate.lstat()
        if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISDIR(metadata.st_mode):
            raise ValidationError(f"Could not create regular {context}: {candidate}")
    return value


def _require_absent(path: Path, context: str) -> None:
    try:
        path.lstat()
    except FileNotFoundError:
        return
    raise ValidationError(f"Refusing to reuse {context}: {path}")


def _paths_overlap(left: Path, right: Path) -> bool:
    return left == right or left in right.parents or right in left.parents


def _run(arguments: list[str]) -> None:
    completed = subprocess.run(arguments, check=False)
    if completed.returncode != 0:
        raise RuntimeError(
            f"Hy3D-MLX pipeline command failed with status "
            f"{completed.returncode}: {arguments[:5]!r}"
        )


def _guard_command(
    *,
    output_dir: Path,
    expected_kind: str,
    environment_root: Path,
    child: list[str],
) -> list[str]:
    return [
        sys.executable,
        "-m",
        "hy3d_mlx.pipeline.guard",
        "--output-dir",
        str(output_dir),
        "--expected-kind",
        expected_kind,
        "--environment-root",
        str(environment_root),
        "--max-seconds",
        str(MAX_INFERENCE_SECONDS),
        "--",
        *child,
    ]


def _bindings(
    *,
    parity_dir: Path,
    latent_dir: Path,
    mesh_dir: Path,
) -> dict[str, Any]:
    parity = validate_guarded_run(parity_dir, PARITY_KIND)
    latent = validate_guarded_run(latent_dir, LATENT_KIND)
    mesh = validate_guarded_run(mesh_dir, MESH_KIND)
    preview = validate_preview_record(mesh_dir)
    parity_manifest = load_json(parity_dir / "manifest.json")
    latent_manifest = load_json(latent_dir / "manifest.json")
    mesh_manifest = load_json(mesh_dir / "manifest.json")
    implementation = parity_manifest.get("mlxImplementation")
    if latent_manifest.get("mlxImplementation") != implementation:
        raise ValidationError("Latent implementation differs from conditioner parity")
    if mesh_manifest.get("mlxImplementation") != implementation:
        raise ValidationError("Mesh implementation differs from conditioner parity")
    models = parity_manifest.get("models")
    if latent_manifest.get("models") != models or mesh_manifest.get("models") != models:
        raise ValidationError("Run stages do not use identical model provenance")
    parity_condition = parity["artifacts"]["mlxConditioning"]
    latent_condition = latent["artifacts"]["conditioning"]
    if parity_condition["sha256"] != latent_condition["sha256"]:
        raise ValidationError("Latent conditioning differs from the passed parity tensor")
    package_root = Path(__file__).resolve().parents[1]
    return {
        "parity": parity,
        "latent": latent,
        "mesh": mesh,
        "preview": preview,
        "wrapper": regular_file_record(package_root, "pipeline/run.py"),
    }


def validate_geometry_run(path: Path) -> dict[str, Any]:
    mesh_dir = _absolute(path)
    record = regular_file_record(mesh_dir, "run-manifest.json")
    manifest = load_json(mesh_dir / "run-manifest.json")
    if manifest.get("schemaVersion") != SCHEMA_VERSION:
        raise ValidationError("Geometry run schemaVersion is not 2")
    if manifest.get("kind") != RUN_KIND or manifest.get("status") != RUN_STATUS:
        raise ValidationError("Geometry run kind or status changed")
    paths = manifest.get("paths")
    if not isinstance(paths, dict):
        raise ValidationError("Geometry run has no paths object")
    parity_value = paths.get("parity")
    latent_value = paths.get("latent")
    mesh_value = paths.get("mesh")
    if not all(isinstance(value, str) and value for value in (parity_value, latent_value, mesh_value)):
        raise ValidationError("Geometry run has invalid stage paths")
    if _absolute(Path(mesh_value)) != mesh_dir:
        raise ValidationError("Geometry run mesh path is not canonical")
    parity_dir = _absolute(Path(parity_value))
    latent_dir = _absolute(Path(latent_value))
    if _paths_overlap(parity_dir, latent_dir) or _paths_overlap(parity_dir, mesh_dir):
        raise ValidationError("Parity and generated-output roots overlap")
    if _paths_overlap(latent_dir, mesh_dir):
        raise ValidationError("Latent and mesh output paths overlap")
    current = _bindings(
        parity_dir=parity_dir,
        latent_dir=latent_dir,
        mesh_dir=mesh_dir,
    )
    if manifest.get("bindings") != current:
        raise ValidationError("Geometry run artifact bindings changed")
    parameters = manifest.get("parameters")
    if not isinstance(parameters, dict):
        raise ValidationError("Geometry run has no parameters object")
    expected = {
        "precisionContract": "exact-fp16",
        "numInferenceSteps": 5,
        "guidanceScale": 5.0,
        "maximumInferenceSeconds": MAX_INFERENCE_SECONDS,
    }
    for key, required in expected.items():
        if parameters.get(key) != required or type(parameters.get(key)) is not type(required):
            raise ValidationError(f"Geometry run parameter changed: {key}")
    seed = parameters.get("seed")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValidationError("Geometry run seed is invalid")
    resolution = parameters.get("octreeResolution")
    if (
        not isinstance(resolution, int)
        or isinstance(resolution, bool)
        or not 32 <= resolution <= 384
    ):
        raise ValidationError("Geometry run resolution is invalid")
    preview_size = parameters.get("previewSize")
    if (
        not isinstance(preview_size, list)
        or len(preview_size) != 2
        or preview_size[0] != preview_size[1]
        or not isinstance(preview_size[0], int)
        or isinstance(preview_size[0], bool)
        or preview_size[0] < 512
        or preview_size[0] % 2
    ):
        raise ValidationError("Geometry run preview size is invalid")
    if current["latent"]["parameters"].get("seed") != seed:
        raise ValidationError("Geometry run seed differs from its latent")
    for stage in ("parity", "latent", "mesh"):
        if current[stage]["parameters"].get("maximumInferenceSeconds") != MAX_INFERENCE_SECONDS:
            raise ValidationError(f"Geometry run {stage} deadline is not canonical")
    if current["mesh"]["parameters"].get("octreeResolution") != resolution:
        raise ValidationError("Geometry run resolution differs from its mesh")
    if current["preview"].get("size") != preview_size:
        raise ValidationError("Geometry run preview size differs from its artifact")
    expected_acceptance = {
        "geometryStatus": "complete",
        "axisReviewStatus": "pending",
        "likenessReviewStatus": "pending",
        "fullAcceptanceClaimed": False,
        "materialColorTextureClaimed": False,
    }
    if manifest.get("acceptance") != expected_acceptance:
        raise ValidationError("Geometry run acceptance state changed")
    return {
        "kind": RUN_KIND,
        "status": RUN_STATUS,
        "record": record,
        "parameters": parameters,
        "bindings": current,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--validation-report", type=Path)
    parser.add_argument("--input-lock", type=Path)
    parser.add_argument("--model-manifest", type=Path, required=True)
    parser.add_argument("--official-upstream-repo-dir", type=Path, required=True)
    parser.add_argument("--environment-root", type=Path, required=True)
    parser.add_argument("--parity-run-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--run-label", required=True)
    parser.add_argument("--seed", type=int, default=12_345)
    parser.add_argument("--octree-resolution", type=int, default=380)
    parser.add_argument("--preview-size", type=int, default=1024)
    args = parser.parse_args(argv)
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        parser.error("The Hy3D-MLX pipeline requires native arm64 macOS")
    if RUN_LABEL_RE.fullmatch(args.run_label) is None:
        parser.error("--run-label must match [A-Za-z0-9][A-Za-z0-9._-]*")
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    if not 32 <= args.octree_resolution <= 384:
        parser.error("--octree-resolution must be between 32 and 384")
    if args.preview_size < 512 or args.preview_size % 2:
        parser.error("--preview-size must be an even integer of at least 512")
    if args.input_lock is not None and args.validation_report is None:
        parser.error("--input-lock requires --validation-report")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    output_root = _regular_or_create_directory(args.output_root, "output root")
    environment_root = _regular_or_create_directory(
        args.environment_root, "environment root"
    )
    parity_dir = _absolute(args.parity_run_dir)
    if _paths_overlap(output_root, parity_dir):
        raise ValidationError("Parity and generated-output roots must not overlap")
    validate_guarded_run(parity_dir, PARITY_KIND)
    current_inputs = validate_input_set(
        args.input_dir,
        args.validation_report,
        args.input_lock,
    )
    parity_inputs = load_json(parity_dir / "manifest.json").get("inputs")
    if not isinstance(parity_inputs, dict):
        raise ValidationError("Parity run has no input provenance")
    for view in ("front", "left", "back"):
        current_view = current_inputs["views"].get(view)
        parity_view = parity_inputs.get("views", {}).get(view)
        if not isinstance(current_view, dict) or not isinstance(parity_view, dict):
            raise ValidationError(f"Parity input provenance is incomplete for {view}")
        if current_view.get("sha256") != parity_view.get("sha256"):
            raise ValidationError(f"Current {view}.png differs from the parity input")

    latent_dir = output_root / (
        f"hy3d-mlx-latent-5step-seed-{args.seed}-{args.run_label}"
    )
    mesh_dir = output_root / (
        f"hy3d-mlx-mesh-r{args.octree_resolution}-5step-seed-"
        f"{args.seed}-{args.run_label}"
    )
    _require_absent(latent_dir, "latent run label")
    _require_absent(mesh_dir, "mesh run label")

    latent_child = [
        sys.executable,
        "-m",
        "hy3d_mlx.pipeline.latent",
        "--input-dir",
        str(_absolute(args.input_dir)),
        "--output-dir",
        str(latent_dir),
        "--model-manifest",
        str(_absolute(args.model_manifest)),
        "--official-upstream-repo-dir",
        str(_absolute(args.official_upstream_repo_dir)),
        "--environment-root",
        str(environment_root),
        "--seed",
        str(args.seed),
        "--num-inference-steps",
        "5",
        "--guidance-scale",
        "5.0",
        "--max-inference-seconds",
        str(MAX_INFERENCE_SECONDS),
    ]
    if args.validation_report is not None:
        latent_child.extend(
            ["--validation-report", str(_absolute(args.validation_report))]
        )
    if args.input_lock is not None:
        latent_child.extend(["--input-lock", str(_absolute(args.input_lock))])
    _run(
        _guard_command(
            output_dir=latent_dir,
            expected_kind=LATENT_KIND,
            environment_root=environment_root,
            child=latent_child,
        )
    )
    validate_guarded_run(latent_dir, LATENT_KIND)

    mesh_child = [
        sys.executable,
        "-m",
        "hy3d_mlx.pipeline.mesh",
        "--latent-run-dir",
        str(latent_dir),
        "--output-dir",
        str(mesh_dir),
        "--model-manifest",
        str(_absolute(args.model_manifest)),
        "--official-upstream-repo-dir",
        str(_absolute(args.official_upstream_repo_dir)),
        "--environment-root",
        str(environment_root),
        "--octree-resolution",
        str(args.octree_resolution),
        "--num-chunks",
        "20000",
        "--box-v",
        "1.01",
        "--mc-level",
        "0.0",
        "--max-inference-seconds",
        str(MAX_INFERENCE_SECONDS),
    ]
    _run(
        _guard_command(
            output_dir=mesh_dir,
            expected_kind=MESH_KIND,
            environment_root=environment_root,
            child=mesh_child,
        )
    )
    validate_guarded_run(mesh_dir, MESH_KIND)
    _run(
        [
            sys.executable,
            "-m",
            "hy3d_mlx.pipeline.preview",
            "--mesh-run-dir",
            str(mesh_dir),
            "--size",
            str(args.preview_size),
        ]
    )

    run_manifest_path = mesh_dir / "run-manifest.json"
    require_new_file_path(run_manifest_path, label="geometry run manifest")
    payload = {
        "schemaVersion": SCHEMA_VERSION,
        "kind": RUN_KIND,
        "status": RUN_STATUS,
        "createdAt": utc_now(),
        "paths": {
            "parity": str(parity_dir),
            "latent": str(latent_dir),
            "mesh": str(mesh_dir),
        },
        "parameters": {
            "precisionContract": "exact-fp16",
            "seed": args.seed,
            "numInferenceSteps": 5,
            "guidanceScale": 5.0,
            "octreeResolution": args.octree_resolution,
            "previewSize": [args.preview_size, args.preview_size],
            "maximumInferenceSeconds": MAX_INFERENCE_SECONDS,
        },
        "bindings": _bindings(
            parity_dir=parity_dir,
            latent_dir=latent_dir,
            mesh_dir=mesh_dir,
        ),
        "acceptance": {
            "geometryStatus": "complete",
            "axisReviewStatus": "pending",
            "likenessReviewStatus": "pending",
            "fullAcceptanceClaimed": False,
            "materialColorTextureClaimed": False,
        },
    }
    write_json_atomic(run_manifest_path, payload)
    validate_geometry_run(mesh_dir)
    print(run_manifest_path)


if __name__ == "__main__":
    main()


__all__ = [
    "MAX_INFERENCE_SECONDS",
    "RUN_STATUS",
    "main",
    "parse_args",
    "validate_geometry_run",
]

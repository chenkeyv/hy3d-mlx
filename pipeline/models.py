# Tencent Hunyuan 3D 2.0 is licensed under the Tencent Hunyuan 3D 2.0
# Community License Agreement, Copyright (C) 2025 Tencent. All Rights Reserved.
#
# MODIFIED FILE NOTICE: this file is new checkpoint staging and verification
# code for an MLX translation of the official Tencent Hunyuan3D-2 pipeline.

"""Download and checksum-bind the exact pinned geometry checkpoints."""

from __future__ import annotations

import argparse
import os
import stat
from pathlib import Path
from typing import Any

from hy3d_mlx.pipeline.provenance import (
    MODEL_SPECS,
    require_new_file_path,
    sha256_file,
    utc_now,
    verify_model_manifest,
    write_json_atomic,
)


class ModelStagingError(RuntimeError):
    """Raised when a downloaded checkpoint differs from its exact pin."""


def _absolute(path: Path) -> Path:
    return Path(os.path.abspath(os.path.expanduser(os.fspath(path))))


def _regular_or_create_directory(path: Path) -> Path:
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
            raise ModelStagingError(f"Refusing symlinked model root: {cursor}")
        if not stat.S_ISDIR(metadata.st_mode):
            raise ModelStagingError(f"Model parent is not a directory: {cursor}")
        if cursor == cursor.parent:
            break
        cursor = cursor.parent
    for candidate in reversed(missing):
        candidate.mkdir()
        metadata = candidate.lstat()
        if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISDIR(metadata.st_mode):
            raise ModelStagingError(
                f"Could not create regular model directory: {candidate}"
            )
    return value


def _physical_file(
    path: Path,
    *,
    expected_bytes: int,
    expected_sha256: str,
) -> dict[str, Any]:
    try:
        resolved = path.resolve(strict=True)
        metadata = resolved.lstat()
    except FileNotFoundError as error:
        raise ModelStagingError(f"Missing downloaded checkpoint file: {path}") from error
    if not stat.S_ISREG(metadata.st_mode):
        raise ModelStagingError(f"Checkpoint target is not a regular file: {path}")
    if metadata.st_size != expected_bytes:
        raise ModelStagingError(
            f"Checkpoint byte count changed: {path}: "
            f"{metadata.st_size} != {expected_bytes}"
        )
    digest = sha256_file(path)
    if digest != expected_sha256:
        raise ModelStagingError(
            f"Checkpoint SHA-256 changed: {path}: {digest} != {expected_sha256}"
        )
    return {
        "path": path.name,
        "bytes": metadata.st_size,
        "sha256": digest,
    }


def _stage_component(
    *,
    role: str,
    spec: dict[str, Any],
    cache_dir: Path,
    offline: bool,
) -> dict[str, Any]:
    from huggingface_hub import snapshot_download

    relatives = [
        f"{spec['subfolder']}/config.yaml",
        f"{spec['subfolder']}/model.fp16.safetensors",
    ]
    snapshot = Path(
        snapshot_download(
            repo_id=spec["modelId"],
            revision=spec["revision"],
            allow_patterns=relatives,
            cache_dir=cache_dir,
            local_files_only=offline,
        )
    )
    if snapshot.name != spec["revision"]:
        raise ModelStagingError(
            f"Resolved revision changed for {role}: {snapshot.name}"
        )
    model_dir = snapshot / spec["subfolder"]
    config = _physical_file(
        model_dir / "config.yaml",
        expected_bytes=spec["configBytes"],
        expected_sha256=spec["configSHA256"],
    )
    model = _physical_file(
        model_dir / "model.fp16.safetensors",
        expected_bytes=spec["modelBytes"],
        expected_sha256=spec["modelSHA256"],
    )
    config["path"] = relatives[0]
    model["path"] = relatives[1]
    return {
        "role": role,
        "modelId": spec["modelId"],
        "revision": spec["revision"],
        "resolvedRevision": spec["revision"],
        "subfolder": spec["subfolder"],
        "snapshotPath": str(snapshot.resolve()),
        "expectedConfigBytes": spec["configBytes"],
        "expectedConfigSHA256": spec["configSHA256"],
        "expectedModelBytes": spec["modelBytes"],
        "expectedModelSHA256": spec["modelSHA256"],
        "files": [config, model],
    }


def stage_models(
    model_root: Path,
    manifest_path: Path,
    *,
    offline: bool = False,
) -> dict[str, Any]:
    root = _regular_or_create_directory(model_root)
    manifest = _absolute(manifest_path)
    if manifest.parent != root:
        raise ModelStagingError("Model manifest must be directly inside --model-root")
    require_new_file_path(manifest, label="model manifest")
    cache_dir = _regular_or_create_directory(root / "huggingface")
    components = [
        _stage_component(
            role=role,
            spec=spec,
            cache_dir=cache_dir,
            offline=offline,
        )
        for role, spec in MODEL_SPECS.items()
    ]
    payload = {
        "schemaVersion": 1,
        "status": "turbo-models-ready",
        "createdAt": utc_now(),
        "offlineVerification": offline,
        "components": components,
    }
    write_json_atomic(manifest, payload)
    try:
        return verify_model_manifest(manifest)
    except BaseException:
        manifest.unlink(missing_ok=True)
        raise


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args(argv)
    if args.manifest is None:
        args.manifest = args.model_root / "turbo-models.json"
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    evidence = stage_models(args.model_root, args.manifest, offline=args.offline)
    print(evidence["manifest"])


if __name__ == "__main__":
    main()


__all__ = ["ModelStagingError", "main", "parse_args", "stage_models"]

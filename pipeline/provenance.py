# Tencent Hunyuan 3D 2.0 is licensed under the Tencent Hunyuan 3D 2.0
# Community License Agreement, Copyright (C) 2025 Tencent. All Rights Reserved.
#
# MODIFIED FILE NOTICE: this file is new provenance and runtime orchestration
# for an MLX translation of the official Tencent Hunyuan3D-2 inference code.

"""Fail-closed provenance helpers for the official Hunyuan3D-2 MLX port."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


OFFICIAL_REPOSITORY = "https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git"
OFFICIAL_REVISION = "f8db63096c8282cb27354314d896feba5ba6ff8a"
TRANSFORMERS_CLASS = "transformers.Dinov2Model"
TRANSFORMERS_REFERENCE_VERSION = "4.48.3"
TRANSFORMERS_OFFICIAL_REQUIREMENT = "transformers>=4.48.0"
TRANSFORMERS_REFERENCE_FILES = (
    {
        "path": "transformers/models/dinov2/modeling_dinov2.py",
        "bytes": 38_787,
        "sha256": "8637622a6eca5627b2c96b2dc982ea7b15e5c216603fb97370c0efaaf0663a3d",
    },
    {
        "path": "transformers/models/dinov2/configuration_dinov2.py",
        "bytes": 8_090,
        "sha256": "711faa73a6215c4581c0bf03f66d4101c248a5d30109015886e7b41b74e28896",
    },
)

MODEL_SPECS = {
    "multiview-shape-turbo": {
        "modelId": "tencent/Hunyuan3D-2mv",
        "revision": "3a761b539b29fe4ff64714813aa9560fd66f5de0",
        "subfolder": "hunyuan3d-dit-v2-mv-turbo",
        "configBytes": 1_667,
        "configSHA256": "4d9d7b21dd0669efd0a8da6024ecce28619b45a4ca5f3ea1394a54b3d38698f5",
        "modelBytes": 4_930_777_530,
        "modelSHA256": "172d7a989b99f66af760da0080d8c6f6350c72609536cf0c55b87a4afa574e45",
    },
    "flashvdm-turbo-vae": {
        "modelId": "tencent/Hunyuan3D-2",
        "revision": "9cd649ba6913f7a852e3286bad86bfa9a2d83dcf",
        "subfolder": "hunyuan3d-vae-v2-0-turbo",
        "configBytes": 336,
        "configSHA256": "91355c5acc412149996d19dbe46040d10fab888efd8bb910c76bad3a550f6ceb",
        "modelBytes": 407_410_402,
        "modelSHA256": "66b7af697118db2de00c22f63a385c75f9049709739281971837af9e4ce31cb4",
    },
}

# Byte counts and SHA-256 values are from OFFICIAL_REVISION.  These files are
# the complete official architectural basis for the inference-only MLX port,
# plus the upstream license/notice and package requirement declaration.
OFFICIAL_SOURCE_FILES: dict[str, tuple[int, str]] = {
    "LICENSE": (
        17_829,
        "94259df223918a5733677965c1bfe1774a2dba25042d9c3b47a3418ea6c1f324",
    ),
    "NOTICE": (
        32_065,
        "9ef89c88faf6fa97a7cc9ffc15deec7a8c27fb7ac9bca1f57e2884a5f8d48f42",
    ),
    "setup.py": (
        1_625,
        "2823bb49411646de1da85a1b3b16152690a66c5f376947adb7f68d3d6b2755ad",
    ),
    "hy3dgen/shapegen/models/conditioner.py": (
        9_192,
        "c735ef7abbdd0fad089e684a237ef30a6cb7616c2faa49a30571d3640c2865c9",
    ),
    "hy3dgen/shapegen/preprocessors.py": (
        5_992,
        "284dc24fabbf974bd6793ebd58e95b7700550d90371cacb96ad0889ec558de1e",
    ),
    "hy3dgen/shapegen/models/denoisers/hunyuan3ddit.py": (
        14_984,
        "0288db52767927a03bbbd687eba253f4567493d3d6c24c97b289ea7a1acd13c3",
    ),
    "hy3dgen/shapegen/models/autoencoders/model.py": (
        10_461,
        "22ea23cb832017e628f139b06743de5ef54c4fcb298f532f94c99a4a25996893",
    ),
    "hy3dgen/shapegen/models/autoencoders/attention_blocks.py": (
        26_121,
        "86590fe6b7dae1e3250d08df8291bc2825f754663a2335f31887c5f8065b6ed0",
    ),
    "hy3dgen/shapegen/models/autoencoders/volume_decoders.py": (
        18_300,
        "95ffab6bd0a11034bc2b7415fef1379e27c4d2238638f831a0456019d90484eb",
    ),
    "hy3dgen/shapegen/models/autoencoders/surface_extractors.py": (
        3_895,
        "4b53ab319955b22957963e7d9872de46e2c47b2aa5d5d897d62ede64aecc13cd",
    ),
    "hy3dgen/shapegen/schedulers.py": (
        18_997,
        "d3b25b84dac26f0e862cfc866da08df2d6592f01a0aaeda965782ab0fc1d8bba",
    ),
    "hy3dgen/shapegen/pipelines.py": (
        31_934,
        "3eb438997fca59f682866f529f1984d4852d717577c24743e5d9bfd5566fa467",
    ),
}

REQUIRED_BACKEND_FILES = (
    "__init__.py",
    "backend/__init__.py",
    "backend/layers.py",
    "backend/dinov2.py",
    "backend/dit.py",
    "backend/preprocess.py",
    "backend/scheduler.py",
    "backend/shape_vae.py",
    "backend/weights.py",
)

REQUIRED_PIPELINE_FILES = (
    "pipeline/__init__.py",
    "pipeline/provenance.py",
    "pipeline/latent.py",
    "pipeline/mesh.py",
    "pipeline/models.py",
    "pipeline/parity.py",
    "pipeline/guard.py",
    "pipeline/validate.py",
    "pipeline/preview.py",
    "pipeline/run.py",
    "bootstrap_macos.sh",
    "pyproject.toml",
    "uv.lock",
)

_SHA256_RE = re.compile(r"[0-9a-f]{64}")


class ProvenanceError(ValueError):
    """Raised when source or environment provenance is incomplete."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ProvenanceError(f"Missing JSON file: {path}") from error
    except json.JSONDecodeError as error:
        raise ProvenanceError(f"Invalid JSON file {path}: {error}") from error
    if not isinstance(value, dict):
        raise ProvenanceError(f"Expected a JSON object in {path}")
    return value


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        text=True,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _absolute(path: Path) -> Path:
    return Path(os.path.abspath(os.path.expanduser(os.fspath(path))))


def _require_directory(path: Path, *, label: str) -> None:
    try:
        metadata = path.lstat()
    except FileNotFoundError as error:
        raise ProvenanceError(f"Missing {label}: {path}") from error
    if stat.S_ISLNK(metadata.st_mode):
        raise ProvenanceError(f"Refusing symlinked {label}: {path}")
    if not stat.S_ISDIR(metadata.st_mode):
        raise ProvenanceError(f"Expected directory for {label}: {path}")


def _candidate(root: Path, relative: str) -> Path:
    relative_path = Path(relative)
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise ProvenanceError(f"Unsafe provenance path: {relative!r}")
    _require_directory(root, label="provenance root")
    cursor = root
    for part in relative_path.parts[:-1]:
        cursor = cursor / part
        _require_directory(cursor, label="provenance directory")
    return root / relative_path


def regular_file_record(
    root: Path,
    relative: str,
    *,
    expected_bytes: int | None = None,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Describe one source file without following a final or parent symlink."""

    root = _absolute(root)
    path = _candidate(root, relative)
    try:
        metadata = path.lstat()
    except FileNotFoundError as error:
        raise ProvenanceError(f"Missing provenance file: {path}") from error
    if stat.S_ISLNK(metadata.st_mode):
        raise ProvenanceError(f"Refusing symlinked provenance file: {path}")
    if not stat.S_ISREG(metadata.st_mode):
        raise ProvenanceError(f"Expected regular provenance file: {path}")
    actual_bytes = metadata.st_size
    if expected_bytes is not None and actual_bytes != expected_bytes:
        raise ProvenanceError(
            f"Unexpected byte count for {relative}: "
            f"{actual_bytes} != {expected_bytes}"
        )
    actual_sha256 = sha256_file(path)
    if expected_sha256 is not None and actual_sha256 != expected_sha256:
        raise ProvenanceError(
            f"Unexpected SHA-256 for {relative}: "
            f"{actual_sha256} != {expected_sha256}"
        )
    return {
        "path": relative,
        "bytes": actual_bytes,
        "sha256": actual_sha256,
    }


def prepare_output_dir(path: Path) -> Path:
    """Create one entirely fresh directory under non-symlinked parents."""

    output = _absolute(path)
    try:
        output.lstat()
    except FileNotFoundError:
        pass
    else:
        raise ProvenanceError(f"Refusing to reuse output path: {output}")

    for parent in reversed(output.parents):
        try:
            metadata = parent.lstat()
        except FileNotFoundError:
            parent.mkdir()
            metadata = parent.lstat()
        if stat.S_ISLNK(metadata.st_mode):
            raise ProvenanceError(f"Refusing symlinked output parent: {parent}")
        if not stat.S_ISDIR(metadata.st_mode):
            raise ProvenanceError(f"Output parent is not a directory: {parent}")
    output.mkdir()
    metadata = output.lstat()
    if not stat.S_ISDIR(metadata.st_mode) or stat.S_ISLNK(metadata.st_mode):
        raise ProvenanceError(f"Could not create a regular output directory: {output}")
    return output


def require_new_file_path(path: Path, *, label: str) -> None:
    """Require an absent final path beneath a regular, non-symlinked parent."""

    candidate = _absolute(path)
    _require_directory(candidate.parent, label=f"{label} parent")
    try:
        candidate.lstat()
    except FileNotFoundError:
        return
    raise ProvenanceError(f"Refusing pre-existing {label}: {candidate}")


def _run(arguments: list[str]) -> str:
    try:
        completed = subprocess.run(
            arguments,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        stderr = getattr(error, "stderr", "")
        detail = str(stderr).strip() or str(error)
        raise ProvenanceError(
            f"Provenance command failed: {arguments!r}: {detail}"
        ) from error
    return completed.stdout.strip()


def verify_official_repository(path: Path) -> dict[str, Any]:
    """Verify the clean pinned Tencent checkout and every ported source file."""

    root = _absolute(path)
    _require_directory(root, label="official repository")
    _require_directory(root / ".git", label="official repository metadata")
    repository = _run(["git", "-C", str(root), "remote", "get-url", "origin"])
    if repository != OFFICIAL_REPOSITORY:
        raise ProvenanceError(
            f"Unexpected official repository remote: {repository!r}"
        )
    revision = _run(["git", "-C", str(root), "rev-parse", "HEAD"])
    if revision != OFFICIAL_REVISION:
        raise ProvenanceError(
            f"Unexpected official revision: {revision} != {OFFICIAL_REVISION}"
        )
    dirty = [
        line
        for line in _run(
            ["git", "-C", str(root), "status", "--short", "--untracked-files=all"]
        ).splitlines()
        if line
    ]
    if dirty:
        raise ProvenanceError(
            "Official repository has local changes; restore the pinned checkout"
        )

    files = [
        regular_file_record(
            root,
            relative,
            expected_bytes=expected_bytes,
            expected_sha256=expected_sha256,
        )
        for relative, (expected_bytes, expected_sha256) in OFFICIAL_SOURCE_FILES.items()
    ]
    setup_path = root / "setup.py"
    setup_text = setup_path.read_text(encoding="utf-8")
    if TRANSFORMERS_OFFICIAL_REQUIREMENT not in setup_text:
        raise ProvenanceError(
            "Official Transformers requirement no longer matches the pinned contract"
        )
    return {
        "repository": repository,
        "path": str(root),
        "revision": revision,
        "localChanges": dirty,
        "files": files,
    }


def _component_by_role(
    manifest: dict[str, Any],
    role: str,
) -> dict[str, Any]:
    components = manifest.get("components")
    if not isinstance(components, list):
        raise ProvenanceError("Model manifest has no components array")
    matches = [
        item
        for item in components
        if isinstance(item, dict) and item.get("role") == role
    ]
    if len(matches) != 1:
        raise ProvenanceError(
            f"Model manifest must contain exactly one {role!r} component"
        )
    return matches[0]


def _resolved_model_file(
    path: Path,
    *,
    expected_bytes: int,
    expected_sha256: str,
) -> dict[str, Any]:
    """Verify a Hub snapshot file, allowing its content-addressed blob link."""

    try:
        resolved = path.resolve(strict=True)
        metadata = resolved.lstat()
    except FileNotFoundError as error:
        raise ProvenanceError(f"Missing staged model file: {path}") from error
    if not stat.S_ISREG(metadata.st_mode):
        raise ProvenanceError(f"Staged model target is not a regular file: {path}")
    if metadata.st_size != expected_bytes:
        raise ProvenanceError(f"Unexpected staged model byte count: {path}")
    digest = sha256_file(path)
    if digest != expected_sha256:
        raise ProvenanceError(f"Unexpected staged model SHA-256: {path}")
    return {
        "path": path.name,
        "bytes": metadata.st_size,
        "sha256": digest,
        "resolvedPath": str(resolved),
    }


def _verify_model_component(
    component: dict[str, Any],
    *,
    role: str,
    spec: dict[str, Any],
) -> dict[str, Any]:
    expected_fields = {
        "role": role,
        "modelId": spec["modelId"],
        "revision": spec["revision"],
        "resolvedRevision": spec["revision"],
        "subfolder": spec["subfolder"],
        "expectedConfigBytes": spec["configBytes"],
        "expectedConfigSHA256": spec["configSHA256"],
        "expectedModelBytes": spec["modelBytes"],
        "expectedModelSHA256": spec["modelSHA256"],
    }
    for field, expected in expected_fields.items():
        if component.get(field) != expected:
            raise ProvenanceError(
                f"Unexpected {field} for {role}: "
                f"{component.get(field)!r} != {expected!r}"
            )

    snapshot_value = component.get("snapshotPath")
    if not isinstance(snapshot_value, str):
        raise ProvenanceError(f"Missing snapshotPath for {role}")
    snapshot = _absolute(Path(snapshot_value))
    _require_directory(snapshot, label=f"{role} snapshot")
    if snapshot.name != spec["revision"]:
        raise ProvenanceError(f"Snapshot path revision mismatch for {role}")
    model_dir = snapshot / spec["subfolder"]
    _require_directory(model_dir, label=f"{role} model directory")
    config = _resolved_model_file(
        model_dir / "config.yaml",
        expected_bytes=spec["configBytes"],
        expected_sha256=spec["configSHA256"],
    )
    model = _resolved_model_file(
        model_dir / "model.fp16.safetensors",
        expected_bytes=spec["modelBytes"],
        expected_sha256=spec["modelSHA256"],
    )

    recorded_files = component.get("files")
    if not isinstance(recorded_files, list):
        raise ProvenanceError(f"Missing files array for {role}")
    expected_records = {
        f"{spec['subfolder']}/config.yaml": (
            spec["configBytes"],
            spec["configSHA256"],
        ),
        f"{spec['subfolder']}/model.fp16.safetensors": (
            spec["modelBytes"],
            spec["modelSHA256"],
        ),
    }
    for relative, (expected_bytes, expected_sha256) in expected_records.items():
        matches = [
            item
            for item in recorded_files
            if isinstance(item, dict) and item.get("path") == relative
        ]
        if len(matches) != 1:
            raise ProvenanceError(f"Missing recorded model file {relative}")
        if matches[0].get("bytes") != expected_bytes:
            raise ProvenanceError(f"Recorded byte count mismatch for {relative}")
        if matches[0].get("sha256") != expected_sha256:
            raise ProvenanceError(f"Recorded SHA-256 mismatch for {relative}")
    return {
        "role": role,
        "modelId": spec["modelId"],
        "revision": spec["revision"],
        "subfolder": spec["subfolder"],
        "localPath": str(model_dir),
        "files": [config, model],
    }


def verify_model_manifest(path: Path) -> dict[str, Any]:
    manifest_path = _absolute(path)
    manifest_record = regular_file_record(
        manifest_path.parent,
        manifest_path.name,
    )
    manifest = load_json(manifest_path)
    if manifest.get("schemaVersion") != 1:
        raise ProvenanceError("Unsupported staged model-manifest schema")
    if manifest.get("status") != "turbo-models-ready":
        raise ProvenanceError("Staged model manifest is not ready")
    components = [
        _verify_model_component(
            _component_by_role(manifest, role),
            role=role,
            spec=spec,
        )
        for role, spec in MODEL_SPECS.items()
    ]
    return {
        "manifest": str(manifest_path),
        "manifestSHA256": manifest_record["sha256"],
        "components": components,
    }


def _records(root: Path, relatives: Iterable[str]) -> list[dict[str, Any]]:
    return [regular_file_record(root, relative) for relative in relatives]


def verify_mlx_implementation(official_repo_dir: Path) -> dict[str, Any]:
    """Bind official source, DINO basis, and all local implementation files."""

    package_root = _absolute(Path(__file__).parents[1])
    official = verify_official_repository(official_repo_dir)
    return {
        "family": "hy3d-mlx",
        "revision": "v1",
        "backend": "mlx-metal",
        "precisionContract": "exact-fp16",
        "precision": {
            "sourceWeights": "float16",
            "activations": "float16",
        },
        "officialSource": official,
        "transformersDino": {
            "distribution": "transformers",
            "declaredRequirement": TRANSFORMERS_OFFICIAL_REQUIREMENT,
            "referenceVersion": TRANSFORMERS_REFERENCE_VERSION,
            "modelClass": TRANSFORMERS_CLASS,
            "module": "transformers.models.dinov2.modeling_dinov2",
            "license": "Apache-2.0",
            "referenceFiles": list(TRANSFORMERS_REFERENCE_FILES),
            "officialRequirementSource": next(
                item for item in official["files"] if item["path"] == "setup.py"
            ),
        },
        "localBackend": {
            "root": str(package_root),
            "files": _records(package_root, REQUIRED_BACKEND_FILES),
        },
        "localPipeline": {
            "root": str(package_root),
            "files": _records(package_root, REQUIRED_PIPELINE_FILES),
        },
    }


def write_verified_environment(output_path: Path, environment_root: Path) -> str:
    """Copy the bootstrap freeze only when the active interpreter still matches."""

    output = _absolute(output_path)
    require_new_file_path(output, label="environment record")
    root = _absolute(environment_root)
    _require_directory(root, label="MLX environment root")
    recorded = regular_file_record(root, "environment.freeze.txt")
    marker_path = _candidate(root, "environment.freeze.sha256")
    regular_file_record(root, "environment.freeze.sha256")
    expected = marker_path.read_text(encoding="utf-8").strip()
    if _SHA256_RE.fullmatch(expected) is None:
        raise ProvenanceError("Environment freeze marker is not one SHA-256 value")
    if recorded["sha256"] != expected:
        raise ProvenanceError("Recorded environment freeze hash is invalid")

    current = _run(
        [
            "uv",
            "pip",
            "freeze",
            "--no-config",
            "--python",
            sys.executable,
        ]
    ).rstrip() + "\n"
    current_digest = hashlib.sha256(current.encode("utf-8")).hexdigest()
    if current_digest != expected:
        raise ProvenanceError(
            "Active Python environment differs from the bootstrap freeze"
        )
    descriptor, temporary_name = tempfile.mkstemp(
        dir=output.parent,
        prefix=f".{output.name}.",
        suffix=".tmp",
        text=True,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(current)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(output)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return current_digest


__all__ = [
    "MODEL_SPECS",
    "OFFICIAL_REPOSITORY",
    "OFFICIAL_REVISION",
    "OFFICIAL_SOURCE_FILES",
    "ProvenanceError",
    "TRANSFORMERS_CLASS",
    "TRANSFORMERS_OFFICIAL_REQUIREMENT",
    "TRANSFORMERS_REFERENCE_VERSION",
    "load_json",
    "prepare_output_dir",
    "regular_file_record",
    "require_new_file_path",
    "sha256_file",
    "utc_now",
    "verify_mlx_implementation",
    "verify_model_manifest",
    "verify_official_repository",
    "write_json_atomic",
    "write_verified_environment",
]

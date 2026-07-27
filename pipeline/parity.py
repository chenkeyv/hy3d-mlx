# Tencent Hunyuan 3D 2.0 is licensed under the Tencent Hunyuan 3D 2.0
# Community License Agreement, Copyright (C) 2025 Tencent. All Rights Reserved.
#
# MODIFIED FILE NOTICE: this file is new parity orchestration for an MLX
# translation of the official Tencent Hunyuan3D-2 inference pipeline.

"""Compare the pinned official PyTorch conditioner with the MLX translation."""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import shutil
import stat
import subprocess
import sys
import tempfile
import textwrap
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

from hy3d_mlx.pipeline.latent import (
    VIEWS,
    exact_config_summary,
    expected_condition_shape,
    tensor_summary,
    validate_input_set,
)
from hy3d_mlx.pipeline.provenance import (
    TRANSFORMERS_REFERENCE_FILES,
    load_json,
    prepare_output_dir,
    require_new_file_path,
    sha256_file,
    utc_now,
    verify_mlx_implementation,
    verify_model_manifest,
    write_json_atomic,
    write_verified_environment,
)
from hy3d_mlx.pipeline.validate import (
    CANONICAL_THRESHOLDS,
    CONDITION_SHAPE,
    PARITY_KIND,
    SCHEMA_VERSION,
    compare_fp16,
    parity_passes,
)


OFFICIAL_STAGE_KIND = "hunyuan3d-official-pytorch-mps-multiview-conditioning"
DEFAULT_MAX_SECONDS = 60 * 60
OFFICIAL_CONDITION_PREFIX = "conditioner."
OFFICIAL_PYTHON_SERIES = "3.10"
OFFICIAL_TORCH_VERSION = "2.5.1"
OFFICIAL_TRANSFORMERS_VERSION = "4.48.3"


class ParityError(RuntimeError):
    """Raised when conditioner parity cannot be established."""


def _activate_official_source(path: Path) -> Path:
    root = path.expanduser().resolve()
    if not (root / "hy3dgen" / "__init__.py").is_file():
        raise ParityError(f"Missing official hy3dgen package under {root}")
    source = str(root)
    if source not in sys.path:
        sys.path.insert(0, source)
    return root


def _load_official_conditioner(
    source_dir: Path,
    checkpoint_path: Path,
    config: dict[str, Any],
) -> tuple[Any, dict[str, Any], Any]:
    _activate_official_source(source_dir)
    import torch
    from safetensors import safe_open

    from hy3dgen.shapegen.pipelines import instantiate_from_config

    with torch.device("meta"):
        conditioner = instantiate_from_config(config["conditioner"])
    expected = conditioner.state_dict()
    expected_keys = set(expected)
    provided: dict[str, Any] = {}
    tensor_bytes = 0
    with safe_open(checkpoint_path, framework="pt", device="cpu") as weights:
        source_keys = {
            key[len(OFFICIAL_CONDITION_PREFIX) :]
            for key in weights.keys()
            if key.startswith(OFFICIAL_CONDITION_PREFIX)
        }
        missing = sorted(expected_keys - source_keys)
        unexpected = sorted(source_keys - expected_keys)
        if missing or unexpected:
            raise ParityError(
                "Official conditioner key mismatch: "
                f"missing={missing[:8]} unexpected={unexpected[:8]}"
            )
        for local_name, expected_tensor in expected.items():
            tensor = weights.get_tensor(OFFICIAL_CONDITION_PREFIX + local_name)
            if tuple(tensor.shape) != tuple(expected_tensor.shape):
                raise ParityError(f"Official conditioner shape mismatch: {local_name}")
            if tensor.dtype != torch.float16:
                raise ParityError(f"Official conditioner tensor is not FP16: {local_name}")
            provided[local_name] = tensor
            tensor_bytes += tensor.numel() * tensor.element_size()
    incompatible = conditioner.load_state_dict(provided, strict=True, assign=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise ParityError(f"Official conditioner strict load failed: {incompatible}")
    del expected, provided
    gc.collect()
    conditioner.eval()
    conditioner.requires_grad_(False)
    meta_parameters = [
        name for name, parameter in conditioner.named_parameters() if parameter.is_meta
    ]
    meta_buffers = [name for name, buffer in conditioner.named_buffers() if buffer.is_meta]
    if meta_parameters or meta_buffers:
        raise ParityError(
            "Official conditioner retains meta tensors: "
            f"parameters={meta_parameters[:8]} buffers={meta_buffers[:8]}"
        )
    return (
        conditioner,
        {
            "component": "official-conditioner",
            "tensorCount": len(source_keys),
            "tensorBytes": tensor_bytes,
            "parameterCount": sum(
                parameter.numel() for parameter in conditioner.parameters()
            ),
            "parameterBytes": sum(
                parameter.numel() * parameter.element_size()
                for parameter in conditioner.parameters()
            ),
            "sourceDtype": "float16",
            "activationDtype": "float16",
            "loader": "meta-plus-strict-assign",
        },
        torch,
    )


def _official_worker(args: argparse.Namespace) -> None:
    import yaml
    from safetensors.numpy import save_file

    if "PYTORCH_MPS_HIGH_WATERMARK_RATIO" in os.environ:
        raise ParityError("PYTORCH_MPS_HIGH_WATERMARK_RATIO must remain unset")
    if "PYTORCH_MPS_LOW_WATERMARK_RATIO" in os.environ:
        raise ParityError("PYTORCH_MPS_LOW_WATERMARK_RATIO must remain unset")
    source_dir = _activate_official_source(args.official_source_dir)
    import hy3dgen
    import torch

    from hy3dgen.shapegen.pipelines import instantiate_from_config

    imported = Path(hy3dgen.__file__).resolve()
    if not imported.is_relative_to(source_dir):
        raise ParityError(f"hy3dgen imported from unexpected path: {imported}")
    if not torch.backends.mps.is_built() or not torch.backends.mps.is_available():
        raise ParityError("Official conditioner parity requires available MPS")

    config = yaml.safe_load(args.config_path.read_text(encoding="utf-8"))
    exact_config_summary(config)
    started = time.perf_counter()
    conditioner, weights, torch = _load_official_conditioner(
        source_dir,
        args.checkpoint_path,
        config,
    )
    conditioner.to(device="mps", dtype=torch.float16)
    torch.mps.synchronize()
    processor = instantiate_from_config(config["image_processor"])
    image_paths = {
        view: str((args.input_dir / f"{view}.png").resolve()) for view in VIEWS
    }
    prepared = processor(image_paths)
    view_indices = tuple(int(value) for value in prepared["view_idxs"])
    if view_indices != (0, 1, 2):
        raise ParityError(f"Unexpected official view order: {view_indices}")
    with torch.inference_mode():
        encoded = conditioner(
            image=prepared["image"],
            mask=prepared["mask"],
            view_idxs=[view_indices],
        )["main"]
    torch.mps.synchronize()
    condition = encoded.detach().to(device="cpu").contiguous().numpy().copy()
    if condition.shape != CONDITION_SHAPE:
        raise ParityError(f"Unexpected official condition shape: {condition.shape}")
    if condition.dtype != np.float16 or not np.isfinite(condition).all():
        raise ParityError("Official condition is not finite FP16")
    save_file({"condition": np.ascontiguousarray(condition)}, args.condition_path)
    result = {
        "schemaVersion": SCHEMA_VERSION,
        "status": "complete",
        "kind": OFFICIAL_STAGE_KIND,
        "timingsSeconds": {"total": time.perf_counter() - started},
        "weights": weights,
        "views": [
            {"view": view, "viewIndex": index} for index, view in enumerate(VIEWS)
        ],
        "output": {
            "path": args.condition_path.name,
            "bytes": args.condition_path.stat().st_size,
            "sha256": sha256_file(args.condition_path),
            "tensor": tensor_summary(condition),
        },
        "runtime": {
            "torchVersion": torch.__version__,
            "device": "mps",
            "dtype": "torch.float16",
            "importPath": str(imported),
        },
    }
    write_json_atomic(args.result_path, result)
    del encoded, condition, prepared, processor, conditioner
    gc.collect()
    torch.mps.empty_cache()
    print(args.result_path.resolve())


def _official_worker_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--official-source-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-path", type=Path, required=True)
    parser.add_argument("--config-path", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--condition-path", type=Path, required=True)
    parser.add_argument("--result-path", type=Path, required=True)
    return parser


def _remaining(deadline: float) -> float:
    value = deadline - time.monotonic()
    if value <= 0:
        raise TimeoutError("Conditioner parity exceeded its shared deadline")
    return value


def _run_worker(
    arguments: list[str],
    *,
    environment: dict[str, str],
    deadline: float,
    working_directory: Path | None = None,
) -> None:
    completed = subprocess.run(
        arguments,
        check=False,
        cwd=working_directory,
        env=environment,
        timeout=_remaining(deadline),
    )
    if completed.returncode != 0:
        raise ParityError(
            f"Conditioner worker exited with status {completed.returncode}: "
            f"{arguments[:4]!r}"
        )


def _stage_worker_package(destination_parent: Path) -> Path:
    """Copy only Python package sources beneath a stable import parent."""

    package_root = Path(__file__).resolve().parents[1]
    destination = destination_parent / "hy3d_mlx"
    sources = [
        package_root / "__init__.py",
        *sorted((package_root / "backend").glob("*.py")),
        *sorted((package_root / "pipeline").glob("*.py")),
    ]
    for source in sources:
        relative = source.relative_to(package_root)
        metadata = source.lstat()
        if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISREG(metadata.st_mode):
            raise ParityError(f"Refusing non-regular worker source: {source}")
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    if not (destination / "pipeline" / "parity.py").is_file():
        raise ParityError("Could not stage the parity worker package")
    return destination_parent


def _worker_environment(
    *,
    official: bool,
    package_parent: Path,
) -> dict[str, str]:
    environment = os.environ.copy()
    environment.pop("PYTORCH_MPS_HIGH_WATERMARK_RATIO", None)
    environment.pop("PYTORCH_MPS_LOW_WATERMARK_RATIO", None)
    environment["PYTHONPATH"] = str(package_parent)
    environment["PYTHONNOUSERSITE"] = "1"
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment["HF_HUB_OFFLINE"] = "1"
    environment["TRANSFORMERS_OFFLINE"] = "1"
    environment["HF_HUB_DISABLE_TELEMETRY"] = "1"
    if official:
        environment.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    return environment


def _run_source_worker(
    arguments: list[str],
    *,
    official: bool,
    deadline: float,
) -> None:
    """Run one worker from isolated pure sources, independent of repo name."""

    with tempfile.TemporaryDirectory(
        prefix="hunyuan3d-mlx-worker-source."
    ) as temporary_name:
        package_parent = _stage_worker_package(Path(temporary_name))
        _run_worker(
            arguments,
            environment=_worker_environment(
                official=official,
                package_parent=package_parent,
            ),
            deadline=deadline,
            working_directory=package_parent,
        )


def _validate_transformers_reference_files(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise ParityError("Official Python returned no Transformers source evidence")
    expected = {item["path"]: item for item in TRANSFORMERS_REFERENCE_FILES}
    if len(value) != len(expected):
        raise ParityError("Official Python returned incomplete Transformers sources")

    verified: list[dict[str, Any]] = []
    seen: set[str] = set()
    for record in value:
        if not isinstance(record, dict):
            raise ParityError("Official Python returned invalid source evidence")
        relative = record.get("path")
        wanted = expected.get(relative)
        if wanted is None or relative in seen:
            raise ParityError(f"Unexpected Transformers source record: {relative!r}")
        seen.add(relative)
        if record.get("regular") is not True or record.get("symlink") is not False:
            raise ParityError(f"Transformers source is not a regular file: {relative}")
        absolute = record.get("absolutePath")
        if not isinstance(absolute, str) or not Path(absolute).is_absolute():
            raise ParityError(f"Transformers source path is invalid: {relative}")
        for field in ("bytes", "sha256"):
            if record.get(field) != wanted[field]:
                raise ParityError(
                    f"Transformers {relative} {field} changed: "
                    f"{record.get(field)!r} != {wanted[field]!r}"
                )
        verified.append(record)
    return sorted(verified, key=lambda item: item["path"])


def _python_executable(path: Path) -> Path:
    """Return an absolute executable path without collapsing a venv symlink."""

    executable = Path(os.path.abspath(os.path.expanduser(os.fspath(path))))
    if not executable.is_file() or not os.access(executable, os.X_OK):
        raise ParityError(f"Official Python is not executable: {executable}")
    return executable


def _capture_python_environment(python: Path, output_path: Path) -> dict[str, Any]:
    executable = _python_executable(python)
    require_new_file_path(output_path, label="official environment record")
    code = textwrap.dedent(
        """
        import hashlib
        import json
        import platform
        import stat
        from pathlib import Path

        import torch
        import transformers
        from transformers.models.dinov2 import configuration_dinov2
        from transformers.models.dinov2 import modeling_dinov2

        references = []
        for relative, module in (
            ("transformers/models/dinov2/modeling_dinov2.py", modeling_dinov2),
            ("transformers/models/dinov2/configuration_dinov2.py", configuration_dinov2),
        ):
            path = Path(module.__file__).absolute()
            metadata = path.lstat()
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            references.append({
                "path": relative,
                "absolutePath": str(path),
                "bytes": metadata.st_size,
                "sha256": digest.hexdigest(),
                "regular": stat.S_ISREG(metadata.st_mode),
                "symlink": stat.S_ISLNK(metadata.st_mode),
            })
        print(json.dumps({
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "transformersReferenceFiles": references,
        }, sort_keys=True))
        """
    ).strip()
    try:
        identity = subprocess.run(
            [str(executable), "-c", code],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    except subprocess.CalledProcessError as error:
        detail = error.stderr.strip() or str(error)
        raise ParityError(f"Official Python identity check failed: {detail}") from error
    try:
        identity_payload = json.loads(identity.stdout)
    except json.JSONDecodeError as error:
        raise ParityError("Official Python returned invalid version metadata") from error
    if not isinstance(identity_payload, dict):
        raise ParityError("Official Python returned invalid identity metadata")
    references = _validate_transformers_reference_files(
        identity_payload.pop("transformersReferenceFiles", None)
    )
    versions = identity_payload
    expected_versions = {
        "python": OFFICIAL_PYTHON_SERIES,
        "torch": OFFICIAL_TORCH_VERSION,
        "transformers": OFFICIAL_TRANSFORMERS_VERSION,
    }
    for key, expected in expected_versions.items():
        actual = versions.get(key)
        normalized = str(actual).split("+", 1)[0]
        if key == "python":
            normalized = ".".join(normalized.split(".")[:2])
        if normalized != expected:
            raise ParityError(
                f"Official oracle {key} changed: {actual!r} != {expected!r}"
            )
    freeze_code = (
        "import importlib.metadata as m; "
        "print('\\n'.join(sorted((d.metadata.get('Name') or d.name) + '==' + "
        "d.version for d in m.distributions())))"
    )
    freeze = subprocess.run(
        [str(executable), "-c", freeze_code],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ).stdout.rstrip() + "\n"
    descriptor, temporary_name = tempfile.mkstemp(
        dir=output_path.parent,
        prefix=f".{output_path.name}.",
        suffix=".tmp",
        text=True,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(freeze)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, output_path)
        temporary.unlink()
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return {
        "python": str(executable),
        "versions": versions,
        "transformersReferenceFiles": references,
        "freeze": {
            "path": output_path.name,
            "bytes": output_path.stat().st_size,
            "sha256": sha256_file(output_path),
        },
    }


def _component_by_role(models: dict[str, Any], role: str) -> dict[str, Any]:
    matches = [
        item
        for item in models.get("components", [])
        if isinstance(item, dict) and item.get("role") == role
    ]
    if len(matches) != 1:
        raise ParityError(f"Expected one verified model component for {role}")
    return matches[0]


def _load_condition(path: Path) -> np.ndarray:
    from safetensors import safe_open

    with safe_open(path, framework="numpy") as tensors:
        if list(tensors.keys()) != ["condition"]:
            raise ParityError(f"Unexpected SafeTensors keys in {path}")
        value = tensors.get_tensor("condition")
    if value.shape != expected_condition_shape():
        raise ParityError(f"Unexpected condition shape in {path}: {value.shape}")
    if value.dtype != np.float16 or not np.isfinite(value).all():
        raise ParityError(f"Condition is not finite FP16: {path}")
    return np.ascontiguousarray(value)


def _per_view_metrics(official: np.ndarray, mlx: np.ndarray) -> dict[str, Any]:
    tokens_per_view = CONDITION_SHAPE[1] // len(VIEWS)
    return {
        view: compare_fp16(
            official[:, index * tokens_per_view : (index + 1) * tokens_per_view, :],
            mlx[:, index * tokens_per_view : (index + 1) * tokens_per_view, :],
            outlier_threshold=CANONICAL_THRESHOLDS["outlierAbsoluteErrorThreshold"],
        )
        for index, view in enumerate(VIEWS)
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--validation-report", type=Path)
    parser.add_argument("--input-lock", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-manifest", type=Path, required=True)
    parser.add_argument("--official-upstream-repo-dir", type=Path, required=True)
    parser.add_argument("--official-python", type=Path, required=True)
    parser.add_argument("--environment-root", type=Path, required=True)
    parser.add_argument("--max-seconds", type=int, default=DEFAULT_MAX_SECONDS)
    args = parser.parse_args(argv)
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        parser.error("Conditioner parity requires native arm64 macOS")
    if args.max_seconds < 60:
        parser.error("--max-seconds must be at least 60")
    if args.input_lock is not None and args.validation_report is None:
        parser.error("--input-lock requires --validation-report")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    output_dir = prepare_output_dir(args.output_dir)
    manifest_path = output_dir / "manifest.json"
    official_path = output_dir / "official-conditioning.safetensors"
    official_result_path = output_dir / "official-conditioning.json"
    mlx_path = output_dir / "mlx-conditioning.safetensors"
    mlx_result_path = output_dir / "mlx-conditioning.json"
    parity_path = output_dir / "parity.json"
    official_environment_path = output_dir / "official-environment.txt"
    mlx_environment_path = output_dir / "mlx-environment.txt"
    for path, label in (
        (manifest_path, "parity manifest"),
        (official_path, "official condition"),
        (official_result_path, "official condition record"),
        (mlx_path, "MLX condition"),
        (mlx_result_path, "MLX condition record"),
        (parity_path, "parity record"),
        (official_environment_path, "official environment record"),
        (mlx_environment_path, "MLX environment record"),
    ):
        require_new_file_path(path, label=label)

    payload: dict[str, Any] = {
        "schemaVersion": SCHEMA_VERSION,
        "status": "running",
        "startedAt": utc_now(),
        "kind": PARITY_KIND,
        "parameters": {
            "backend": "official-pytorch-mps-vs-mlx-metal",
            "precisionContract": "exact-fp16",
            "activationDtype": "float16",
            "sourceWeightDtype": "float16",
            "maximumInferenceSeconds": args.max_seconds,
        },
        "inputs": validate_input_set(
            args.input_dir,
            args.validation_report,
            args.input_lock,
        ),
        "thresholds": dict(CANONICAL_THRESHOLDS),
        "claims": {
            "bitIdentical": False,
            "scope": "conditioner numerical parity only",
            "maximumAbsoluteError": "diagnostic, not the sole pass criterion",
        },
        "runtime": {"activePhase": "preflight"},
    }
    write_json_atomic(manifest_path, payload)
    started = time.perf_counter()
    deadline = time.monotonic() + args.max_seconds
    try:
        implementation = verify_mlx_implementation(args.official_upstream_repo_dir)
        models = verify_model_manifest(args.model_manifest)
        shape = _component_by_role(models, "multiview-shape-turbo")
        model_dir = Path(shape["localPath"])
        config_path = model_dir / "config.yaml"
        checkpoint_path = model_dir / "model.fp16.safetensors"
        import yaml

        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        payload.update(
            {
                "mlxImplementation": implementation,
                "models": models,
                "config": exact_config_summary(config),
                "environments": {
                    "official": _capture_python_environment(
                        args.official_python,
                        official_environment_path,
                    ),
                    "mlx": {
                        "path": mlx_environment_path.name,
                        "sha256": write_verified_environment(
                            mlx_environment_path,
                            args.environment_root,
                        ),
                    },
                },
            }
        )
        payload["runtime"].update(
            {
                "activePhase": "official-conditioner",
                "inferenceStartedAt": utc_now(),
                "inferenceStartUnixSeconds": time.time(),
            }
        )
        write_json_atomic(manifest_path, payload)

        _run_source_worker(
            [
                str(_python_executable(args.official_python)),
                "-m",
                "hy3d_mlx.pipeline.parity",
                "_official_worker",
                "--official-source-dir",
                str(args.official_upstream_repo_dir.resolve()),
                "--checkpoint-path",
                str(checkpoint_path.resolve()),
                "--config-path",
                str(config_path.resolve()),
                "--input-dir",
                str(args.input_dir.resolve()),
                "--condition-path",
                str(official_path),
                "--result-path",
                str(official_result_path),
            ],
            official=True,
            deadline=deadline,
        )
        official_result = load_json(official_result_path)
        payload["runtime"]["activePhase"] = "mlx-conditioner"
        payload["stages"] = {"official": official_result}
        write_json_atomic(manifest_path, payload)

        _run_source_worker(
            [
                sys.executable,
                "-m",
                "hy3d_mlx.pipeline.latent",
                "_condition_worker",
                "--checkpoint-path",
                str(checkpoint_path.resolve()),
                "--config-path",
                str(config_path.resolve()),
                "--input-dir",
                str(args.input_dir.resolve()),
                "--condition-path",
                str(mlx_path),
                "--result-path",
                str(mlx_result_path),
            ],
            official=False,
            deadline=deadline,
        )
        mlx_result = load_json(mlx_result_path)
        payload["runtime"]["activePhase"] = "comparison"
        payload["stages"]["mlx"] = mlx_result
        write_json_atomic(manifest_path, payload)

        official = _load_condition(official_path)
        mlx = _load_condition(mlx_path)
        metrics = compare_fp16(
            official,
            mlx,
            outlier_threshold=CANONICAL_THRESHOLDS["outlierAbsoluteErrorThreshold"],
        )
        passed = parity_passes(metrics)
        parity = {
            "schemaVersion": SCHEMA_VERSION,
            "status": "pass" if passed else "failed",
            "shape": list(CONDITION_SHAPE),
            "dtype": "float16",
            "metrics": metrics,
            "perViewMetrics": _per_view_metrics(official, mlx),
            "thresholds": dict(CANONICAL_THRESHOLDS),
            "claims": payload["claims"],
        }
        write_json_atomic(parity_path, parity)
        if not passed:
            raise ParityError(
                "Conditioner parity failed: "
                f"cosine={metrics['cosineSimilarity']:.9f} "
                f"rmse={metrics['rootMeanSquaredError']:.9f} "
                f"p99.99={metrics['absoluteErrorPercentile99_99']:.9f} "
                f"outliers={metrics['fractionAboveOutlierThreshold']:.9g}"
            )
        elapsed = time.perf_counter() - started
        payload.update(
            {
                "status": "complete",
                "completedAt": utc_now(),
                "parity": parity,
                "runtime": {
                    **payload["runtime"],
                    "activePhase": "complete",
                    "timingsSeconds": {"total": elapsed},
                },
                "outputs": {
                    "officialConditioning": official_result["output"],
                    "mlxConditioning": mlx_result["output"],
                    "parity": {
                        "path": parity_path.name,
                        "bytes": parity_path.stat().st_size,
                        "sha256": sha256_file(parity_path),
                    },
                },
            }
        )
        write_json_atomic(manifest_path, payload)
        print(manifest_path.resolve())
    except BaseException as error:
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
                "runtime": {
                    **_mapping_or_empty(payload.get("runtime")),
                    "elapsedSeconds": time.perf_counter() - started,
                },
            }
        )
        if parity_path.is_file():
            payload["parity"] = load_json(parity_path)
        write_json_atomic(manifest_path, payload)
        raise


def _mapping_or_empty(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, dict) else {}


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "_official_worker":
        sys.argv.pop(1)
        _official_worker(_official_worker_parser().parse_args())
    else:
        main()


__all__ = [
    "DEFAULT_MAX_SECONDS",
    "OFFICIAL_STAGE_KIND",
    "ParityError",
    "main",
    "parse_args",
]

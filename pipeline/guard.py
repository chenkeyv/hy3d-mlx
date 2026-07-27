# Tencent Hunyuan 3D 2.0 is licensed under the Tencent Hunyuan 3D 2.0
# Community License Agreement, Copyright (C) 2025 Tencent. All Rights Reserved.
#
# MODIFIED FILE NOTICE: this file is new runtime supervision code for an MLX
# translation of the official Tencent Hunyuan3D-2 inference pipeline.

"""Supervise one Hy3D-MLX workload with hard memory and time gates."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import platform
import re
import resource
import signal
import stat
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

from hy3d_mlx.pipeline.provenance import (
    prepare_output_dir,
    regular_file_record,
    require_new_file_path,
    utc_now,
    write_json_atomic,
)
from hy3d_mlx.pipeline.validate import VALIDATORS, validate_run


GUARD_KIND = "hy3d-mlx-host-guard"
MINIMUM_FREE_MEMORY_PERCENT = 10
MAXIMUM_SWAP_GROWTH_BYTES = 2 * 1024**3
DEFAULT_MAX_SECONDS = 60 * 60
DEFAULT_POLL_SECONDS = 2.0
TERMINATION_GRACE_SECONDS = 15.0


class GuardError(RuntimeError):
    """Raised when a host preflight or supervision contract fails."""


def _run_optional(arguments: list[str]) -> dict[str, Any]:
    try:
        completed = subprocess.run(
            arguments,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    except OSError as error:
        return {"arguments": arguments, "error": f"{type(error).__name__}: {error}"}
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


def _process_tree_rss_bytes(root_pid: int) -> int | None:
    result = _run_optional(["/bin/ps", "-axo", "pid=,ppid=,rss="])
    if result.get("returnCode") != 0:
        return None
    rows: dict[int, tuple[int, int]] = {}
    for line in str(result.get("stdout", "")).splitlines():
        fields = line.split()
        if len(fields) != 3:
            continue
        try:
            pid, parent, rss_kib = (int(field) for field in fields)
        except ValueError:
            continue
        rows[pid] = (parent, rss_kib)
    descendants = {root_pid}
    changed = True
    while changed:
        changed = False
        for pid, (parent, _) in rows.items():
            if parent in descendants and pid not in descendants:
                descendants.add(pid)
                changed = True
    if not descendants.intersection(rows):
        return None
    return sum(rows[pid][1] for pid in descendants if pid in rows) * 1024


def memory_snapshot(child_pid: int | None = None) -> dict[str, Any]:
    pressure = _run_optional(["/usr/bin/memory_pressure", "-Q"])
    swap = _run_optional(["/usr/sbin/sysctl", "-n", "vm.swapusage"])
    return {
        "supervisorMaxRssBytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "childTreeRssBytes": (
            _process_tree_rss_bytes(child_pid) if child_pid is not None else None
        ),
        "memoryPressure": {
            **pressure,
            "freePercent": _free_memory_percent(str(pressure.get("stdout", ""))),
        },
        "swap": {
            **swap,
            "usedBytes": _swap_used_bytes(str(swap.get("stdout", ""))),
        },
    }


def enforce_limits(before: dict[str, Any], after: dict[str, Any], *, stage: str) -> None:
    free_percent = after.get("memoryPressure", {}).get("freePercent")
    if not isinstance(free_percent, int):
        raise GuardError(f"{stage} could not determine system memory pressure")
    if free_percent < MINIMUM_FREE_MEMORY_PERCENT:
        raise GuardError(f"{stage} left only {free_percent}% system memory free")
    baseline_swap = before.get("swap", {}).get("usedBytes")
    current_swap = after.get("swap", {}).get("usedBytes")
    if not isinstance(baseline_swap, int) or not isinstance(current_swap, int):
        raise GuardError(f"{stage} could not determine swap usage")
    growth = current_swap - baseline_swap
    if growth > MAXIMUM_SWAP_GROWTH_BYTES:
        raise GuardError(
            f"{stage} increased swap by {growth} bytes; "
            f"limit is {MAXIMUM_SWAP_GROWTH_BYTES}"
        )


def _manifest_value(path: Path, field: str) -> Any | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None
    runtime = value.get("runtime") if isinstance(value, dict) else None
    return runtime.get(field) if isinstance(runtime, dict) else None


def _finalize_interrupted_manifest(path: Path, reason: str) -> bool:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return False
    if not isinstance(value, dict) or value.get("status") != "running":
        return False
    value.pop("outputs", None)
    value.update(
        {
            "status": "failed",
            "completedAt": utc_now(),
            "error": {"type": "GuardTermination", "message": reason},
        }
    )
    write_json_atomic(path, value)
    return True


def _stop_process_group(process: subprocess.Popen[Any]) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=TERMINATION_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def _fresh_output_parent(path: Path) -> tuple[Path, Path]:
    output = Path(os.path.abspath(os.path.expanduser(os.fspath(path))))
    try:
        output.lstat()
    except FileNotFoundError:
        pass
    else:
        raise GuardError(f"Refusing to reuse output path: {output}")
    parent = _safe_directory(output.parent, "output parent")
    return output, parent


def _safe_directory(path: Path, context: str) -> Path:
    value = Path(os.path.abspath(os.path.expanduser(os.fspath(path))))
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
            raise GuardError(f"Refusing symlinked {context}: {cursor}")
        if not stat.S_ISDIR(metadata.st_mode):
            raise GuardError(f"Expected directory for {context}: {cursor}")
        if cursor == cursor.parent:
            break
        cursor = cursor.parent
    for candidate in reversed(missing):
        candidate.mkdir()
        metadata = candidate.lstat()
        if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISDIR(metadata.st_mode):
            raise GuardError(f"Could not create regular {context}: {candidate}")
    return value


def _regular_output_or_create(path: Path) -> Path:
    try:
        metadata = path.lstat()
    except FileNotFoundError:
        return prepare_output_dir(path)
    if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISDIR(metadata.st_mode):
        raise GuardError(f"Child produced an unsafe output directory: {path}")
    return path


def _open_regular_lock(path: Path) -> Any:
    lock_flags = os.O_RDWR | os.O_CREAT
    if hasattr(os, "O_CLOEXEC"):
        lock_flags |= os.O_CLOEXEC
    if hasattr(os, "O_NOFOLLOW"):
        lock_flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(path, lock_flags, 0o600)
    except OSError as error:
        raise GuardError(f"Could not open a regular inference lock: {path}") from error
    metadata = os.fstat(descriptor)
    if not stat.S_ISREG(metadata.st_mode):
        os.close(descriptor)
        raise GuardError(f"Inference lock is not a regular file: {path}")
    return os.fdopen(descriptor, "a+", encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-kind", choices=sorted(VALIDATORS), required=True)
    parser.add_argument("--environment-root", type=Path, required=True)
    parser.add_argument("--max-seconds", type=int, default=DEFAULT_MAX_SECONDS)
    parser.add_argument("--poll-seconds", type=float, default=DEFAULT_POLL_SECONDS)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        parser.error("The Hy3D-MLX guard requires native arm64 macOS")
    if args.max_seconds < 60:
        parser.error("--max-seconds must be at least 60")
    if not math.isfinite(args.poll_seconds) or not 0.25 <= args.poll_seconds <= 10:
        parser.error("--poll-seconds must be between 0.25 and 10")
    if args.command[:1] == ["--"]:
        args.command.pop(0)
    if not args.command:
        parser.error("A child command is required after --")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    output_dir, parent = _fresh_output_parent(args.output_dir)
    temporary_log = parent / f".{output_dir.name}.run.log"
    try:
        temporary_log.lstat()
    except FileNotFoundError:
        pass
    else:
        raise GuardError(f"Refusing pre-existing temporary log: {temporary_log}")

    environment_root = _safe_directory(args.environment_root, "environment root")
    lock_path = environment_root / ".hy3d-mlx-inference.lock"
    child_environment = os.environ.copy()
    child_environment.pop("PYTORCH_MPS_HIGH_WATERMARK_RATIO", None)
    child_environment.pop("PYTORCH_MPS_LOW_WATERMARK_RATIO", None)
    child_environment.update(
        {
            "PYTHONDONTWRITEBYTECODE": "1",
            "HF_HOME": str(environment_root / "huggingface"),
            "XDG_CACHE_HOME": str(environment_root / "xdg-cache"),
            "UV_CACHE_DIR": str(environment_root / "uv-cache"),
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
        }
    )

    started_at = utc_now()
    started = time.monotonic()
    baseline = memory_snapshot()
    enforce_limits(baseline, baseline, stage="Hy3D-MLX guard preflight")
    minimum_free = baseline["memoryPressure"]["freePercent"]
    baseline_swap = baseline["swap"]["usedBytes"]
    maximum_swap_growth = 0
    maximum_child_rss = 0
    last_snapshot = baseline
    last_phase: str | None = None
    inference_started: float | None = None
    termination_reason: str | None = None
    supervisor_traceback: str | None = None
    child_return_code: int | None = None
    process: subprocess.Popen[Any] | None = None

    with _open_regular_lock(lock_path) as lock_stream:
        try:
            fcntl.flock(lock_stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise GuardError(f"Another MLX task holds the lock: {lock_path}") from error
        try:
            with temporary_log.open("x", encoding="utf-8") as log_stream:
                process = subprocess.Popen(
                    args.command,
                    stdout=log_stream,
                    stderr=subprocess.STDOUT,
                    env=child_environment,
                    text=True,
                    start_new_session=True,
                )
                next_report = time.monotonic() + 30
                manifest_path = output_dir / "manifest.json"
                while process.poll() is None:
                    time.sleep(args.poll_seconds)
                    last_snapshot = memory_snapshot(process.pid)
                    free = last_snapshot["memoryPressure"].get("freePercent")
                    if isinstance(free, int):
                        minimum_free = min(minimum_free, free)
                    swap = last_snapshot["swap"].get("usedBytes")
                    if isinstance(swap, int):
                        maximum_swap_growth = max(maximum_swap_growth, swap - baseline_swap)
                    child_rss = last_snapshot.get("childTreeRssBytes")
                    if isinstance(child_rss, int):
                        maximum_child_rss = max(maximum_child_rss, child_rss)
                    try:
                        enforce_limits(baseline, last_snapshot, stage="Hy3D-MLX guard monitor")
                    except GuardError as error:
                        termination_reason = str(error)
                        _stop_process_group(process)
                        break
                    phase = _manifest_value(manifest_path, "activePhase")
                    if isinstance(phase, str):
                        last_phase = phase
                    observed_start = _manifest_value(manifest_path, "inferenceStartUnixSeconds")
                    if isinstance(observed_start, (int, float)) and observed_start > 0:
                        inference_started = float(observed_start)
                    if time.monotonic() - started > args.max_seconds:
                        termination_reason = (
                            f"Hy3D-MLX process exceeded the {args.max_seconds}-second hard deadline"
                        )
                        _stop_process_group(process)
                        break
                    if time.monotonic() >= next_report:
                        print(
                            f"guard: phase={last_phase or 'preflight'} "
                            f"free={free}% swapGrowth={maximum_swap_growth}B",
                            flush=True,
                        )
                        next_report = time.monotonic() + 30
                child_return_code = process.wait()
        except BaseException as error:
            if process is not None:
                _stop_process_group(process)
                child_return_code = process.returncode
            if termination_reason is None:
                termination_reason = f"{type(error).__name__}: {error}"
            supervisor_traceback = traceback.format_exc()

    output_dir = _regular_output_or_create(output_dir)
    final_log = output_dir / "run.log"
    require_new_file_path(final_log, label="run log")
    temporary_log.replace(final_log)
    failure_reason = termination_reason
    if failure_reason is None and child_return_code != 0:
        failure_reason = f"Child exited with status {child_return_code}"
    if failure_reason is not None:
        _finalize_interrupted_manifest(output_dir / "manifest.json", failure_reason)
        validation: dict[str, Any] = {
            "status": "not-run",
            "reason": "child process did not exit successfully",
        }
    else:
        try:
            validation_evidence = validate_run(output_dir, args.expected_kind)
        except Exception as error:
            failure_reason = f"Child manifest validation failed: {error}"
            validation = {"status": "failed", "reason": str(error)}
        else:
            validation = {"status": "passed", **validation_evidence}

    guard_payload = {
        "schemaVersion": 2,
        "kind": GUARD_KIND,
        "status": "complete" if failure_reason is None else "failed",
        "startedAt": started_at,
        "completedAt": utc_now(),
        "elapsedSeconds": time.monotonic() - started,
        "expectedChildKind": args.expected_kind,
        "childReturnCode": child_return_code,
        "terminationReason": failure_reason,
        "childManifestValidation": validation,
        "supervisorTraceback": supervisor_traceback,
        "limits": {
            "minimumFreeMemoryPercent": MINIMUM_FREE_MEMORY_PERCENT,
            "maximumSwapGrowthBytes": MAXIMUM_SWAP_GROWTH_BYTES,
            "maximumSeconds": args.max_seconds,
            "deadlineScope": "entire-child-process",
            "mpsWatermarkOverridesRemoved": True,
        },
        "observed": {
            "baseline": baseline,
            "last": last_snapshot,
            "minimumFreeMemoryPercent": minimum_free,
            "maximumSwapGrowthBytes": maximum_swap_growth,
            "maximumChildTreeRssBytes": maximum_child_rss,
            "inferenceStartUnixSeconds": inference_started,
            "lastPhase": last_phase,
        },
        "paths": {"lock": str(lock_path), "log": str(final_log)},
        "tools": {
            "guard": regular_file_record(
                Path(__file__).resolve().parents[1], "pipeline/guard.py"
            ),
            "validator": regular_file_record(
                Path(__file__).resolve().parents[1], "pipeline/validate.py"
            ),
        },
    }
    guard_path = output_dir / "guard.json"
    require_new_file_path(guard_path, label="guard record")
    write_json_atomic(guard_path, guard_payload)
    print(guard_path)
    if guard_payload["status"] != "complete":
        raise SystemExit(child_return_code if isinstance(child_return_code, int) and child_return_code > 0 else 70)


if __name__ == "__main__":
    main()


__all__ = [
    "DEFAULT_MAX_SECONDS",
    "GUARD_KIND",
    "GuardError",
    "MAXIMUM_SWAP_GROWTH_BYTES",
    "MINIMUM_FREE_MEMORY_PERCENT",
    "enforce_limits",
    "main",
    "memory_snapshot",
]

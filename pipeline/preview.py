# Tencent Hunyuan 3D 2.0 is licensed under the Tencent Hunyuan 3D 2.0
# Community License Agreement, Copyright (C) 2025 Tencent. All Rights Reserved.
#
# MODIFIED FILE NOTICE: this file is new file-only preview publication code for
# an MLX translation of the official Tencent Hunyuan3D-2 inference pipeline.

"""Render and provenance-bind a file-only four-view mesh preview."""

from __future__ import annotations

import argparse
import json
import math
import os
import stat
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from hy3d_mlx.pipeline.provenance import (
    load_json,
    regular_file_record,
    sha256_file,
    utc_now,
)
from hy3d_mlx.pipeline.validate import (
    AXIS_CONTRACT,
    MESH_KIND,
    PREVIEW_KIND,
    SCHEMA_VERSION,
    ValidationError,
    validate_guarded_run,
)


PREVIEW_STATUS = "rendered-axis-and-likeness-pending"
HORIZONTAL_AXIS = 0
UP_AXIS = 1
DEPTH_AXIS = 2


@dataclass(frozen=True)
class View:
    label: str
    horizontal: tuple[float, float]
    depth: tuple[float, float]


VIEWS = (
    View("front", (1.0, 0.0), (0.0, 1.0)),
    View(
        "three-quarter",
        (math.sqrt(0.5), -math.sqrt(0.5)),
        (math.sqrt(0.5), math.sqrt(0.5)),
    ),
    View("left", (0.0, -1.0), (1.0, 0.0)),
    View("back", (-1.0, 0.0), (0.0, -1.0)),
)


def _absolute(path: Path) -> Path:
    return Path(os.path.abspath(os.path.expanduser(os.fspath(path))))


def _regular_directory(path: Path, context: str) -> Path:
    value = _absolute(path)
    metadata = value.lstat()
    if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISDIR(metadata.st_mode):
        raise ValidationError(f"Expected regular directory for {context}: {value}")
    return value


def _require_new_path(path: Path, context: str) -> None:
    try:
        path.lstat()
    except FileNotFoundError:
        return
    raise ValidationError(f"Refusing to overwrite {context}: {path}")


def _publish_new_file(temporary: Path, destination: Path, context: str) -> None:
    try:
        os.link(temporary, destination)
    except FileExistsError as error:
        raise ValidationError(f"Refusing to overwrite {context}: {destination}") from error
    temporary.unlink()


def _write_json_new(path: Path, payload: dict[str, Any]) -> None:
    encoded = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    descriptor, name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        text=True,
    )
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        _publish_new_file(temporary, path, "preview provenance")
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def load_mesh(path: Path) -> Any:
    import trimesh

    loaded = trimesh.load(path, force="scene", process=False)
    if isinstance(loaded, trimesh.Scene):
        if not loaded.geometry:
            raise ValidationError(f"Mesh scene has no geometry: {path}")
        mesh = loaded.to_geometry() if hasattr(loaded, "to_geometry") else loaded.dump(concatenate=True)
    elif isinstance(loaded, trimesh.Trimesh):
        mesh = loaded
    else:
        raise ValidationError(f"Unsupported mesh payload: {type(loaded)}")
    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise ValidationError(f"Mesh has no renderable triangles: {path}")
    return mesh


def transformed_vertices(centered: np.ndarray, view: View) -> np.ndarray:
    horizontal = centered[:, HORIZONTAL_AXIS]
    depth = centered[:, DEPTH_AXIS]
    return np.column_stack(
        (
            view.horizontal[0] * horizontal + view.horizontal[1] * depth,
            centered[:, UP_AXIS],
            view.depth[0] * horizontal + view.depth[1] * depth,
        )
    )


def render_view(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    cell_size: int,
    scale: float,
) -> Image.Image:
    margin_top = 46
    drawable_height = cell_size - margin_top - 22
    projected = np.empty((len(vertices), 2), dtype=np.float64)
    projected[:, 0] = vertices[:, 0] * scale + cell_size / 2
    projected[:, 1] = drawable_height / 2 + margin_top - vertices[:, 1] * scale

    triangles = vertices[faces]
    order = np.argsort(triangles[:, :, 2].mean(axis=1))
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    lengths[lengths == 0] = 1.0
    normals /= lengths[:, None]
    normals[normals[:, 2] < 0] *= -1
    light = np.array((-0.35, 0.65, 0.68), dtype=np.float64)
    light /= np.linalg.norm(light)
    lighting = np.clip(normals @ light, -0.25, 1.0)
    lighting = 0.45 + 0.45 * ((lighting + 0.25) / 1.25)

    image = Image.new("RGB", (cell_size, cell_size), (29, 32, 38))
    draw = ImageDraw.Draw(image)
    for index in order:
        points = projected[faces[index]]
        if not np.isfinite(points).all():
            continue
        shade = int(round(255 * lighting[index]))
        color = (
            max(0, min(255, shade)),
            max(0, min(255, shade - 8)),
            max(0, min(255, shade - 20)),
        )
        draw.polygon(
            [(float(point[0]), float(point[1])) for point in points],
            fill=color,
        )
    return image


def _preview_record(
    root: Path,
    *,
    mesh_evidence: dict[str, Any],
    summary: dict[str, Any],
    size: int,
) -> dict[str, Any]:
    package_root = Path(__file__).resolve().parents[1]
    return {
        "schemaVersion": SCHEMA_VERSION,
        "kind": PREVIEW_KIND,
        "status": PREVIEW_STATUS,
        "createdAt": utc_now(),
        "meshRun": {
            "kind": MESH_KIND,
            "manifest": mesh_evidence["manifest"],
            "guard": mesh_evidence["guard"]["record"],
        },
        "mesh": regular_file_record(root, "mesh.glb"),
        "preview": regular_file_record(root, "preview.png"),
        "renderer": regular_file_record(package_root, "pipeline/preview.py"),
        "size": [size, size],
        "axes": {
            "contract": dict(AXIS_CONTRACT),
            "mapping": {
                "horizontalAxisIndex": HORIZONTAL_AXIS,
                "upAxisIndex": UP_AXIS,
                "depthAxisIndex": DEPTH_AXIS,
            },
            "axisReviewStatus": "pending",
        },
        "likenessReviewStatus": "pending",
        "renderSummary": summary,
    }


def validate_preview_record(root_path: Path) -> dict[str, Any]:
    root = _regular_directory(root_path, "preview root")
    mesh_evidence = validate_guarded_run(root, MESH_KIND)
    record_file = regular_file_record(root, "preview.json")
    record = load_json(root / "preview.json")
    if record.get("schemaVersion") != SCHEMA_VERSION:
        raise ValidationError("Preview schemaVersion is not 2")
    if record.get("kind") != PREVIEW_KIND or record.get("status") != PREVIEW_STATUS:
        raise ValidationError("Preview kind or status changed")
    if record.get("mesh") != regular_file_record(root, "mesh.glb"):
        raise ValidationError("Preview mesh binding changed")
    preview_file = regular_file_record(root, "preview.png")
    if record.get("preview") != preview_file:
        raise ValidationError("Preview PNG binding changed")
    package_root = Path(__file__).resolve().parents[1]
    if record.get("renderer") != regular_file_record(package_root, "pipeline/preview.py"):
        raise ValidationError("Preview renderer binding changed")
    size = record.get("size")
    if (
        not isinstance(size, list)
        or len(size) != 2
        or size[0] != size[1]
        or not isinstance(size[0], int)
        or isinstance(size[0], bool)
        or size[0] < 512
        or size[0] % 2
    ):
        raise ValidationError("Preview size record is invalid")
    with Image.open(root / "preview.png") as image:
        if image.format != "PNG" or image.size != tuple(size):
            raise ValidationError("Physical preview PNG does not match its record")
    expected_axes = {
        "contract": dict(AXIS_CONTRACT),
        "mapping": {
            "horizontalAxisIndex": HORIZONTAL_AXIS,
            "upAxisIndex": UP_AXIS,
            "depthAxisIndex": DEPTH_AXIS,
        },
        "axisReviewStatus": "pending",
    }
    axes = record.get("axes")
    if axes != expected_axes:
        raise ValidationError("Preview axis contract or review state changed")
    if record.get("likenessReviewStatus") != "pending":
        raise ValidationError("Preview likeness status changed")
    expected_mesh_run = {
        "kind": MESH_KIND,
        "manifest": mesh_evidence["manifest"],
        "guard": mesh_evidence["guard"]["record"],
    }
    if record.get("meshRun") != expected_mesh_run:
        raise ValidationError("Preview mesh-run provenance changed")
    mesh_manifest = load_json(root / "manifest.json")
    mesh_output = mesh_manifest.get("outputs", {}).get("mesh")
    if not isinstance(mesh_output, dict):
        raise ValidationError("Mesh manifest has no physical output summary")
    expected_summary = {
        "size": size,
        "vertexCount": mesh_output.get("vertices"),
        "faceCount": mesh_output.get("faces"),
        "bounds": {
            "minimum": mesh_output.get("boundsMinimum"),
            "maximum": mesh_output.get("boundsMaximum"),
            "extents": mesh_output.get("extents"),
        },
        "coordinateAxes": {
            "horizontal": HORIZONTAL_AXIS,
            "up": UP_AXIS,
            "depth": DEPTH_AXIS,
        },
        "views": [view.label for view in VIEWS],
    }
    if record.get("renderSummary") != expected_summary:
        raise ValidationError("Preview render summary changed")
    return {
        "kind": PREVIEW_KIND,
        "status": PREVIEW_STATUS,
        "record": record_file,
        "preview": preview_file,
        "size": size,
        "axes": axes,
        "renderSummary": record.get("renderSummary"),
    }


def render_contact_sheet(root_path: Path, *, size: int = 1024) -> dict[str, Any]:
    if size < 512 or size % 2:
        raise ValidationError("Preview size must be an even integer of at least 512")
    root = _regular_directory(root_path, "mesh run")
    mesh_evidence = validate_guarded_run(root, MESH_KIND)
    output_path = root / "preview.png"
    record_path = root / "preview.json"
    _require_new_path(output_path, "preview PNG")
    _require_new_path(record_path, "preview provenance")

    mesh = load_mesh(root / "mesh.glb")
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if not np.isfinite(vertices).all():
        raise ValidationError("Mesh vertices contain NaN or Inf")
    center = (vertices.min(axis=0) + vertices.max(axis=0)) / 2
    centered = vertices - center
    horizontal_extent = max(
        np.ptp(centered[:, HORIZONTAL_AXIS]),
        np.ptp(centered[:, DEPTH_AXIS]),
    )
    vertical_extent = np.ptp(centered[:, UP_AXIS])
    if horizontal_extent <= 0 or vertical_extent <= 0:
        raise ValidationError("Mesh has degenerate bounds")
    cell_size = size // 2
    scale = min(
        (cell_size * 0.80) / horizontal_extent,
        (cell_size * 0.74) / vertical_extent,
    )
    sheet = Image.new("RGB", (size, size), (18, 20, 24))
    positions = ((0, 0), (cell_size, 0), (0, cell_size), (cell_size, cell_size))
    for view, position in zip(VIEWS, positions, strict=True):
        rendered = render_view(
            transformed_vertices(centered, view),
            faces,
            cell_size=cell_size,
            scale=scale,
        )
        ImageDraw.Draw(rendered).text((18, 16), view.label, fill=(240, 240, 240))
        sheet.paste(rendered, position)
    extents = np.ptp(vertices, axis=0)
    summary = {
        "size": [size, size],
        "vertexCount": int(len(vertices)),
        "faceCount": int(len(faces)),
        "bounds": {
            "minimum": [float(value) for value in vertices.min(axis=0)],
            "maximum": [float(value) for value in vertices.max(axis=0)],
            "extents": [float(value) for value in extents],
        },
        "coordinateAxes": {
            "horizontal": HORIZONTAL_AXIS,
            "up": UP_AXIS,
            "depth": DEPTH_AXIS,
        },
        "views": [view.label for view in VIEWS],
    }

    descriptor, temporary_name = tempfile.mkstemp(
        dir=root,
        prefix=".preview.png.",
        suffix=".tmp",
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    preview_published = False
    record_published = False
    try:
        sheet.save(temporary, format="PNG", optimize=True)
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        _publish_new_file(temporary, output_path, "preview PNG")
        preview_published = True
        _write_json_new(
            record_path,
            _preview_record(
                root,
                mesh_evidence=mesh_evidence,
                summary=summary,
                size=size,
            ),
        )
        record_published = True
        return validate_preview_record(root)
    except BaseException:
        temporary.unlink(missing_ok=True)
        if record_published:
            record_path.unlink(missing_ok=True)
        if preview_published:
            output_path.unlink(missing_ok=True)
        raise


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh-run-dir", type=Path, required=True)
    parser.add_argument("--size", type=int, default=1024)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    evidence = render_contact_sheet(args.mesh_run_dir, size=args.size)
    print(_absolute(args.mesh_run_dir) / evidence["record"]["path"])


if __name__ == "__main__":
    main()


__all__ = [
    "PREVIEW_STATUS",
    "VIEWS",
    "load_mesh",
    "main",
    "render_contact_sheet",
    "render_view",
    "transformed_vertices",
    "validate_preview_record",
]

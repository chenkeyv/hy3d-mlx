# Hy3D-MLX

Hy3D-MLX is an unofficial exact-FP16 MLX/Metal geometry runtime for Tencent
Hunyuan3D-2mv on Apple Silicon. It implements Tencent's pinned Hunyuan3D-2
geometry path and exact Hunyuan3D-2mv Turbo checkpoints. The runtime is
translated from the official Tencent source at revision
`f8db63096c8282cb27354314d896feba5ba6ff8a`; it has no third-party MLX
implementation dependency.

## Current status

The standalone code, provenance boundaries, schema-v2 guards, and GPU-free
tests are implemented. A fresh official PyTorch-vs-MLX conditioner parity run
and a fresh-label latent/mesh run are still required before this backend has a
runtime-validated release.

The v0.1 scope is intentionally narrow:

- native arm64 macOS and MLX Metal;
- exact FP16 weights and activations only;
- front, left, and back multiview conditioning;
- five-step Turbo latent generation with guidance `5.0`;
- phase-isolated conditioner and DiT processes;
- separate Turbo ShapeVAE decode and vanilla dense R380 geometry query;
- file-only previews and fail-closed artifact provenance;
- geometry only, with no material, color, texture, or likeness claim.

There is no 4-bit or 8-bit execution path. FlashVDM sparse/top-k execution is
also outside the initial scope; the mesh path uses the official dense vanilla
ShapeVAE behavior.

## Setup

Requirements are an Apple-Silicon Mac, macOS, `git`, and `uv`. Bootstrap the
isolated MLX environment and clean pinned Tencent checkout:

```sh
./bootstrap_macos.sh
```

The default paths are:

```text
.runtime/environment/venv/bin/python
.runtime/upstream/Hunyuan3D-2
```

Override their common root with `HY3D_MLX_RUNTIME_ROOT` before running the
bootstrap script. The bootstrap refuses the wrong architecture, a changed
upstream revision, or a dirty upstream checkout.

## Exact checkpoints

The download command fetches only the two pinned geometry components and
verifies their exact byte counts and SHA-256 digests. Model weights remain
outside the source tree.

```sh
PY=.runtime/environment/venv/bin/python

"$PY" -m hy3d_mlx.pipeline.models \
  --model-root .runtime/models \
  --manifest .runtime/models/turbo-models.json
```

Use `--offline` to re-verify an already populated Hugging Face cache without
network access. Access to gated weights, if required by the model owner, must
be configured through the normal Hugging Face credentials mechanism.

## Inputs

Prepare one directory containing regular, non-symlinked PNG files named:

```text
front.png
left.png
back.png
```

RGB and RGBA inputs are accepted. Each run records the byte size, SHA-256,
mode, dimensions, and alpha summary. A project-specific validation report and
input lock may additionally be supplied with `--validation-report` and
`--input-lock`; the lock requires the report.

All image and preview handling is file-based. The tools never open a viewer or
send an image anywhere.

## Fresh conditioner parity

Parity is a maintainer gate, not a normal inference dependency. It needs a
separate Python 3.10 official-oracle environment containing PyTorch `2.5.1`,
Transformers `4.48.3`, and the pinned official repository's geometry
dependencies. The MLX environment does not install or import PyTorch.

Keep parity output outside the later seed-output root, choose a fresh label,
and supervise it with the host guard:

```sh
PY=.runtime/environment/venv/bin/python
OFFICIAL_PY=/absolute/path/to/official-oracle/bin/python
OFFICIAL_REPO="$PWD/.runtime/upstream/Hunyuan3D-2"
MODEL_MANIFEST="$PWD/.runtime/models/turbo-models.json"
INPUT_DIR=/absolute/path/to/multiview-inputs
PARITY_DIR=/absolute/path/to/parity-outputs/official-parity-v1

"$PY" -m hy3d_mlx.pipeline.guard \
  --output-dir "$PARITY_DIR" \
  --expected-kind hy3d-mlx-official-pytorch-vs-mlx-multiview-conditioner-parity \
  --environment-root "$PWD/.runtime/environment" \
  --max-seconds 3600 -- \
  "$PY" -m hy3d_mlx.pipeline.parity \
    --input-dir "$INPUT_DIR" \
    --output-dir "$PARITY_DIR" \
    --model-manifest "$MODEL_MANIFEST" \
    --official-upstream-repo-dir "$OFFICIAL_REPO" \
    --official-python "$OFFICIAL_PY" \
    --environment-root "$PWD/.runtime/environment" \
    --max-seconds 3600
```

The fixed gate requires cosine similarity at least `0.9999`, RMSE at most
`0.01`, p99.99 absolute error at most `0.25`, and at most `1e-5` of elements
above absolute error `0.5`. It is a numerical-equivalence claim, never a
bit-identical claim.

## One guarded geometry run

The wrapper requires an already passed schema-v2 parity run for the exact same
input tensors. A run label is mandatory and every output path must be new.

```sh
OUTPUT_ROOT=/absolute/path/to/hy3d-mlx-runs

"$PY" -m hy3d_mlx.pipeline.run \
  --input-dir "$INPUT_DIR" \
  --model-manifest "$MODEL_MANIFEST" \
  --official-upstream-repo-dir "$OFFICIAL_REPO" \
  --environment-root "$PWD/.runtime/environment" \
  --parity-run-dir "$PARITY_DIR" \
  --output-root "$OUTPUT_ROOT" \
  --run-label v1 \
  --seed 12345 \
  --octree-resolution 380
```

This runs exactly five steps at guidance `5.0`, applies the 10% free-memory and
2 GiB swap-growth gates, decodes the dense R380 mesh, writes a `1024 x 1024`
four-view PNG preview, and publishes a fully rebound `run-manifest.json`.
Neither the preview nor the manifest claims visual likeness. Review remains a
separate human acceptance step.

## Provenance and source map

Every successful manifest binds:

- the clean pinned Tencent checkout and all translated official source files;
- Transformers `4.48.3` DINOv2 reference hashes;
- exact model revisions and physical checkpoint digests;
- the complete local backend, runners, guards, validator, preview publisher,
  wrapper, bootstrap, dependency metadata, and lockfile;
- environment freeze, inputs, stage outputs, and physical tensor/mesh checks.

See [SOURCE_MAP.md](SOURCE_MAP.md) and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the detailed origin
boundary.

## License and publication

This project is source-available, not OSI open source. The Tencent Hunyuan 3D
2.0 Community License Agreement excludes the European Union, United Kingdom,
and South Korea from its grant and distribution permission, contains use
restrictions, and has an additional commercial threshold. Read the complete
[LICENSE](LICENSE) before use or redistribution. Tencent's required
[distribution notice](NOTICE-MLX.txt) accompanies the unchanged upstream
[NOTICE](NOTICE). The Transformers-derived DINOv2 and official scheduler
lineages include their Apache-2.0 license text.

An unrestricted public GitHub repository is not treated here as a
license-compliant release: GitHub does not enforce the license's territorial
exclusions, and the provider-disclosure requirement must be completed with the
actual publishing entity. Obtain appropriate legal review or Tencent
permission before public worldwide distribution.

Do not publish model weights, input images, generated meshes, previews, local
environment directories, or run manifests in the source repository.

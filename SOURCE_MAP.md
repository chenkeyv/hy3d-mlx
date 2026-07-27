# Hy3D-MLX upstream source map

Hy3D-MLX is an unofficial MLX/Metal translation of the Hunyuan3D-2 geometry
path. It is based on the following immutable source inputs:

- Tencent Hunyuan3D-2 repository revision
  `f8db63096c8282cb27354314d896feba5ba6ff8a`;
- Hugging Face Transformers `4.48.3` for the DINOv2 implementation used by
  Tencent's conditioner;
- Hunyuan3D-2mv Turbo checkpoint revision
  `3a761b539b29fe4ff64714813aa9560fd66f5de0`;
- Hunyuan3D-2 Turbo VAE checkpoint revision
  `9cd649ba6913f7a852e3286bad86bfa9a2d83dcf`.

The checkpoints are runtime inputs and are not redistributed in this source
tree.

## Implementation mapping

| Local file | Primary upstream behavior |
| --- | --- |
| `backend/layers.py` | Tencent `hy3dgen/shapegen/models/denoisers/hunyuan3ddit.py` and `models/autoencoders/attention_blocks.py`; Transformers `models/dinov2/modeling_dinov2.py` |
| `backend/dit.py` | Tencent `hy3dgen/shapegen/models/denoisers/hunyuan3ddit.py` |
| `backend/dinov2.py` | Tencent `hy3dgen/shapegen/models/conditioner.py`; Transformers `models/dinov2/modeling_dinov2.py` |
| `backend/preprocess.py` | Tencent `hy3dgen/shapegen/preprocessors.py` and the resize/normalization contract in `models/conditioner.py` |
| `backend/scheduler.py` | Tencent `hy3dgen/shapegen/schedulers.py` and `hy3dgen/shapegen/pipelines.py` |
| `backend/shape_vae.py` | Tencent `models/autoencoders/model.py`, `attention_blocks.py`, and the dense path in `volume_decoders.py` |
| `backend/weights.py` | Tencent checkpoint configuration and SafeTensors parameter names for the pinned DiT, conditioner, and Turbo VAE |
| `pipeline/latent.py` | Tencent multiview conditioning, normalized Turbo timesteps, classifier-free guidance, and Euler scheduling in `hy3dgen/shapegen/pipelines.py` |
| `pipeline/mesh.py` | Tencent latent scaling, ShapeVAE decode, dense volume query, and surface-extraction behavior |
| `pipeline/models.py` | Exact pinned Hugging Face checkpoint staging and SHA-256 verification |
| `pipeline/parity.py` | Fresh-label comparison against the pinned official PyTorch conditioner |
| `pipeline/provenance.py` | Pinned official-source, checkpoint, environment, and local-implementation bindings |
| `pipeline/guard.py`, `validate.py`, `preview.py`, `run.py` | New safety, artifact-validation, file-only preview, and orchestration code |

Every translated source file carries a prominent modification notice and its
more precise file-level source list. The DINOv2 translation and the
Apache-derived scheduler lineage are covered by the Apache-2.0 text in
`LICENSES/TRANSFORMERS-APACHE-2.0.txt`; Tencent-derived portions remain
subject to the Tencent Hunyuan 3D 2.0 Community License Agreement in
`LICENSE`.

## Deliberate scope differences

- Inference only; training modules are omitted.
- Exact FP16 execution only; no runtime 4-bit or 8-bit quantization.
- Geometry only; no texture or material pipeline.
- Vanilla dense volume query only. FlashVDM sparse/top-k execution is not
  claimed or implemented in the initial release.
- The official PyTorch implementation remains the parity oracle, but is not a
  runtime dependency of the MLX inference path.

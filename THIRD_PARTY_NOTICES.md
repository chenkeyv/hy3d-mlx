# Third-party notices

Hy3D-MLX is an unofficial adaptation of the pinned Tencent Hunyuan3D-2
source. It does not contain or redistribute model weights.

## Tencent Hunyuan3D-2

The Hunyuan-specific architecture, multiview conditioning, preprocessing,
scheduler, and ShapeVAE behavior are adapted from
`Tencent-Hunyuan/Hunyuan3D-2` at revision
`f8db63096c8282cb27354314d896feba5ba6ff8a` and remain subject to the
Tencent Hunyuan 3D 2.0 Community License Agreement. See `LICENSE` and
`NOTICE` in this directory.

## Hugging Face Transformers and DINOv2

Tencent's official conditioner delegates its DINOv2 body to Hugging Face
Transformers. The local MLX DINOv2 implementation follows the behavior of
Transformers 4.48.3 and the DINOv2 architecture published by Meta AI.
Transformers is licensed under Apache License 2.0; the complete license text
is in `LICENSES/TRANSFORMERS-APACHE-2.0.txt`.

## Diffusers scheduler lineage

Tencent's official scheduler retains Apache-2.0 work credited to Stability AI,
Katherine Crowson, and the Hugging Face Team. The MLX scheduler translation
preserves those notices in `backend/scheduler.py`; the same complete
Apache-2.0 text is supplied in `LICENSES/TRANSFORMERS-APACHE-2.0.txt`.

## Apple MLX

The runtime uses Apple MLX and MLX Metal as external dependencies. They are
not redistributed here and retain their upstream licenses.

## Runtime boundary

The MLX runtime in this repository is translated from the pinned official
Tencent and Transformers sources described above.

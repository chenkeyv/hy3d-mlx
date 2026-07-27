from __future__ import annotations

import importlib.util
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_PARENT = PACKAGE_ROOT.parent
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

from hy3d_mlx.backend.scheduler import consistency_sigmas


def _mlx_runtime_is_usable() -> bool:
    """Probe MLX in a child so collection stays clean on headless macOS."""

    if importlib.util.find_spec("mlx") is None:
        return False
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import mlx.core as mx; import mlx.nn; "
                "value = mx.array([0.0]); mx.eval(value)"
            ),
        ],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=15,
    )
    return probe.returncode == 0


MLX_AVAILABLE = _mlx_runtime_is_usable()
MLX_SKIP_REASON = "MLX is unavailable or no usable MLX device is exposed"

if MLX_AVAILABLE:
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    from hy3d_mlx.backend.dinov2 import Dinov2Model
    from hy3d_mlx.backend.dit import Hunyuan3DDiT, RMSNorm
    from hy3d_mlx.backend.layers import LayerNorm, sdpa
    from hy3d_mlx.backend.scheduler import euler_step
    from hy3d_mlx.backend.shape_vae import ShapeVAE
    from hy3d_mlx.backend.weights import assign_strict


class SchedulerArithmeticTests(unittest.TestCase):
    def test_canonical_five_step_schedule_matches_official_subset(self) -> None:
        sigmas, sigmas_full = consistency_sigmas(5)

        expected = np.asarray(
            [
                0.0,
                0.1991991997,
                0.3993993998,
                0.5995995998,
                0.7997997999,
            ],
            dtype=np.float32,
        )
        np.testing.assert_array_equal(sigmas, expected)
        np.testing.assert_array_equal(
            sigmas_full,
            np.concatenate([expected, np.ones(1, dtype=np.float32)]),
        )
        self.assertEqual(sigmas.dtype, np.float32)
        self.assertEqual(sigmas_full.dtype, np.float32)

    def test_schedule_rejects_invalid_dimensions(self) -> None:
        invalid_arguments = (
            {"num_inference_steps": 0},
            {"num_inference_steps": 1, "pcm_timesteps": 0},
            {
                "num_inference_steps": 1,
                "pcm_timesteps": 101,
                "num_train_timesteps": 100,
            },
        )
        for arguments in invalid_arguments:
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                consistency_sigmas(**arguments)


@unittest.skipUnless(MLX_AVAILABLE, MLX_SKIP_REASON)
class PrimitiveMathTests(unittest.TestCase):
    def test_layer_norm_matches_float32_reference_and_preserves_dtype(self) -> None:
        values = np.asarray(
            [[1.0, 2.0, 4.0, 8.0], [-3.0, 0.0, 3.0, 6.0]],
            dtype=np.float16,
        )
        weight = np.asarray([0.5, 1.0, 1.5, 2.0], dtype=np.float16)
        bias = np.asarray([-1.0, -0.5, 0.5, 1.0], dtype=np.float16)
        layer = LayerNorm(4, eps=1e-6, affine=True)
        layer.weight = mx.array(weight)
        layer.bias = mx.array(bias)

        output = layer(mx.array(values))
        mx.eval(output)

        reference = values.astype(np.float32)
        reference = (reference - reference.mean(axis=-1, keepdims=True)) / np.sqrt(
            reference.var(axis=-1, keepdims=True) + np.float32(1e-6)
        )
        reference = reference * weight.astype(np.float32) + bias.astype(np.float32)
        np.testing.assert_allclose(
            np.asarray(output),
            reference.astype(np.float16),
            rtol=0,
            atol=1e-3,
        )
        self.assertEqual(output.dtype, mx.float16)

    def test_rms_norm_matches_float32_reference_and_preserves_dtype(self) -> None:
        values = np.asarray(
            [[1.0, -2.0, 3.0, -4.0], [0.5, 1.5, -0.5, -1.5]],
            dtype=np.float16,
        )
        scale = np.asarray([1.0, 0.5, 2.0, 1.5], dtype=np.float16)
        layer = RMSNorm(4, eps=1e-6)
        layer.scale = mx.array(scale)

        output = layer(mx.array(values))
        mx.eval(output)

        reference = values.astype(np.float32)
        reference *= 1.0 / np.sqrt(
            np.mean(reference * reference, axis=-1, keepdims=True)
            + np.float32(1e-6)
        )
        reference = reference.astype(np.float16) * scale
        np.testing.assert_allclose(
            np.asarray(output),
            reference,
            rtol=0,
            atol=1e-3,
        )
        self.assertEqual(output.dtype, mx.float16)

    def test_scaled_dot_product_attention_averages_uniform_logits(self) -> None:
        query = mx.zeros((1, 1, 2, 2), dtype=mx.float16)
        key = mx.zeros((1, 1, 2, 2), dtype=mx.float16)
        value = mx.array(
            [[[[2.0, 4.0], [6.0, 8.0]]]],
            dtype=mx.float16,
        )

        output = sdpa(query, key, value)
        mx.eval(output)

        expected = np.asarray([[[[4.0, 6.0], [4.0, 6.0]]]], dtype=np.float16)
        np.testing.assert_array_equal(np.asarray(output), expected)
        self.assertEqual(output.dtype, mx.float16)

    def test_euler_step_accumulates_in_float32_and_returns_float16(self) -> None:
        sample = mx.array([[1.0, -2.0]], dtype=mx.float16)
        velocity = mx.array([[2.0, 4.0]], dtype=mx.float16)

        output = euler_step(sample, velocity, np.float32(0.25), np.float32(0.5))
        mx.eval(output)

        np.testing.assert_array_equal(
            np.asarray(output),
            np.asarray([[1.5, -1.0]], dtype=np.float16),
        )
        self.assertEqual(output.dtype, mx.float16)


@unittest.skipUnless(MLX_AVAILABLE, MLX_SKIP_REASON)
class SyntheticModelSmokeTests(unittest.TestCase):
    def test_tiny_dinov2_forward_has_expected_token_shape(self) -> None:
        model = Dinov2Model(
            hidden_size=4,
            num_heads=2,
            num_layers=1,
            intermediate_size=8,
            image_size=4,
            patch_size=2,
            num_channels=3,
            use_swiglu_ffn=False,
            layer_norm_eps=1e-6,
            layerscale_value=1.0,
            qkv_bias=True,
        )
        pixels = mx.zeros((1, 4, 4, 3), dtype=mx.float32)

        model_output = model(pixels)
        output = model_output.last_hidden_state
        mx.eval(output, model_output.pooler_output)

        self.assertEqual(output.shape, (1, 5, 4))
        self.assertEqual(model_output.pooler_output.shape, (1, 4))
        self.assertTrue(np.isfinite(np.asarray(output)).all())

    def test_tiny_dit_forward_has_expected_latent_shape(self) -> None:
        model = Hunyuan3DDiT(
            in_channels=2,
            context_in_dim=3,
            hidden_size=4,
            mlp_ratio=2.0,
            num_heads=2,
            depth=1,
            depth_single_blocks=1,
            axes_dim=(2,),
            guidance_embed=True,
        )
        latent = mx.zeros((1, 2, 2), dtype=mx.float32)
        condition = mx.zeros((1, 3, 3), dtype=mx.float32)
        timestep = mx.array([0.25], dtype=mx.float32)
        guidance = mx.array([5.0], dtype=mx.float32)

        output = model(
            latent,
            timestep,
            {"main": condition},
            guidance=guidance,
        )
        mx.eval(output)

        self.assertEqual(output.shape, latent.shape)
        self.assertTrue(np.isfinite(np.asarray(output)).all())

    def test_tiny_shape_vae_decodes_latents_and_queries_geometry(self) -> None:
        model = ShapeVAE(
            num_latents=2,
            embed_dim=2,
            width=4,
            heads=2,
            num_decoder_layers=1,
            num_freqs=1,
        )
        latent = mx.zeros((1, 2, 2), dtype=mx.float32)
        queries = mx.array(
            [[[0.0, 0.0, 0.0], [0.5, -0.5, 0.25]]],
            dtype=mx.float32,
        )

        decoded = model.decode(latent)
        logits = model.geo_decoder(queries=queries, latents=decoded)
        mx.eval(decoded, logits)

        self.assertEqual(decoded.shape, (1, 2, 4))
        self.assertEqual(logits.shape, (1, 2, 1))
        self.assertTrue(np.isfinite(np.asarray(logits)).all())

        grid, bbox_min, bbox_max, grid_size = model.query_grid(
            decoded,
            bounds=1.0,
            octree_resolution=2,
            num_chunks=5,
        )
        self.assertEqual(grid.shape, (3, 3, 3))
        self.assertEqual(grid_size, (3, 3, 3))
        np.testing.assert_array_equal(bbox_min, [-1.0, -1.0, -1.0])
        np.testing.assert_array_equal(bbox_max, [1.0, 1.0, 1.0])
        self.assertTrue(np.isfinite(grid).all())

    def test_tiny_shape_vae_rejects_wrong_latent_shape(self) -> None:
        model = ShapeVAE(
            num_latents=2,
            embed_dim=2,
            width=4,
            heads=2,
            num_decoder_layers=0,
            num_freqs=1,
        )
        with self.assertRaisesRegex(ValueError, "does not match"):
            model.decode(mx.zeros((1, 3, 2), dtype=mx.float32))


@unittest.skipUnless(MLX_AVAILABLE, MLX_SKIP_REASON)
class StrictAssignmentTests(unittest.TestCase):
    @staticmethod
    def _parameters(module: nn.Module) -> dict[str, mx.array]:
        return dict(tree_flatten(module.parameters()))

    def test_strict_assignment_rejects_missing_and_unexpected_names(self) -> None:
        module = nn.Linear(2, 3, bias=True)
        parameters = self._parameters(module)
        first_name = next(iter(parameters))
        invalid = {
            name: value
            for name, value in parameters.items()
            if name != first_name
        }
        invalid["unexpected"] = mx.zeros((1,), dtype=mx.float32)

        with self.assertRaisesRegex(KeyError, "missing=.*unexpected="):
            assign_strict(module, invalid, component="synthetic")

    def test_strict_assignment_rejects_shape_mismatch(self) -> None:
        module = nn.Linear(2, 3, bias=True)
        parameters = self._parameters(module)
        first_name = next(iter(parameters))
        expected_shape = parameters[first_name].shape
        wrong_shape = (expected_shape[0] + 1, *expected_shape[1:])
        invalid = dict(parameters)
        invalid[first_name] = mx.zeros(wrong_shape, dtype=mx.float32)

        with self.assertRaisesRegex(ValueError, "has shape .* expected"):
            assign_strict(module, invalid, component="synthetic")

    def test_strict_assignment_accepts_exact_parameter_tree(self) -> None:
        module = nn.Linear(2, 3, bias=True)
        parameters = self._parameters(module)

        assigned = assign_strict(module, parameters, component="synthetic")

        self.assertEqual(assigned, len(parameters))


if __name__ == "__main__":
    unittest.main()

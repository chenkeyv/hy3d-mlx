from __future__ import annotations

import io
import json
import math
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import numpy as np


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_PARENT = PACKAGE_ROOT.parent
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

from hy3d_mlx.pipeline import guard, parity, preview, run, validate
from hy3d_mlx.pipeline.latent import (
    DIT_STAGE_KIND,
    EXPECTED_LATENT_SHAPE,
    LATENT_RUN_KIND,
    tensor_summary,
)
from hy3d_mlx.pipeline.mesh import verify_latent_run
from hy3d_mlx.pipeline.provenance import ProvenanceError, regular_file_record


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _parity_metrics(**changes: float) -> dict[str, float]:
    values = {
        "cosineSimilarity": validate.CANONICAL_THRESHOLDS[
            "minimumCosineSimilarity"
        ],
        "maximumAbsoluteError": 0.5,
        "meanAbsoluteError": 0.001,
        "rootMeanSquaredError": validate.CANONICAL_THRESHOLDS[
            "maximumRootMeanSquaredError"
        ],
        "relativeRootMeanSquaredError": 0.001,
        "absoluteErrorPercentile99_99": validate.CANONICAL_THRESHOLDS[
            "maximumAbsoluteErrorPercentile99_99"
        ],
        "outlierAbsoluteErrorThreshold": validate.CANONICAL_THRESHOLDS[
            "outlierAbsoluteErrorThreshold"
        ],
        "fractionAboveOutlierThreshold": validate.CANONICAL_THRESHOLDS[
            "maximumOutlierFraction"
        ],
    }
    values.update(changes)
    return values


class Fp16ParityContractTests(unittest.TestCase):
    def test_identical_fp16_tensors_have_exact_identity_metrics(self) -> None:
        values = np.asarray([[1.0, -2.0, 4.0, 0.5]], dtype=np.float16)

        metrics = validate.compare_fp16(values, values.copy())

        self.assertEqual(metrics["cosineSimilarity"], 1.0)
        self.assertEqual(metrics["maximumAbsoluteError"], 0.0)
        self.assertEqual(metrics["meanAbsoluteError"], 0.0)
        self.assertEqual(metrics["rootMeanSquaredError"], 0.0)
        self.assertEqual(metrics["relativeRootMeanSquaredError"], 0.0)
        self.assertEqual(metrics["absoluteErrorPercentile99_99"], 0.0)
        self.assertEqual(metrics["outlierAbsoluteErrorThreshold"], 0.5)
        self.assertEqual(metrics["fractionAboveOutlierThreshold"], 0.0)
        self.assertTrue(validate.parity_passes(metrics))

    def test_comparison_reports_rmse_percentile_and_strict_outlier_fraction(self) -> None:
        reference = np.asarray([1.0, 2.0, 3.0, 4.0], dtype=np.float16)
        candidate = np.asarray([1.0, 2.0, 3.0, 5.0], dtype=np.float16)

        metrics = validate.compare_fp16(
            reference,
            candidate,
            outlier_threshold=1.0,
        )

        self.assertAlmostEqual(
            metrics["cosineSimilarity"],
            34.0 / math.sqrt(30.0 * 39.0),
        )
        self.assertEqual(metrics["maximumAbsoluteError"], 1.0)
        self.assertEqual(metrics["meanAbsoluteError"], 0.25)
        self.assertEqual(metrics["rootMeanSquaredError"], 0.5)
        self.assertAlmostEqual(
            metrics["absoluteErrorPercentile99_99"],
            float(np.quantile([0.0, 0.0, 0.0, 1.0], 0.9999, method="linear")),
        )
        self.assertEqual(metrics["outlierAbsoluteErrorThreshold"], 1.0)
        self.assertEqual(metrics["fractionAboveOutlierThreshold"], 0.0)

    def test_comparison_rejects_non_fp16_mismatched_and_nonfinite_inputs(self) -> None:
        valid = np.ones((2, 2), dtype=np.float16)
        invalid_pairs = (
            (valid.astype(np.float32), valid),
            (valid, np.ones((4,), dtype=np.float16)),
            (valid, np.asarray([[1.0, np.nan], [1.0, 1.0]], dtype=np.float16)),
        )
        for reference, candidate in invalid_pairs:
            with self.subTest(
                reference=(reference.shape, reference.dtype),
                candidate=(candidate.shape, candidate.dtype),
            ), self.assertRaises(validate.ValidationError):
                validate.compare_fp16(reference, candidate)

        with self.assertRaisesRegex(validate.ValidationError, "zero-norm"):
            validate.compare_fp16(
                np.zeros((2,), dtype=np.float16),
                np.ones((2,), dtype=np.float16),
            )

    def test_threshold_boundaries_are_inclusive_and_each_excess_fails(self) -> None:
        self.assertTrue(validate.parity_passes(_parity_metrics()))
        failures = {
            "cosine": {"cosineSimilarity": 0.9998},
            "rmse": {"rootMeanSquaredError": 0.0101},
            "percentile": {"absoluteErrorPercentile99_99": 0.2501},
            "threshold": {"outlierAbsoluteErrorThreshold": 0.5000001},
            "outliers": {"fractionAboveOutlierThreshold": 1.1e-5},
        }
        for name, changes in failures.items():
            with self.subTest(name=name):
                self.assertFalse(validate.parity_passes(_parity_metrics(**changes)))

    def test_threshold_evaluation_rejects_missing_and_nonfinite_metrics(self) -> None:
        missing = _parity_metrics()
        missing.pop("rootMeanSquaredError")
        with self.assertRaises(validate.ValidationError):
            validate.parity_passes(missing)

        for invalid in (math.nan, math.inf, -math.inf):
            with self.subTest(invalid=invalid), self.assertRaises(
                validate.ValidationError
            ):
                validate.parity_passes(
                    _parity_metrics(rootMeanSquaredError=invalid)
                )

    def test_negative_error_metrics_cannot_satisfy_parity(self) -> None:
        for field in (
            "maximumAbsoluteError",
            "meanAbsoluteError",
            "rootMeanSquaredError",
            "relativeRootMeanSquaredError",
            "absoluteErrorPercentile99_99",
            "fractionAboveOutlierThreshold",
        ):
            with self.subTest(field=field):
                self.assertFalse(validate.parity_passes(_parity_metrics(**{field: -1.0})))

    def test_per_view_metrics_partition_all_condition_tokens(self) -> None:
        official = np.arange(12, dtype=np.float16).reshape(1, 6, 2)
        candidate = official.copy()
        with (
            patch.object(parity, "CONDITION_SHAPE", (1, 6, 2)),
            patch.object(parity, "VIEWS", ("front", "left", "back")),
        ):
            metrics = parity._per_view_metrics(official, candidate)

        self.assertEqual(list(metrics), ["front", "left", "back"])
        for value in metrics.values():
            self.assertEqual(value["cosineSimilarity"], 1.0)
            self.assertEqual(value["maximumAbsoluteError"], 0.0)


class ParityWorkerIsolationTests(unittest.TestCase):
    @staticmethod
    def _reference_records() -> list[dict[str, object]]:
        return [
            {
                **record,
                "absolutePath": f"/verified/{Path(record['path']).name}",
                "regular": True,
                "symlink": False,
            }
            for record in parity.TRANSFORMERS_REFERENCE_FILES
        ]

    def test_worker_sources_stage_under_a_stable_package_name(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_name:
            parent = Path(temporary_name) / "neutral-checkout-name"
            parent.mkdir()

            staged_parent = parity._stage_worker_package(parent)
            environment = parity._worker_environment(
                official=True,
                package_parent=staged_parent,
            )

            self.assertEqual(staged_parent, parent)
            self.assertTrue((parent / "hy3d_mlx" / "pipeline" / "parity.py").is_file())
            self.assertFalse((parent / "hy3d_mlx" / "tests").exists())
            self.assertEqual(environment["PYTHONPATH"], str(parent))
            self.assertEqual(environment["PYTHONNOUSERSITE"], "1")

    def test_official_python_keeps_virtual_environment_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_name:
            link = Path(temporary_name) / "official-python"
            try:
                os.symlink(sys.executable, link)
            except (NotImplementedError, OSError) as error:
                raise unittest.SkipTest(f"symlinks unavailable: {error}") from error

            executable = parity._python_executable(link)

            self.assertEqual(executable, link.absolute())
            self.assertNotEqual(executable, link.resolve())

    def test_transformers_reference_validation_is_fail_closed(self) -> None:
        records = self._reference_records()

        verified = parity._validate_transformers_reference_files(records)

        self.assertEqual(
            [record["path"] for record in verified],
            sorted(record["path"] for record in records),
        )

        changed = [dict(record) for record in records]
        changed[0]["sha256"] = "0" * 64
        with self.assertRaisesRegex(parity.ParityError, "sha256 changed"):
            parity._validate_transformers_reference_files(changed)
        with self.assertRaisesRegex(parity.ParityError, "incomplete"):
            parity._validate_transformers_reference_files(records[:-1])


class GuardContractTests(unittest.TestCase):
    @staticmethod
    def _snapshot(*, free: int | None, swap: int | None) -> dict[str, object]:
        return {
            "memoryPressure": {"freePercent": free},
            "swap": {"usedBytes": swap},
        }

    @staticmethod
    def _symlink(target: Path, link: Path) -> None:
        try:
            os.symlink(target, link, target_is_directory=target.is_dir())
        except (NotImplementedError, OSError) as error:
            raise unittest.SkipTest(f"symlinks unavailable: {error}") from error

    def test_swap_and_memory_pressure_parsers_accept_macos_formats(self) -> None:
        self.assertEqual(
            guard._swap_used_bytes(
                "total = 4096.00M  used = 123.50M  free = 3972.50M"
            ),
            round(123.5 * 1024**2),
        )
        self.assertEqual(
            guard._swap_used_bytes("used = 1.25G"),
            round(1.25 * 1024**3),
        )
        self.assertEqual(guard._swap_used_bytes("used = 8K"), 8 * 1024)
        self.assertIsNone(guard._swap_used_bytes("swap unavailable"))
        self.assertEqual(
            guard._free_memory_percent("System-wide memory free percentage: 37%"),
            37,
        )
        self.assertIsNone(guard._free_memory_percent("memory pressure unavailable"))

    def test_process_tree_rss_sums_only_the_root_and_descendants(self) -> None:
        process_table = "\n".join(
            (
                "10 1 100",
                "11 10 20",
                "12 11 3",
                "20 1 999",
                "malformed row",
            )
        )
        with patch.object(
            guard,
            "_run_optional",
            return_value={"returnCode": 0, "stdout": process_table},
        ):
            self.assertEqual(guard._process_tree_rss_bytes(10), 123 * 1024)
            self.assertIsNone(guard._process_tree_rss_bytes(99))

    def test_memory_limits_are_inclusive_and_fail_closed(self) -> None:
        baseline = self._snapshot(free=50, swap=100)
        guard.enforce_limits(
            baseline,
            self._snapshot(
                free=guard.MINIMUM_FREE_MEMORY_PERCENT,
                swap=100 + guard.MAXIMUM_SWAP_GROWTH_BYTES,
            ),
            stage="synthetic",
        )

        failures = (
            self._snapshot(free=guard.MINIMUM_FREE_MEMORY_PERCENT - 1, swap=100),
            self._snapshot(
                free=50,
                swap=100 + guard.MAXIMUM_SWAP_GROWTH_BYTES + 1,
            ),
            self._snapshot(free=None, swap=100),
            self._snapshot(free=50, swap=None),
        )
        for snapshot in failures:
            with self.subTest(snapshot=snapshot), self.assertRaises(guard.GuardError):
                guard.enforce_limits(baseline, snapshot, stage="synthetic")

    def test_manifest_runtime_parser_is_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            manifest = root / "manifest.json"
            _write_json(manifest, {"runtime": {"activePhase": "dit"}})
            self.assertEqual(guard._manifest_value(manifest, "activePhase"), "dit")
            self.assertIsNone(guard._manifest_value(manifest, "missing"))
            manifest.write_text("not json\n", encoding="utf-8")
            self.assertIsNone(guard._manifest_value(manifest, "activePhase"))
            self.assertIsNone(
                guard._manifest_value(root / "missing.json", "activePhase")
            )

    def test_fresh_output_parent_rejects_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            # macOS tempfile paths are commonly spelled through /var, which is
            # itself a system symlink to /private/var. Exercise a canonical
            # path so this test reaches the fresh-output contract under test.
            root = Path(temporary_dir).resolve()
            output = root / "new-parent" / "fresh-run"
            actual, parent = guard._fresh_output_parent(output)
            self.assertEqual(actual, output)
            self.assertEqual(parent, output.parent)
            self.assertTrue(parent.is_dir())
            output.mkdir()
            with self.assertRaisesRegex(guard.GuardError, "reuse output path"):
                guard._fresh_output_parent(output)

    def test_fresh_output_parent_rejects_symlink_without_side_effects(self) -> None:
        with (
            tempfile.TemporaryDirectory() as root_dir,
            tempfile.TemporaryDirectory() as target_dir,
        ):
            root = Path(root_dir)
            target = Path(target_dir)
            link = root / "linked-output"
            self._symlink(target, link)

            with self.assertRaisesRegex(guard.GuardError, "symlinked output parent"):
                guard._fresh_output_parent(link / "nested" / "fresh-run")
            self.assertFalse((target / "nested").exists())

    def test_inference_lock_refuses_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            target = root / "target.lock"
            target.write_text("unchanged\n", encoding="utf-8")
            link = root / "inference.lock"
            self._symlink(target, link)

            with self.assertRaisesRegex(guard.GuardError, "regular inference lock"):
                guard._open_regular_lock(link)
            self.assertEqual(target.read_text(encoding="utf-8"), "unchanged\n")


class SchemaValidationContractTests(unittest.TestCase):
    def test_schema_v2_kinds_are_distinct_and_only_top_level_runs_dispatch(self) -> None:
        kinds = {
            validate.LATENT_KIND,
            validate.CONDITION_KIND,
            validate.DIT_KIND,
            validate.MESH_KIND,
            validate.PARITY_KIND,
            validate.PREVIEW_KIND,
            validate.RUN_KIND,
            validate.GUARD_KIND,
        }
        self.assertEqual(len(kinds), 8)
        self.assertEqual(
            set(validate.VALIDATORS),
            {validate.LATENT_KIND, validate.MESH_KIND, validate.PARITY_KIND},
        )

    def test_validate_run_rejects_expected_kind_mismatch_before_dispatch(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir).resolve()
            _write_json(root / "manifest.json", {"kind": validate.MESH_KIND})

            with self.assertRaisesRegex(validate.ValidationError, "Run kind mismatch"):
                validate.validate_run(root, validate.LATENT_KIND)

    def test_validate_run_rejects_stage_and_unknown_kinds(self) -> None:
        for kind in (validate.CONDITION_KIND, validate.DIT_KIND, "unknown-kind"):
            with (
                self.subTest(kind=kind),
                tempfile.TemporaryDirectory() as temporary_dir,
            ):
                root = Path(temporary_dir).resolve()
                _write_json(root / "manifest.json", {"kind": kind})
                with self.assertRaisesRegex(
                    validate.ValidationError,
                    "Unsupported schema-v2 run kind",
                ):
                    validate.validate_run(root)

    def test_common_manifest_contract_rejects_schema_kind_status_and_outputs(self) -> None:
        valid = {
            "schemaVersion": validate.SCHEMA_VERSION,
            "kind": validate.LATENT_KIND,
            "status": "complete",
            "runtime": {"activePhase": "complete"},
            "outputs": {},
        }
        mutations = {
            "schema": {"schemaVersion": 1},
            "kind": {"kind": validate.MESH_KIND},
            "status": {"status": "running"},
            "phase": {"runtime": {"activePhase": "dit"}},
            "outputs": {"outputs": None},
        }
        for name, change in mutations.items():
            with self.subTest(name=name), tempfile.TemporaryDirectory() as temporary_dir:
                root = Path(temporary_dir)
                manifest = {**valid, **change}
                if name == "outputs":
                    manifest.pop("outputs")
                _write_json(root / "manifest.json", manifest)
                with self.assertRaises(validate.ValidationError):
                    validate._validate_common(root, validate.LATENT_KIND)

    def test_guard_kind_cannot_be_bound_to_a_different_child_kind(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir).resolve()
            _write_json(
                root / "guard.json",
                {
                    "schemaVersion": validate.SCHEMA_VERSION,
                    "kind": validate.GUARD_KIND,
                    "status": "complete",
                    "expectedChildKind": validate.MESH_KIND,
                },
            )

            with self.assertRaisesRegex(validate.ValidationError, "guard child kind"):
                validate.validate_guard(root, validate.LATENT_KIND)

    def test_guard_rejects_negative_observed_swap_growth(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir).resolve()
            _write_json(
                root / "guard.json",
                {
                    "schemaVersion": validate.SCHEMA_VERSION,
                    "kind": validate.GUARD_KIND,
                    "status": "complete",
                    "expectedChildKind": validate.LATENT_KIND,
                    "childReturnCode": 0,
                    "terminationReason": None,
                    "limits": {
                        "minimumFreeMemoryPercent": 10,
                        "maximumSwapGrowthBytes": 2 * 1024**3,
                        "maximumSeconds": 3600,
                        "deadlineScope": "entire-child-process",
                        "mpsWatermarkOverridesRemoved": True,
                    },
                    "observed": {
                        "minimumFreeMemoryPercent": 10,
                        "maximumSwapGrowthBytes": -1,
                    },
                    "childManifestValidation": {"status": "passed"},
                },
            )
            with self.assertRaisesRegex(
                validate.ValidationError,
                "guard maximum swap growth must be at least 0",
            ):
                validate.validate_guard(root, validate.LATENT_KIND)

    def test_latent_parameter_contract_is_exact_fp16_and_type_strict(self) -> None:
        parameters = {
            "backend": "mlx-metal",
            "precisionContract": "exact-fp16",
            "activationDtype": "float16",
            "sourceWeightDtype": "float16",
            "numInferenceSteps": 5,
            "guidanceScale": 5.0,
            "outputType": "latent",
            "flashVdm": False,
            "phaseIsolation": "separate-processes",
            "seed": 12_345,
            "maximumInferenceSeconds": 3_600,
        }
        self.assertEqual(validate._validate_latent_parameters(parameters), parameters)

        mutations = {
            "precision": {"precisionContract": "float16"},
            "steps-as-bool": {"numInferenceSteps": True},
            "guidance-as-int": {"guidanceScale": 5},
            "negative-seed": {"seed": -1},
            "short-deadline": {"maximumInferenceSeconds": 59},
        }
        for name, change in mutations.items():
            with self.subTest(name=name), self.assertRaises(validate.ValidationError):
                validate._validate_latent_parameters({**parameters, **change})


class FreshRunPathContractTests(unittest.TestCase):
    @staticmethod
    def _required_arguments(label: str) -> list[str]:
        return [
            "--input-dir",
            "inputs",
            "--validation-report",
            "validation.json",
            "--input-lock",
            "input-lock.json",
            "--model-manifest",
            "models.json",
            "--official-upstream-repo-dir",
            "upstream",
            "--environment-root",
            "environment",
            "--parity-run-dir",
            "parity",
            "--output-root",
            "outputs",
            "--run-label",
            label,
        ]

    @staticmethod
    def _symlink(target: Path, link: Path) -> None:
        try:
            os.symlink(target, link, target_is_directory=target.is_dir())
        except (NotImplementedError, OSError) as error:
            raise unittest.SkipTest(f"symlinks unavailable: {error}") from error

    def test_run_label_grammar_and_canonical_defaults(self) -> None:
        with (
            patch.object(run.platform, "system", return_value="Darwin"),
            patch.object(run.platform, "machine", return_value="arm64"),
        ):
            for label in ("v1", "detail.v2", "detail_v2", "detail-v2"):
                with self.subTest(label=label):
                    args = run.parse_args(self._required_arguments(label))
                    self.assertEqual(args.run_label, label)
                    self.assertEqual(args.seed, 12_345)
                    self.assertEqual(args.octree_resolution, 380)
                    self.assertEqual(args.preview_size, 1024)

            for label in ("", ".hidden", "-leading", "../escape", "a/b", "a b"):
                with (
                    self.subTest(label=label),
                    redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit),
                ):
                    run.parse_args(self._required_arguments(label))

    def test_path_overlap_detects_equal_parent_and_child_paths(self) -> None:
        root = Path("/tmp/hy3d-mlx-tests")
        child = root / "child"
        sibling = root.parent / "sibling"
        self.assertTrue(run._paths_overlap(root, root))
        self.assertTrue(run._paths_overlap(root, child))
        self.assertTrue(run._paths_overlap(child, root))
        self.assertFalse(run._paths_overlap(root, sibling))

    def test_fresh_file_or_directory_path_rejects_every_existing_type(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            existing_file = root / "existing"
            existing_file.write_bytes(b"payload")
            with self.assertRaisesRegex(validate.ValidationError, "Refusing to reuse"):
                run._require_absent(existing_file, "run")

            target = root / "target"
            target.mkdir()
            link = root / "linked"
            self._symlink(target, link)
            with self.assertRaisesRegex(validate.ValidationError, "Refusing to reuse"):
                run._require_absent(link, "run")

    def test_output_root_rejects_symlink_without_creating_through_it(self) -> None:
        with (
            tempfile.TemporaryDirectory() as root_dir,
            tempfile.TemporaryDirectory() as target_dir,
        ):
            root = Path(root_dir)
            target = Path(target_dir)
            link = root / "linked-output"
            self._symlink(target, link)

            with self.assertRaisesRegex(
                validate.ValidationError,
                "symlinked output root",
            ):
                run._regular_or_create_directory(link / "nested", "output root")
            self.assertFalse((target / "nested").exists())

    def test_guard_command_separates_supervisor_and_child_arguments(self) -> None:
        command = run._guard_command(
            output_dir=Path("/tmp/output"),
            expected_kind=validate.LATENT_KIND,
            environment_root=Path("/tmp/environment"),
            child=["python", "-m", "child"],
        )
        separator = command.index("--")
        self.assertEqual(command[separator + 1 :], ["python", "-m", "child"])
        self.assertEqual(command[command.index("--max-seconds") + 1], "3600")
        self.assertEqual(
            command[command.index("--expected-kind") + 1],
            validate.LATENT_KIND,
        )

    def test_geometry_run_rejects_mutated_parameters_and_acceptance(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir).resolve()
            parity_dir = root / "parity"
            latent_dir = root / "latent"
            mesh_dir = root / "mesh"
            mesh_dir.mkdir()
            current = {
                "parity": {"parameters": {"maximumInferenceSeconds": 3600}},
                "latent": {
                    "parameters": {
                        "seed": 12345,
                        "maximumInferenceSeconds": 3600,
                    }
                },
                "mesh": {
                    "parameters": {
                        "octreeResolution": 380,
                        "maximumInferenceSeconds": 3600,
                    }
                },
                "preview": {"size": [1024, 1024]},
                "wrapper": {
                    "path": "pipeline/run.py",
                    "bytes": 1,
                    "sha256": "0" * 64,
                },
            }
            parameters = {
                "precisionContract": "exact-fp16",
                "seed": 12345,
                "numInferenceSteps": 5,
                "guidanceScale": 5.0,
                "octreeResolution": 380,
                "previewSize": [1024, 1024],
                "maximumInferenceSeconds": 3600,
            }
            acceptance = {
                "geometryStatus": "complete",
                "axisReviewStatus": "pending",
                "likenessReviewStatus": "pending",
                "fullAcceptanceClaimed": False,
                "materialColorTextureClaimed": False,
            }
            base = {
                "schemaVersion": validate.SCHEMA_VERSION,
                "kind": validate.RUN_KIND,
                "status": run.RUN_STATUS,
                "paths": {
                    "parity": str(parity_dir),
                    "latent": str(latent_dir),
                    "mesh": str(mesh_dir),
                },
                "parameters": parameters,
                "acceptance": acceptance,
                "bindings": current,
            }
            mutations = {
                "seed": {"parameters": {**parameters, "seed": 1}},
                "resolution": {
                    "parameters": {**parameters, "octreeResolution": 128}
                },
                "preview": {
                    "parameters": {**parameters, "previewSize": [512, 512]}
                },
                "acceptance": {
                    "acceptance": {**acceptance, "fullAcceptanceClaimed": True}
                },
            }
            _write_json(mesh_dir / "run-manifest.json", base)
            with patch.object(run, "_bindings", return_value=current):
                evidence = run.validate_geometry_run(mesh_dir)
            self.assertEqual(evidence["parameters"], parameters)
            for name, mutation in mutations.items():
                with self.subTest(name=name):
                    _write_json(mesh_dir / "run-manifest.json", {**base, **mutation})
                    with patch.object(run, "_bindings", return_value=current):
                        with self.assertRaises(validate.ValidationError):
                            run.validate_geometry_run(mesh_dir)


class PreviewMathContractTests(unittest.TestCase):
    def test_named_views_apply_the_documented_axis_transforms(self) -> None:
        vertices = np.asarray(
            [[1.0, 2.0, 3.0], [-1.0, -2.0, -3.0]],
            dtype=np.float64,
        )
        transformed = {
            view.label: preview.transformed_vertices(vertices, view)
            for view in preview.VIEWS
        }

        np.testing.assert_array_equal(transformed["front"], vertices)
        np.testing.assert_array_equal(
            transformed["left"],
            np.asarray([[-3.0, 2.0, 1.0], [3.0, -2.0, -1.0]]),
        )
        np.testing.assert_array_equal(
            transformed["back"],
            np.asarray([[-1.0, 2.0, -3.0], [1.0, -2.0, 3.0]]),
        )
        root_half = math.sqrt(0.5)
        np.testing.assert_allclose(
            transformed["three-quarter"],
            np.asarray(
                [
                    [-2.0 * root_half, 2.0, 4.0 * root_half],
                    [2.0 * root_half, -2.0, -4.0 * root_half],
                ]
            ),
            rtol=0,
            atol=1e-15,
        )

    def test_synthetic_triangle_renders_in_memory_without_png_publication(self) -> None:
        vertices = np.asarray(
            [[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]],
            dtype=np.float64,
        )
        faces = np.asarray([[0, 1, 2]], dtype=np.int64)

        image = preview.render_view(vertices, faces, cell_size=128, scale=20.0)

        self.assertEqual(image.mode, "RGB")
        self.assertEqual(image.size, (128, 128))
        self.assertEqual(image.getpixel((0, 0)), (29, 32, 38))
        self.assertNotEqual(image.getpixel((64, 76)), (29, 32, 38))


class MeshLatentGuardContractTests(unittest.TestCase):
    def test_mesh_rejects_physically_valid_synthetic_latent_without_guard(self) -> None:
        from safetensors.numpy import save_file

        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir).resolve()
            latent = np.zeros(EXPECTED_LATENT_SHAPE, dtype=np.float16)
            latent_path = root / "latent.safetensors"
            save_file({"latent": latent}, latent_path)
            output = {
                **regular_file_record(root, latent_path.name),
                "tensor": tensor_summary(latent),
            }
            implementation = {"identity": "synthetic-hy3d-mlx"}
            models = {"identity": "synthetic-turbo-models"}
            _write_json(
                root / "manifest.json",
                {
                    "schemaVersion": 2,
                    "status": "complete",
                    "kind": LATENT_RUN_KIND,
                    "mlxImplementation": implementation,
                    "models": models,
                    "parameters": {
                        "backend": "mlx-metal",
                        "precisionContract": "exact-fp16",
                        "activationDtype": "float16",
                        "sourceWeightDtype": "float16",
                        "numInferenceSteps": 5,
                        "guidanceScale": 5.0,
                        "outputType": "latent",
                        "flashVdm": False,
                        "phaseIsolation": "separate-processes",
                        "seed": 0,
                    },
                    "outputs": {"latent": output},
                    "stages": {
                        "dit": {
                            "schemaVersion": 2,
                            "kind": DIT_STAGE_KIND,
                        }
                    },
                },
            )

            with self.assertRaisesRegex(ProvenanceError, "guard.json"):
                verify_latent_run(
                    root,
                    expected_implementation=implementation,
                    expected_models=models,
                )


if __name__ == "__main__":
    unittest.main()

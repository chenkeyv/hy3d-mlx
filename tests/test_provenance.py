from __future__ import annotations

import hashlib
import os
import sys
import tempfile
import unittest
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_PARENT = PACKAGE_ROOT.parent
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

from hy3d_mlx.pipeline.provenance import (
    ProvenanceError,
    prepare_output_dir,
    regular_file_record,
    require_new_file_path,
)


class ProvenanceMutationTests(unittest.TestCase):
    def test_regular_file_record_rejects_same_size_content_mutation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            artifact = root / "artifact.bin"
            original = b"official-source"
            artifact.write_bytes(original)
            expected_digest = hashlib.sha256(original).hexdigest()

            record = regular_file_record(
                root,
                artifact.name,
                expected_bytes=len(original),
                expected_sha256=expected_digest,
            )
            self.assertEqual(record["sha256"], expected_digest)

            artifact.write_bytes(b"mutated-source!")
            self.assertEqual(artifact.stat().st_size, len(original))
            with self.assertRaisesRegex(ProvenanceError, "Unexpected SHA-256"):
                regular_file_record(
                    root,
                    artifact.name,
                    expected_bytes=len(original),
                    expected_sha256=expected_digest,
                )

    def test_regular_file_record_rejects_unsafe_relative_path(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            with self.assertRaisesRegex(ProvenanceError, "Unsafe provenance path"):
                regular_file_record(root, "../outside.bin")


class ProvenanceSymlinkTests(unittest.TestCase):
    @staticmethod
    def _symlink(target: Path, link: Path) -> None:
        try:
            os.symlink(target, link, target_is_directory=target.is_dir())
        except (NotImplementedError, OSError) as error:
            raise unittest.SkipTest(f"symlinks unavailable: {error}") from error

    def test_regular_file_record_rejects_final_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            target = root / "target.bin"
            target.write_bytes(b"payload")
            link = root / "artifact.bin"
            self._symlink(target, link)

            with self.assertRaisesRegex(ProvenanceError, "symlinked provenance file"):
                regular_file_record(root, link.name)

    def test_regular_file_record_rejects_symlinked_parent(self) -> None:
        with (
            tempfile.TemporaryDirectory() as root_dir,
            tempfile.TemporaryDirectory() as target_dir,
        ):
            root = Path(root_dir)
            target = Path(target_dir)
            (target / "artifact.bin").write_bytes(b"payload")
            link = root / "linked-directory"
            self._symlink(target, link)

            with self.assertRaisesRegex(ProvenanceError, "symlinked provenance"):
                regular_file_record(root, "linked-directory/artifact.bin")

    def test_prepare_output_dir_rejects_symlinked_parent(self) -> None:
        with (
            tempfile.TemporaryDirectory() as root_dir,
            tempfile.TemporaryDirectory() as target_dir,
        ):
            root = Path(root_dir)
            target = Path(target_dir)
            link = root / "linked-directory"
            self._symlink(target, link)

            with self.assertRaisesRegex(ProvenanceError, "symlinked output parent"):
                prepare_output_dir(link / "fresh-run")
            self.assertFalse((target / "fresh-run").exists())

    def test_require_new_file_path_rejects_existing_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            target = root / "target.json"
            target.write_text("{}\n", encoding="utf-8")
            link = root / "manifest.json"
            self._symlink(target, link)

            with self.assertRaisesRegex(ProvenanceError, "pre-existing manifest"):
                require_new_file_path(link, label="manifest")


if __name__ == "__main__":
    unittest.main()

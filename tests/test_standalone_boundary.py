from __future__ import annotations

import ast
import hashlib
import unittest
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_REVISION = "f8db63096c8282cb27354314d896feba5ba6ff8a"
REQUIRED_TENCENT_NOTICE = (
    "Tencent Hunyuan 3D 2.0 is licensed under the Tencent Hunyuan 3D 2.0 "
    "Community License Agreement, Copyright © 2025 Tencent. All Rights Reserved. "
    "The trademark rights of “Tencent Hunyuan” are owned by Tencent or its affiliate."
)
RETIRED_PACKAGE_IDENTIFIERS = (
    "_".join(("official", "mlx")),
    "-".join(("official", "mlx")),
    "-".join(("hunyuan3d", "official", "mlx")),
    "-".join(("tencent", "hunyuan3d", "2", "official", "mlx")),
)
ALLOWED_IMPORT_ROOTS = {
    "PIL",
    "__future__",
    "argparse",
    "collections",
    "cv2",
    "dataclasses",
    "datetime",
    "fcntl",
    "gc",
    "hashlib",
    "huggingface_hub",
    "hy3d_mlx",
    "hy3dgen",
    "json",
    "math",
    "mlx",
    "numbers",
    "numpy",
    "os",
    "pathlib",
    "platform",
    "re",
    "resource",
    "safetensors",
    "shutil",
    "signal",
    "skimage",
    "stat",
    "subprocess",
    "sys",
    "tempfile",
    "textwrap",
    "time",
    "torch",
    "traceback",
    "trimesh",
    "typing",
    "yaml",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class StandaloneBoundaryTests(unittest.TestCase):
    def test_runtime_has_no_retired_package_identifier(self) -> None:
        code_files = [
            path
            for pattern in ("*.py", "*.sh")
            for path in sorted(PACKAGE_ROOT.rglob(pattern))
            if "tests" not in path.relative_to(PACKAGE_ROOT).parts
        ]
        self.assertTrue(code_files)
        for path in code_files:
            text = path.read_text(encoding="utf-8")
            for forbidden in RETIRED_PACKAGE_IDENTIFIERS:
                self.assertNotIn(forbidden, text, f"{path}: {forbidden}")

    def test_python_imports_stay_within_declared_boundary(self) -> None:
        for path in sorted(PACKAGE_ROOT.rglob("*.py")):
            if "tests" in path.relative_to(PACKAGE_ROOT).parts:
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                names: list[str] = []
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0:
                    names = [node.module or ""]
                for name in names:
                    root = name.split(".", 1)[0]
                    self.assertIn(root, ALLOWED_IMPORT_ROOTS, str(path))

    def test_upstream_license_and_notice_are_exact_copies(self) -> None:
        self.assertEqual(
            _sha256(PACKAGE_ROOT / "LICENSE"),
            "94259df223918a5733677965c1bfe1774a2dba25042d9c3b47a3418ea6c1f324",
        )
        self.assertEqual(
            _sha256(PACKAGE_ROOT / "NOTICE"),
            "9ef89c88faf6fa97a7cc9ffc15deec7a8c27fb7ac9bca1f57e2884a5f8d48f42",
        )

    def test_required_tencent_distribution_notice_is_packaged(self) -> None:
        text = (PACKAGE_ROOT / "NOTICE-MLX.txt").read_text(encoding="utf-8")
        self.assertIn(REQUIRED_TENCENT_NOTICE, text)
        project = (PACKAGE_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertGreaterEqual(project.count('"NOTICE-MLX.txt"'), 2)

    def test_translated_backend_files_carry_modification_notices(self) -> None:
        for path in sorted((PACKAGE_ROOT / "backend").glob("*.py")):
            if path.name == "__init__.py":
                continue
            header = "\n".join(path.read_text(encoding="utf-8").splitlines()[:32])
            self.assertIn("modified", header.lower(), str(path))
            self.assertIn(OFFICIAL_REVISION, header, str(path))


if __name__ == "__main__":
    unittest.main()

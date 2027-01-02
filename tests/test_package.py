"""Verify the standalone source kit without access to local run directories."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

from tools.pack_foundation import package


class SourceKit(unittest.TestCase):
    def test_isolated_demo(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / "kit.zip"
            package(archive)
            with zipfile.ZipFile(archive) as kit:
                entries = kit.read("SHA256SUMS").decode().splitlines()
                names = []
                for entry in entries:
                    digest, name = entry.split("  ", 1)
                    names.append(name)
                    self.assertEqual(hashlib.sha256(kit.read(name)).hexdigest(), digest)
                    self.assertNotIn("..", Path(name).parts)
                    self.assertNotIn(Path(name).parts[0], {"runs", "datasets", "private", ".mote"})
                    if name != "LICENSE":
                        self.assertIn(Path(name).suffix, {".py", ".md", ".cmd", ".json", ".jsonl", ".txt"})
                for notice in ("LICENSE", "docs/license-ru.md"):
                    self.assertEqual(kit.read(notice), (Path(__file__).resolve().parents[1]/notice).read_bytes())
                self.assertCountEqual(kit.namelist(), [*names, "SHA256SUMS"])
                self.assertCountEqual(
                    [name for name in names if name.endswith(".jsonl")],
                    ["examples/foundation-mini.jsonl", "examples/diagnostic.jsonl"],
                )
                kit.extractall(root)

            subprocess.run(
                [sys.executable, "-B", "-X", "utf8", "-m", "foundation", "demo",
                 "--out", "runs/demo", "--device", "cpu", "--steps", "10"],
                cwd=root, check=True, timeout=180, stdout=subprocess.DEVNULL,
            )
            result = json.loads((root / "runs/demo/demo.json").read_text("utf8"))
            self.assertTrue(result["resume_equal"])
            self.assertTrue(result["cached_text_equal"])
            self.assertTrue(result["verification"]["weights_equal"])

"""Compatibility policy: mocks cover dispatch, not vendor kernel correctness."""
import json
import subprocess
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from foundation import hardware
from foundation.__main__ import main, parser
from foundation.files import ROOT
from tools import cloud_train


class Hardware(unittest.TestCase):
    def test_cpu_training_probe(self):
        hardware.smoke("cpu")

    def test_without_dependencies(self):
        def run(action):
            return subprocess.check_output(
                [sys.executable, "-B", "-S", "-X", "utf8", "-m", "foundation", action],
                cwd=ROOT, encoding="utf8")
        self.assertIn("torch_error", json.loads(run("doctor")))
        self.assertIn(hardware.ISSUE, run("feedback"))

    def test_broken_gpu_skipped_and_error_redacted(self):
        with (patch.object(torch, "cuda") as gpu, patch.object(torch, "xpu") as intel,
              patch.object(hardware, "smoke", side_effect=[RuntimeError("PRIVATE_PATH"), None])):
            gpu.device_count.return_value = 1
            gpu.get_device_name.return_value = "test"
            gpu.get_device_capability.return_value = (7, 5)
            intel.is_available.return_value = False
            report = hardware.inspect_devices()
        self.assertEqual(report["selected"], "cpu")
        self.assertEqual(report["devices"][0]["error"], "RuntimeError")
        self.assertNotIn("PRIVATE_PATH", json.dumps(report))

    def test_xpu_selection_and_precision(self):
        config = SimpleNamespace(device="xpu:1", precision="fp32")
        with patch.object(torch, "xpu") as intel:
            intel.device_count.return_value = 2
            self.assertEqual(str(cloud_train.select_device(config)), "xpu:1")
            intel.set_device.assert_called_once_with(1)
            config.precision = "fp16"
            with self.assertRaisesRegex(ValueError, "FP32"):
                cloud_train.select_device(config)
            config.precision = "fp32"
            intel.is_available.return_value = False
            with self.assertRaisesRegex(ValueError, "unavailable"):
                cloud_train.select_device(config)

    def test_beta_backends(self):
        with (patch.object(torch, "cuda") as gpu, patch.object(torch, "xpu") as intel,
              patch.object(torch.version, "hip", "test"), patch.object(hardware, "smoke")):
            gpu.device_count.return_value = intel.device_count.return_value = 1
            rows = hardware.inspect_devices()["devices"]
            self.assertEqual([r["backend"] for r in rows], ["rocm", "xpu", "cpu"])
            self.assertTrue(rows[0]["beta"] and rows[1]["beta"])
            gpu.is_available.return_value = False
            self.assertEqual(hardware.auto_device(), "xpu:0")

    def test_cli_resolves_before_training(self):
        args = ["train", "--out", "run", "--data", "data", "--steps", "1"]
        with (patch("foundation.__main__.auto_device", return_value="cpu") as auto,
              patch("foundation.training.train") as train):
            main(parser().parse_args(args))
            self.assertEqual(train.call_args.kwargs["device"], "cpu")
            main(parser().parse_args([*args, "--device", "xpu:0"]))
            self.assertEqual(train.call_args.kwargs["device"], "xpu:0")
            auto.assert_called_once()
            with self.assertRaisesRegex(ValueError, "explicit"):
                main(parser().parse_args([*args, "--ddp"]))

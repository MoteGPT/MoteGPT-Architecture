"""Portable data-path regressions and explicit CUDA BF16 parity checks."""
import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import call, patch

import numpy as np
import torch

from foundation import training
from foundation.corpus import prepare
from foundation.files import ROOT
from foundation.runtime import export, verify_export
from tools import cloud_train as c


class TrainingOptions(unittest.TestCase):
    def test_compacted_positions_after_trimming(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)
            np.save(path/"data.npy", np.arange(25, dtype=np.int32))
            mask = np.zeros(25, dtype=np.uint8)
            mask[[1, 4, 10, 14, 17, 18]] = 1
            np.save(path/"mask.npy", mask)
            with c.Tokens(path/"data.npy", 32, 8, mask=path/"mask.npy", shuffle_seed=41) as data:
                x, y = data.batch(2, 4, "cpu")
                inputs, labels, positions = data.batch(2, 4, "cpu", compact=True)
                self.assertEqual(len(labels), data.targets(2, 4))
            (path/"data.npy").unlink()
            (path/"mask.npy").unlink()
            self.assertTrue(torch.equal(x, inputs))
            self.assertTrue(torch.equal(labels, y.flatten()[positions]))
            self.assertTrue(torch.equal(labels, y[y != -100]))

    def test_reject_cpu_fast(self):
        a = c.parser().parse_args(["--device", "cpu", "--precision", "fp32", "--fast", "--steps", "2",
                                   "--train", "t", "--validation", "v", "--checkpoint", "p"])
        with self.assertRaisesRegex(ValueError, "bf16"):
            c.validate_args(a)

    def test_allocator_restored_on_failure(self):
        with patch.object(c, "select_device", return_value="cuda:1"), \
             patch.object(torch.cuda, "get_per_process_memory_fraction", return_value=.85), \
             patch.object(torch.cuda, "set_per_process_memory_fraction") as set_limit:
            with self.assertRaisesRegex(RuntimeError, "interrupted"), \
                    training.memory_limit(SimpleNamespace(device="cuda:1"), 0, .6):
                raise RuntimeError("interrupted")
            self.assertEqual(set_limit.call_args_list, [call(.6, "cuda:1"), call(.85, "cuda:1")])


@unittest.skipUnless(torch.cuda.is_available() and not torch.version.hip
                     and torch.cuda.is_bf16_supported(including_emulation=False)
                     and importlib.util.find_spec("triton"), "NVIDIA BF16 and Triton required")
class FastCUDA(unittest.TestCase):
    def test_masked_loss_and_full_gradient(self):
        from tools.gpu_training import FastDecoder
        torch.manual_seed(41)
        for width, vocab in [(32, 4096), (64, 32000), (128, 317)]:
            cfg = c.ModelConfig(vocab_size=vocab, d_model=width*4, n_layer=2, n_head=4,
                                n_kv_head=2, head_dim=width, d_ff=width*8, max_seq_len=64)
            ref, fast = c.Nano1M(cfg).cuda(), FastDecoder(cfg, checkpointing=True).cuda()
            fast.load_state_dict(ref.state_dict())
            tokens = torch.randint(0, vocab, (2, 43), device="cuda")
            labels = torch.randint_like(tokens, vocab)
            labels[:, 1::3] = -100
            selected = (labels.flatten() >= 0).nonzero().flatten()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, baseline = ref(tokens, labels)
                _, loss = fast(tokens, labels.flatten()[selected], selected)
            torch.testing.assert_close(loss, baseline, atol=.005, rtol=0)
            baseline.backward()
            loss.backward()
            def vector(net):
                return torch.cat([p.grad.flatten() for p in net.parameters()])
            expected, actual = vector(ref), vector(fast)
            relative = (expected-actual).norm()/expected.norm()
            self.assertLess(relative.item(), .03)

    def test_resume_export(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)
            data, out = path/"data", path/"run"
            prepare(ROOT/"examples/foundation-mini.jsonl", data, "tiny")
            options = {"device": "cuda:0", "precision": "bf16", "fused": True, "fast": True,
                       "batch": 2, "accum": 2, "every": 1, "verbose": False}
            training.train(data, out, 1, **options)
            training.resume_run(data, out, 2, verbose=False)
            training.train(data, path/"full", 2, **options)
            def load(folder):
                return torch.load(folder/"latest.pt", weights_only=True, map_location="cpu")
            torch.testing.assert_close(load(out)["model"], load(path/"full")["model"], rtol=0, atol=0)
            export(out/"latest.pt", data, path/"bundle")
            self.assertTrue(verify_export(path/"bundle", out/"latest.pt", data)["weights_equal"])

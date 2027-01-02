"""A shared block has one optimizer state but an independent KV slot per visit."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from foundation.corpus import prepare
from foundation.demo import _equal
from foundation.files import PROFILES, ROOT
from foundation.planning import plan
from foundation.runtime import Engine, Nano1M, export, geometry, verify_export
from foundation.training import resume_run, train
from tools import cloud_train as c
from tools.depth_study import examples


class SharedDepth(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_explicit_unroll_and_gradient_sum(self):
        torch.manual_seed(73)
        tied = c.depth.install(c.Nano1M(geometry("tiny-loop")[0]))
        dense = c.Nano1M(geometry("tiny")[0])
        self.assertIs(tied.blocks[0], tied.blocks[2])
        self.assertEqual(len(list(tied.blocks.children())), 2)
        self.assertEqual(tied.num_params(), 761860)
        self.assertFalse(any(k.startswith("blocks.2.") for k in tied.state_dict()))
        dense.embed.load_state_dict(tied.embed.state_dict())
        for dst, src in zip(dense.blocks, tied.blocks, strict=True):
            dst.load_state_dict(src.state_dict())
        c.enable_activation_checkpoint(tied)
        ids = torch.randint(0, 100, (3, 17))
        y = torch.randint_like(ids, 100)
        y[:, ::3] = -100
        x1, l1 = tied(ids, y)
        x2, l2 = dense(ids, y)
        torch.testing.assert_close(x1, x2, rtol=0, atol=0)
        l1.backward()
        l2.backward()
        torch.testing.assert_close(tied.embed.weight.grad, dense.embed.weight.grad)
        for i in range(2):
            for shared, first, second in zip(tied.blocks[i].parameters(), dense.blocks[i].parameters(),
                                             dense.blocks[i+2].parameters(), strict=True):
                torch.testing.assert_close(shared.grad, first.grad + second.grad)

    def test_cache_slots_and_continuation(self):
        model = c.depth.install(Nano1M(geometry("tiny-loop")[0])).eval()
        ids = torch.tensor([[3, 4, 17, 8]])
        cache = model.new_cache()
        with torch.no_grad():
            model.last_logits(ids[:, :-1], cache)
            for key in ("k", "v"):
                self.assertEqual(len({layer[key].data_ptr() for layer in cache["layers"]}), 4)
            actual = model.last_logits(ids[:, -1:], cache, pos=3)
            torch.testing.assert_close(actual, model.last_logits(ids), atol=2e-5, rtol=2e-5)
        model.clear_cache(cache)
        self.assertTrue(all(layer["k"] is None for layer in cache["layers"]))

    def test_restart_and_bundle(self):
        with tempfile.TemporaryDirectory() as work:
            p = Path(work)
            data, out, bundle = p/"data", p/"run", p/"bundle"
            prepare(ROOT/"examples/foundation-mini.jsonl", data, "tiny-loop")
            options = {"every": 1, "batch": 2, "checkpointing": True, "verbose": False}
            train(data, p/"full", 3, **options)
            train(data, out, 1, **options)
            resume_run(data, out, 3, verbose=False)
            full = torch.load(p/"full/latest.pt", weights_only=True)
            split = torch.load(out/"latest.pt", weights_only=True)
            self.assertTrue(_equal(split, full))
            export(out/"latest.pt", data, bundle)
            self.assertEqual(len(Engine(bundle).model.blocks), 4)
            self.assertTrue(verify_export(bundle, out/"latest.pt", data)["weights_equal"])

    def test_geometry_and_budget(self):
        for passes in (0, 9, True):
            with self.assertRaises(ValueError):
                c.geometry(SimpleNamespace(**PROFILES["tiny"], passes=passes))
        with self.assertRaises(ValueError):
            c.geometry(SimpleNamespace(**PROFILES["core"], passes=5))
        self.assertNotIn("passes", geometry("pilot")[0].to_dict())
        for key in ("pilot", "core"):
            plain, loop = [plan(profile, 32, "templar", "H100", 1, checkpointing=True)
                           for profile in (key, key+"-loop")]
            self.assertEqual(plain["executed_blocks"], loop["executed_blocks"])
            self.assertEqual(loop["unique_blocks"]*2, loop["executed_blocks"])
            self.assertLess(loop["fp32_gradient_bytes_per_rank"], plain["fp32_gradient_bytes_per_rank"])
            self.assertEqual(loop["positions_per_update"], plain["positions_per_update"])

    def test_counterfactual_lookup(self):
        x, y = examples(47, 128, 8)
        self.assertTrue(np.all(y[:, 0] != y[:, 1]))
        np.testing.assert_array_equal(x[:, 0, 1::2], x[:, 1, 1::2])
        np.testing.assert_array_equal(x[:, 0, -1], x[:, 1, -1])
        for prompt, answer in zip(x.reshape(-1, 19), y.flatten(), strict=True):
            table = dict(zip(prompt[1:-2:2], prompt[2:-2:2], strict=True))
            self.assertEqual(table[prompt[-1]], answer)

    @unittest.skipUnless(torch.cuda.is_available() and not torch.version.hip, "CUDA required")
    def test_cuda_graph_slots(self):
        from foundation.cuda_decode import CudaDecode
        net = c.depth.install(Nano1M(geometry("tiny-loop")[0])).eval().cuda().requires_grad_(False)
        graph = CudaDecode(net)
        self.assertEqual(graph.kv.size(0), 4)
        ids = torch.tensor([[3, 4, 17, 8]], device="cuda")
        with graph.request() as slot:
            slot.prefill(ids[:, :-1])
            torch.testing.assert_close(slot.step(8), net.last_logits(ids), rtol=2e-5, atol=2e-5)

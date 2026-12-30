"""Numerical source probes; execute only in a verified, disposable module snapshot."""
import os
from pathlib import Path
import runpy
import sys
import unittest

if __name__ == "__main__":
    # -I drops PYTHONPATH and the working directory. Supply only our known test roots.
    cwd = Path.cwd()
    sys.path.insert(0, str(cwd))
    if cwd.name == "nf4":
        sys.path.insert(1, str(cwd.parent))
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    mode, *args = sys.argv[1:]
    if mode == "suite":
        suite = unittest.defaultTestLoader.loadTestsFromNames(args)
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        if not result.testsRun or not result.wasSuccessful() or result.skipped:
            raise SystemExit(1)
    elif mode == "scripts":
        for path in args:
            print("  " + path, flush=True)
            runpy.run_path(path, run_name="__main__")
    elif mode == "native":
        import torch
        from model import ModelConfig, Nano1M
        torch.manual_seed(42)
        model = Nano1M(ModelConfig()).cpu()
        tokens = torch.randint(model.cfg.vocab_size, (1, 16))
        logits, loss = model(tokens, targets=tokens)
        assert tuple(logits.shape) == (1, 16, model.cfg.vocab_size) and torch.isfinite(loss)
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.requires_grad]
        assert grads and all(g is not None and g.device.type == "cpu" and torch.isfinite(g).all() for g in grads)
        print(f"{model.num_params():,} parameters; finite CPU loss and gradients; no optimizer update.")
    elif mode == "tile":
        import torch
        from stream_nf4 import StreamNF4
        from nexus import nf4
        torch.manual_seed(48)
        for w, r in ((7, 3), (65, 17), (64, 9)):
            src = nf4.NF4Linear.from_linear(torch.nn.Linear(w, r).requires_grad_(False))
            x = torch.randn(2, w, requires_grad=True)
            a, b = StreamNF4(src, 2)(x), src(x)
            dy = torch.randn_like(a)
            torch.testing.assert_close(a, b)
            torch.testing.assert_close(torch.autograd.grad(a, x, dy)[0], torch.autograd.grad(b, x, dy)[0])
        print("Three NF4 geometries: tiled forward and input gradient match dense reconstruction.")
    elif mode == "packed":
        import torch
        import torch.nn.functional as F
        from full_qad import PackedLinear, encode, scales_for
        torch.manual_seed(93)
        for r,w in ((1,16), (7,32), (19,96)):
            weight = torch.randn(r,w)
            scale = scales_for(weight)
            packed = PackedLinear((encode(weight, scale), scale, (r,w))).eval()
            oracle = (weight.reshape(r,-1,16) / scale[...,None]).round().clamp(-7,7) * scale[...,None]
            x = torch.randn(2,w)
            with torch.inference_mode():
                torch.testing.assert_close(packed(x), F.linear(x,oracle.reshape(r,w)), rtol=0, atol=0)
        print("Three INT4 shapes: packed CPU projection matches independent rounding oracle.")
    else:
        raise ValueError(f"unknown probe: {mode}")

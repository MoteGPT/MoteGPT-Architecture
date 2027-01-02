"""Check the Native residual / RMSNorm expression and lower it offline with Emmy."""
import argparse
import inspect
import json
import re
import subprocess
import tempfile
from importlib.metadata import version
from pathlib import Path

import torch
from torch import nn

if __package__:
    from . import cloud_train as trainer
else:
    import cloud_train as trainer


class ResidualNorm(nn.Module):
    """Portable expansion of the input to Native attention."""
    def forward(self, x, x0, residual, skip):
        y = residual * x + skip * x0
        return y * torch.rsqrt((y * y).mean(dim=-1, keepdim=True) + 1e-6)


@torch.no_grad()
def check_expression():
    """Capture a real block's attention input instead of comparing two copies of the formula."""
    from model import Block
    torch.manual_seed(41)
    cfg = trainer.ModelConfig(d_model=512, n_head=8, n_kv_head=2, head_dim=64, d_ff=1376)
    block = Block(cfg, 0).eval()
    captured = []
    hook = block.attn.register_forward_pre_hook(lambda module, args: captured.append(args[0]))
    x, x0 = torch.randn(1, 32, 512), torch.randn(1, 32, 512)
    cos = torch.ones(32, 32)
    try:
        block(x, x0, cos, torch.zeros_like(cos))
    finally:
        hook.remove()
    actual = ResidualNorm()(x, x0, block.lam_resid, block.lam_x0)
    torch.testing.assert_close(actual, captured[0], atol=2e-6, rtol=2e-6)
    return float((actual - captured[0]).abs().max())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--target", choices=["sm_80", "sm_90", "sm_120"], default="sm_90")
    cli.add_argument("--check-only", action="store_true", help="compare PyTorch expressions without Emmy")
    a = cli.parse_args()
    print(json.dumps({"reference_max_abs_error": check_expression(), "torch": str(torch.__version__)}), flush=True)
    if a.check_only:
        return
    code = inspect.getsource(ResidualNorm) + (
        "\nResidualNorm()(torch.randn(1,32,512),torch.randn(1,32,512),torch.randn(1),torch.randn(1))"
    )
    with tempfile.TemporaryDirectory() as work:
        path = Path(work)/"residual.ptx"
        subprocess.run(["emmy", "compile", "--target", a.target, "--ir", "ptx",
                        "--output", str(path), "-c", code], check=True, timeout=180)
        ptx = path.read_text("utf8")
        entries = len(re.findall(r"\.entry\s+", ptx))
        if not entries or not re.search(r"\.target\s+" + a.target, ptx):
            raise RuntimeError(f"No PTX entry for {a.target}: {ptx[:300]}")
        print(json.dumps({"emmy": version("emmy-ml"), "target": a.target, "ptx_entries": entries,
                          "sha256": trainer.digest(path), "executed_on_gpu": False}))


if __name__ == "__main__":
    main()

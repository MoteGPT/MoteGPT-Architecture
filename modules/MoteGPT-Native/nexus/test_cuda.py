"""One bounded CUDA correctness pass on the actual pinned model. No benchmark or file writes."""
from datetime import datetime
import torch
from .base import load
from .encoder import forward
from .engine import configure_cuda
from .train import MSK
from v2.incremental import RequestKV
from v25.architecture import Request25,Profile
from .head import NexusHead,DecodeMemory

def close(a,b):
    # BF16 kernels can accumulate in a different order. Check actual tensor
    # equivalence numerically, not answer quality or throughput.
    delta=(a.float()-b.float())
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    assert delta.square().mean().sqrt().item()<.04
    assert delta.abs().max().item()<.40

@torch.inference_mode()
def verify(base):
    x=torch.arange(273,device="cuda",dtype=torch.long)[None,:]+100
    with torch.autocast("cuda",dtype=torch.bfloat16):
        reference=base(x,2)[0]
        optimized=forward(base,x,2)[0]
        close(reference,optimized)
        print("PASS: grouped CUDA encoder matches reviewed equations across a partial local window.",flush=True)
        del reference,optimized
        y=torch.arange(515,device="cuda",dtype=torch.long)[None,:]+100
        ref=RequestKV(base,2,640)
        ring=Request25(base,2,640,Profile.portable(),None)
        r=ref.step(y)
        s=ring.step(y)
        close(r,s)
        del r,s
        for n in (901,902):
            token=torch.tensor([[n]],device="cuda")
            last=ref.step(token)
            latest=ring.step(token)
            close(last,latest)
        assert any(slot.capacity==512 for slot in ring.slots.values())
        print("PASS: Pilot20 CUDA ring cache and reference prefill/continuation are numerically consistent.",flush=True)
        del ref,ring,last,latest


def main():
    if datetime.now(MSK).hour>=23 or datetime.now(MSK).hour<10:
        raise RuntimeError("Run this short GPU correctness fixture in the permitted daytime window")
    torch.set_num_threads(2)
    configure_cuda(6144)
    base=load("cuda")
    verify(base)
    torch.cuda.synchronize()

if __name__=="__main__":
    main()

"""Short fixed-token local CUDA experiment. Never writes training weights."""
from __future__ import annotations

import gc
import math
import time

import torch

from tools import cloud_train as c

from .corpus import verify_data
from .runtime import geometry


def measure(data, updates=12):
    """Same initial model, data order and global update size for every trial."""
    m = verify_data(data)
    if m["profile"] != "pilot" or m["task"] != "pretrain" or not 4 <= updates <= 100:
        raise ValueError("Profiler expects pilot pretraining data and 4..100 updates")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise ValueError("Native BF16 GPU required")
    torch.set_num_threads(1)
    cfg, count = geometry("pilot")
    tokens = c.Tokens(data/"train.npy", cfg.vocab_size, cfg.max_seq_len, shuffle_seed=41)
    dev = torch.device("cuda:0")
    global_batch = 4
    reference = None

    def trial(batch, fused):
        torch.manual_seed(41)
        torch.cuda.reset_peak_memory_stats(dev)
        net = c.Nano1M(cfg).train().to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=3e-4, fused=fused, foreach=False)
        accum = global_batch // batch
        first, final, grad = None, None, None
        for step in range(3+updates):
            if step == 3:
                torch.cuda.synchronize(dev)
                start = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            total = 0.
            for j in range(accum):
                x, y = tokens.batch(step*global_batch+j*batch, batch, dev)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits, loss = net(x, targets=y)
                del logits
                total += loss.item() / accum
                (loss / accum).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True, foreach=False)
            if step == 0:
                first = total
                grad = torch.cat([p.grad.detach().flatten() for p in net.parameters()]).cpu()
            opt.step()
            final = total
        torch.cuda.synchronize(dev)
        seconds = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated(dev)
        if not math.isfinite(final):
            raise ValueError("Nonfinite profile loss")
        return dict(micro_batch=batch, accum=accum, fused=fused, first_loss=first,
                    final_loss=final, peak_allocated_bytes=peak, seconds=seconds,
                    targets_s=global_batch*updates*cfg.max_seq_len/seconds), grad

    results = []
    for batch, fused in [(1,False), (1,True), (2,True), (4,True), (2,False)]:
        gc.collect()
        torch.cuda.empty_cache()
        free = torch.cuda.mem_get_info(dev)[0]
        if free < 16*count + 27*cfg.max_seq_len*cfg.vocab_size*batch:
            results.append(dict(micro_batch=batch, fused=fused, skipped="VRAM headroom"))
            continue
        try:
            row, grad = trial(batch, fused)
        except torch.cuda.OutOfMemoryError:
            results.append(dict(micro_batch=batch,fused=fused,skipped="OOM"))
            continue
        if reference is None:
            reference = grad
        row["first_gradient_rel_l2"] = float(torch.linalg.vector_norm(grad-reference) /
                                               torch.linalg.vector_norm(reference))
        results.append(row)
        del grad
    return dict(device=torch.cuda.get_device_name(dev), data=m["files"]["train.npy"],
                torch=str(torch.__version__), precision="bf16", global_batch=global_batch,
                warmup=3, timed_updates=updates, trials=results)

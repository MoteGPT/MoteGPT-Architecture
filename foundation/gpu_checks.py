"""Real CUDA graph comparison and isolation checks; refuse CPU fallback."""
from __future__ import annotations

import statistics
import time
from pathlib import Path

import numpy as np
import torch

from .cuda_decode import CudaDecode
from .files import sha, write
from .runtime import Engine


@torch.no_grad()
def check_graph(bundle: Path, out: Path, device="cuda:0", repeats=5, steps=32):
    if torch.device(device).type != "cuda" or not torch.cuda.is_available():
        raise ValueError("This diagnostic requires CUDA")
    if not 3 <= repeats <= 40 or not 1 <= steps <= 128:
        raise ValueError("Expected 3..40 trials of 1..128 tokens")
    if out.exists():
        raise FileExistsError(out)
    engine = Engine(bundle, device)
    net = engine.model.requires_grad_(False)
    torch.cuda.synchronize(engine.device)
    begin = time.perf_counter()
    graph = CudaDecode(net)
    torch.cuda.synchronize(engine.device)
    capture = time.perf_counter() - begin
    rng = torch.Generator(device=engine.device).manual_seed(307)
    sizes = [x for x in (1,7,64,256,512,896) if x < engine.context-1]+[engine.context-1, 23]
    comparisons = []
    for n in sizes:
        ids = torch.randint(5,len(engine.codec.raw),(1,n),device=device,generator=rng)
        with graph.request() as slot:
            try:
                with graph.request():
                    raise AssertionError("Concurrent handle accepted")
            except RuntimeError as err:
                if "in use" not in str(err):
                    raise
            ref = net.last_logits(ids)
            torch.testing.assert_close(slot.prefill(ids),ref,atol=0,rtol=0)
            peak = 0.
            count = min(engine.context-n, min(steps,16))
            for _ in range(count):
                token = int(ref[0,0].argmax().item())
                ids = torch.cat((ids,ids.new_tensor([[token]])),dim=1)
                ref = net.last_logits(ids)
                got = slot.step(token)
                peak = max(peak,float((got-ref).abs().max()))
                torch.testing.assert_close(got,ref,atol=3e-5,rtol=2e-5)
                if not torch.equal(got.argmax(-1),ref.argmax(-1)):
                    raise RuntimeError(f"Different greedy prediction after prefix {n}")
            if n==engine.context-1:
                try:
                    slot.step(10)
                except ValueError:
                    pass
                else:
                    raise RuntimeError("Graph ignored context boundary")
        if graph.kv.count_nonzero().item():
            raise RuntimeError("KV data survived request")
        comparisons.append({"input":n,"tokens":count,"max_abs_error":peak})

    def run(prefix, fast):
        predicted = []
        torch.cuda.synchronize(engine.device)
        started = time.perf_counter()
        if fast:
            with graph.request() as slot:
                scores = slot.prefill(prefix)
                first = int(scores.argmax().item())
                ready = time.perf_counter()
                predicted.append(first)
                for _ in range(steps):
                    predicted.append(int(slot.step(predicted[-1]).argmax().item()))
                finish = time.perf_counter()
        else:
            cache = net.new_cache()
            scores = net.last_logits(prefix,cache)
            first = int(scores.argmax().item())
            ready = time.perf_counter()
            predicted.append(first)
            for i in range(steps):
                token = prefix.new_tensor([[predicted[-1]]])
                scores = net.last_logits(token, cache, prefix.size(1)+i)
                predicted.append(int(scores.argmax().item()))
            finish = time.perf_counter()
            net.clear_cache(cache)
        return predicted, (ready-started)*1000, steps/(finish-ready)

    rows=[]
    for n in (64,256,512,896):
        if n+steps > engine.context:
            continue
        prompt = torch.randint(5,len(engine.codec.raw),(1,n),device=device,generator=rng)
        values = {True:[],False:[]}
        for j in range(repeats+1):
            pair = {}
            for fast in ((True,False) if j%2 else (False,True)):
                torch.cuda.reset_peak_memory_stats(engine.device)
                seq,ttft,rate = run(prompt,fast)
                pair[fast] = seq
                if j:
                    values[fast].append((ttft,rate,torch.cuda.max_memory_allocated(engine.device)))
            if pair[True]!=pair[False]:
                raise RuntimeError(f"Graph changed greedy trajectory at input length {n}")
        row = {"input":n}
        for fast, samples in values.items():
            lat, rates, peaks = zip(*samples)
            row["graph" if fast else "eager"] = {
                "ttft_p50_ms":statistics.median(lat),"ttft_p95_ms":float(np.percentile(lat,95)),
                "tps_p50":statistics.median(rates), "peak_mib":max(peaks)/(1024**2)}
        row["speedup"]=row["graph"]["tps_p50"]/row["eager"]["tps_p50"]
        rows.append(row)
    report = {"device":torch.cuda.get_device_name(engine.device), "precision":"fp32",
              "bundle":sha(bundle/"manifest.json"),"capture_s":capture,
              "repeats":repeats,"steps":steps, "parity":comparisons,"timing":rows,
              "scope":"Paired CUDA greedy decode with argmax and host readback, fixed token budget, no EOS, no tokenization or HTTP. Both timings include the resident graph in memory."}
    out.parent.mkdir(exist_ok=True,parents=True)
    write(out,report)
    return report

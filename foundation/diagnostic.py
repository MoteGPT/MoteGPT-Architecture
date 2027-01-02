"""Independent short-generation probes plus held-out losses. Never use as training input."""
from collections import Counter
import json
import re
from pathlib import Path
import statistics
import time

import numpy as np
import torch

from tools import cloud_train as c

from .corpus import norm, verify_data
from .files import ROOT, sha, write
from .runtime import Engine, VOCAB


@torch.no_grad()
def language_losses(engine, data, batch=2):
    """Fixed order, complete validation windows, identical scoring mask across models."""
    info = verify_data(data)
    if (engine.manifest["files"][VOCAB] != info["files"][VOCAB]
            or engine.manifest["profile"] != info["profile"]):
        raise ValueError("Compare only with matching data and vocabulary")
    result = {}
    for key in ("validation","validation-ru","validation-en"):
        name = f"{key}.npy"
        if name not in info["files"]:
            continue
        mask = data/f"{key}.mask.npy" if info["task"]=="sft" else None
        tokens = c.Tokens(data/name,engine.model.cfg.vocab_size,engine.context,mask=mask)
        total,n = 0.,0
        for start in range(0,tokens.rows,batch):
            count = min(batch,tokens.rows-start)
            x,y = tokens.batch(start,count,engine.device)
            target_count = tokens.targets(start,count)
            logits,loss = engine.model(x,targets=y)
            total += loss.item()*target_count
            n += target_count
            del logits,loss
        result[key]={"targets":n,"mean_nll":total/n}
    return result


def repeat4(text):
    words = norm(text).split()
    quads = [tuple(words[j:j+4]) for j in range(len(words)-3)]
    return max(Counter(quads).values(),default=0) >= 3


def diagnose(bundle: Path, data: Path, masked: Path, out: Path, device="cuda:0", limit=64, cuda_graph=False):
    if out.exists():
        raise FileExistsError(out)
    engine = Engine(bundle,device,cuda_graph=cuda_graph)
    probes = ROOT/"examples/diagnostic.jsonl"
    samples = [json.loads(line) for line in probes.read_text("utf8").splitlines()]
    result = dict(bundle=sha(bundle/"manifest.json"),device=device,limit=limit,cuda_graph=cuda_graph,
                  validation_sha=sha(data/"manifest.json"), masked_sha=sha(masked/"manifest.json"),
                  probes=sha(probes), dense=language_losses(engine,data),
                  assistant=language_losses(engine,masked))
    records = []
    for item in samples:
        reply = engine.generate(item["messages"],limit)
        expected = item["expected"]
        records.append(dict(**item, response=reply.content,finish=reply.finish, tokens=reply.generated_tokens,
                            rejected=reply.rejected, repeats=repeat4(reply.content),
                            character_loop=bool(re.search(r"(\S{1,4})\1{5,}",reply.content)),
                            exact=None if expected is None else reply.content.strip()==expected))
    result.update(repeated=sum(r["repeats"] for r in records),
                  character_loops=sum(r["character_loop"] for r in records),
                  empty=sum(not r["response"].strip() for r in records),
                  limit_hits=sum(r["finish"]=="length" for r in records),
                  exact=sum(r["exact"] is True for r in records),
                  graded=sum(r["exact"] is not None for r in records),
                  total=len(records))
    out.parent.mkdir(parents=True,exist_ok=True)
    write(out,{**result,"responses":records})
    return result


@torch.no_grad()
def benchmark(bundle, data, out, device="cuda:0", repeats=7, length=16):
    """Fixed validation token replay. Same inputs for cached and full-prefix logits."""
    if out.exists():
        raise FileExistsError(out)
    if not 3 <= repeats <= 100 or not 2 <= length <= 128:
        raise ValueError("Use 3..100 repeats, 2..128 generated positions")
    info = verify_data(data)
    load_start = time.perf_counter()
    engine = Engine(bundle,device)
    net = engine.model
    gpu = getattr(torch, engine.device.type) if engine.device.type in ("cuda", "xpu") else None
    if gpu:
        gpu.synchronize(engine.device)
    load_seconds = time.perf_counter()-load_start
    if info["files"][VOCAB] != engine.manifest["files"][VOCAB] or info["task"] != "pretrain":
        raise ValueError("Need matching dense validation data")
    tokens = torch.from_numpy(np.load(data/"validation.npy",allow_pickle=False).astype(np.int64)).to(device)
    lengths = [x for x in (64,256,512,896,1920) if x+length<=engine.context]
    if not lengths or len(tokens)<max(lengths)+length:
        raise ValueError("Insufficient replay context")
    def run(size, cached):
        kv = net.new_cache() if cached else None
        selected = []
        start = time.perf_counter()
        for i in range(length):
            pos = size+i-1 if cached and i else 0
            x = tokens[pos:size+i].unsqueeze(0)
            logits = net.last_logits(x,kv,pos)
            selected.append(int(logits[0,0].argmax().item()))
            if i==0:
                first = time.perf_counter()
        end = time.perf_counter()
        if cached:
            net.clear_cache(kv)
        return (first-start)*1000,(length-1)/(end-first),selected

    rows = []
    for size in lengths:
        initial = [run(size,cached) for cached in (True,False)]
        mismatches = sum(x!=y for x,y in zip(initial[0][2],initial[1][2]))
        for cached in (True,False):
            if gpu:
                gpu.reset_peak_memory_stats(engine.device)
            trials = [run(size,cached) for _ in range(repeats)]
            times = [r[0] for r in trials]
            rates = [r[1] for r in trials]
            rows.append(dict(input_tokens=size, cache=cached, ttft_ms_p50=statistics.median(times),
                             ttft_ms_p95=float(np.percentile(times,95)), decode_tps_p50=statistics.median(rates),
                             peak_allocated_mib=gpu.max_memory_allocated(engine.device)/2**20 if gpu else None,
                             cache_argmax_mismatches=mismatches))
    result = dict(device=gpu.get_device_name(engine.device) if gpu else "cpu",precision="fp32",
                  scope="Fixed validation replay, forward + argmax + host readback. Excludes HTTP and tokenization.",
                  bundle=sha(bundle/"manifest.json"),weights_load_seconds=load_seconds,
                  repeats=repeats,decode_positions=length,validation=info["files"]["validation.npy"],rows=rows)
    out.parent.mkdir(parents=True,exist_ok=True)
    write(out,result)
    return result

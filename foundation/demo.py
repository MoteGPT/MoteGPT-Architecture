"""Reproducible training path from real text to a fresh-process chat bundle."""
import json
from pathlib import Path
import subprocess
import sys
import time

import torch

from .corpus import prepare
from .files import ROOT, sha, write
from .runtime import Engine, export
from .training import resume_run, train


def _equal(left, right):
    if type(left) is not type(right):
        return False
    if isinstance(left, torch.Tensor):
        return torch.equal(left, right)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_equal(left[k],right[k]) for k in left)
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(_equal(a,b) for a,b in zip(left,right))
    return left == right


def demo(out: Path, steps=240, device="cuda:0"):
    if not 10 <= steps <= 5000:
        raise ValueError("Demo steps must be between 10 and 5000")
    started = time.perf_counter()
    out = out.resolve()
    out.mkdir(exist_ok=False, parents=True)
    seed_data = ROOT/"examples/foundation-mini.jsonl"
    data, masked = out/"data", out/"masked"
    ref, split, tune = out/"continuous", out/"split", out/"tune"
    base, bundle = out/"initial", out/"bundle"
    print("1/4  RU/EN · ByteLevel BPE", file=sys.stderr)
    info = prepare(seed_data, data, "tiny")
    prepare(seed_data, masked, "tiny", sft_from=data)
    print("2/4  AdamW · 3 updates vs 1 + resume + 2", file=sys.stderr)
    recipe = dict(batch=2, accum=2, every=1, warmup=1, horizon=3, verbose=False, device=device)
    direct = train(data,ref,3,**recipe)
    train(data,split,1,**recipe)
    marker = split/"latest.pt.STOP"
    marker.touch(exist_ok=False)
    try:
        # A stale STOP marker must never cause another optimizer update on resume.
        before = sha(split/"latest.pt")
        try:
            resume_run(data,split,3,verbose=False)
        except ValueError as exc:
            if "STOP" not in str(exc):
                raise
        else:
            raise RuntimeError("Resume ignored STOP")
        if before != sha(split/"latest.pt"):
            raise RuntimeError("STOP changed the checkpoint")
    finally:
        marker.unlink()
    resumed = resume_run(data,split,3,verbose=False)
    a, b = [torch.load(d/"latest.pt", weights_only=True,map_location=device) for d in (ref,split)]
    if not _equal(a,b) or direct["validation_loss"] != resumed["validation_loss"]:
        raise RuntimeError(f"{device} resume is not exact")
    del a,b
    export(split/"latest.pt", data, base, device)
    print("3/4  Controlled memorization · masked assistant loss", file=sys.stderr)
    result = train(masked,tune,steps,batch=8,lr=.003,horizon=steps,warmup=min(10, steps//3),
                   init=base, every=max(1,steps//4),verbose=False,device=device)
    # This fixture deliberately demonstrates memorization. Do not select a release by this.
    export(tune/"latest.pt",masked,bundle,device)
    print("4/4  Fresh-process verification · greedy cache parity",file=sys.stderr)
    child = subprocess.run([sys.executable,"-B","-X","utf8","-m","foundation","verify",
                            "--bundle",str(bundle),"--data",str(masked),
                            "--checkpoint",str(tune/"latest.pt"),"--device",device],
                           cwd=ROOT, capture_output=True, encoding="utf8", timeout=180,check=False)
    if child.returncode:
        raise RuntimeError(child.stderr[-2000:])
    check = json.loads(child.stdout)
    engine = Engine(bundle,device)
    prompts = ["Привет!", "Кто ты?", "Спасибо!", "Hello!", "Сколько минут в часе?"]
    pairs = {row["messages"][0]["content"]:row["messages"][1]["content"] for row in
             map(json.loads, seed_data.read_text("utf8").splitlines()) if row["split"]=="train"}
    samples = []
    for q in prompts:
        req = [{"role":"user","content":q}]
        a, b = [engine.generate(req, limit=64, cache=cache) for cache in (True,False)]
        if (a.content,a.finish) != (b.content,b.finish):
            raise RuntimeError("Cache mismatch")
        samples.append({"question":q,"reply":a.content,"exact":a.content == pairs[q] and a.finish=="eos"})
    report = {"device":device,"scope":"Engineering fixture only. In-training examples, no quality claim.",
              "parameters":engine.manifest["parameters"], "active_ids":info["active_ids"],
              "resume_equal":True, "stop_refused":True, "cached_text_equal":True,
              "verification":check, "recalled":sum(x["exact"] for x in samples),
              "samples":samples, "supervised_tokens":result["processed_target_tokens"],
              "elapsed_seconds":time.perf_counter()-started, "bundle":str(bundle)}
    write(out/"demo.json",report)
    return report

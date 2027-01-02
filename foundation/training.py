"""Persist a portable training recipe and journal around the shared native trainer."""
from __future__ import annotations

import io
import json
import platform
import shutil
import sys
import time
from contextlib import contextmanager, redirect_stdout
from pathlib import Path

from tools import cloud_train as c

from .corpus import verify_data
from .files import publish, read, sha, write
from .runtime import VOCAB, WEIGHTS, geometry, validate_bundle

RECORDED = ("device", "precision", "lr", "batch", "accum", "every", "horizon", "warmup",
            "seed", "val_batches", "fused", "checkpointing", "ddp", "threads")


class Journal(io.TextIOBase):
    def __init__(self, stream, verbose):
        self.stream = stream
        self.verbose = verbose
        self.buf = ""
        self.result = None

    def write(self, s):
        self.buf += s
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            item = json.loads(line)
            self.stream.write(line+"\n")
            self.stream.flush()
            if item["event"] == "result":
                self.result = item
            if self.verbose and (item["event"] != "step" or item["step"] % 25 == 0):
                print(line, file=sys.stderr, flush=True)
        return len(s)


def make_recipe(data, *, device="cpu", precision="fp32", lr=.001, batch=1, accum=1,
                every=100, horizon=0, warmup=0, seed=41, val_batches=10000, init=None,
                fused=False, checkpointing=False, ddp=False, threads=1, fast=False):
    m = verify_data(data)
    if m["task"] == "sft" and not init:
        raise ValueError("SFT requires a verified initial bundle")
    if init:
        base, _ = validate_bundle(init)
        if base["profile"] != m["profile"] or base["files"][VOCAB] != m["files"][VOCAB]:
            raise ValueError("Initial model does not match profile and tokenizer")
        if m["task"] == "sft" and base["data_sha256"] != m["parent"]:
            raise ValueError("SFT must start from the matching pretraining release")
    return {
        "schema": "mote-run-1", "profile": m["profile"], "task": m["task"], "device": device,
        "fast": fast, "fast_sha": sha(Path(c.__file__).with_name("gpu_training.py")) if fast else None,
        **({"depth_sha": sha(Path(c.depth.__file__))} if m["shape"].get("passes", 1) > 1 else {}),
        "precision": precision, "lr": lr, "batch": batch, "accum": accum, "every": every,
        "horizon": horizon, "warmup": warmup, "seed": seed, "val_batches": val_batches,
        "fused": fused, "checkpointing": checkpointing, "ddp": ddp, "threads": threads,
        "dataset_sha": sha(data/"manifest.json"),
        "init_sha": sha(init/WEIGHTS) if init else None,
        "trainer_sha": sha(Path(c.__file__)), "policy_sha": sha(Path(c.policy.__file__)),
        "native_sha": sha(c.NATIVE/"model.py"), "python": platform.python_version(),
        "torch": str(c.torch.__version__), "numpy": c.np.__version__,
    }


@contextmanager
def memory_limit(config, rank, fraction):
    if fraction is None:
        yield
        return
    if not 0 < fraction <= 1 or not config.device.startswith("cuda"):
        raise ValueError("Use a VRAM fraction in (0,1] with a CUDA device")
    device = c.select_device(config, rank)
    previous = c.torch.cuda.get_per_process_memory_fraction(device)
    c.torch.cuda.set_per_process_memory_fraction(fraction, device)
    try:
        yield
    finally:
        c.torch.cuda.set_per_process_memory_fraction(previous, device)


def train(data: Path, out: Path, steps: int, *, resume=False, verbose=True, vram_fraction=None, **kwargs):
    started = time.perf_counter()
    init = kwargs.get("init")
    recipe = make_recipe(data, **kwargs)
    m = read(data/"manifest.json")
    r = recipe
    checkpoint = out/"latest.pt"
    args = ["--train",str(data/"train.npy"),"--validation",str(data/"validation.npy"),
            "--dataset-manifest",str(data/"manifest.json"),"--checkpoint",str(checkpoint),
            "--steps",str(steps),"--shuffle","--keep-previous"]
    options = dict(**m["shape"], device=r["device"], precision=r["precision"], lr=r["lr"],
                   micro_batch=r["batch"], accum=r["accum"], save_every=r["every"],
                   eval_every=r["every"], val_batches=r["val_batches"], seed=r["seed"],
                   schedule_steps=r["horizon"], warmup=r["warmup"], threads=r["threads"])
    for k, v in options.items():
        args.extend(["--"+k.replace("_","-"), str(v)])
    for flag, enabled in (("--resume",resume),("--ddp",r["ddp"]),("--fused-adamw",r["fused"]),
                          ("--activation-checkpoint",r["checkpointing"]),("--fast",r["fast"])):
        if enabled:
            args.append(flag)
    if init:
        args.extend(["--init-weights", str(init/WEIGHTS)])
    if m["task"] == "sft":
        args.extend(["--train-mask",str(data/"train.mask.npy"),
                     "--validation-mask",str(data/"validation.mask.npy")])
    config = c.parser().parse_args(args)
    c.validate_args(config)
    rank, world = c.topology(config)
    with memory_limit(config, rank, vram_fraction):
        return _execute(config, rank, world, out, resume, r, verbose, started, vram_fraction)


def _execute(config, rank, world, out, resume, r, verbose, started, vram_fraction):
    if not rank:
        if resume:
            if read(out/"recipe.json") != r:
                raise ValueError("Run recipe changed. Use the same environment, dataset and settings.")
            if (out/"latest.pt.STOP").exists():
                raise ValueError("Remove your latest.pt.STOP marker before resuming")
        else:
            out.mkdir(parents=True, exist_ok=False)
            write(out/"recipe.json", r)
        with (out/"events.jsonl").open("a", encoding="utf8") as file:
            log = Journal(file, verbose)
            with redirect_stdout(log):
                c.run(config)
            result = log.result
        wall = time.perf_counter()-started
        result.update(invocation_seconds=wall, world_size=world, vram_fraction=vram_fraction)
        write(out/"result.json", result)
        return result
    c.run(config)
    return None


def resume_run(data: Path, out: Path, steps: int, *, init=None, verbose=True, vram_fraction=None):
    r = read(out/"recipe.json")
    return train(data, out, steps, resume=True, init=init, verbose=verbose, vram_fraction=vram_fraction,
                  fast=r.get("fast", False), **{k:r[k] for k in RECORDED})


def recover(data: Path, run: Path, out: Path, init=None):
    """Fork a trusted previous checkpoint. Never overwrite the failed run or mark it complete."""
    if not run.is_dir():
        raise FileNotFoundError(run)
    with c.locked_checkpoint(run/"latest.pt"):
        r = read(run/"recipe.json")
        if r != make_recipe(data, init=init, fast=r.get("fast", False), **{k:r[k] for k in RECORDED}):
            raise ValueError("Recovery requires the original training recipe")
        previous = run/"latest.previous.pt"
        cfg, count = geometry(r["profile"])
        if previous.is_symlink() or previous.stat().st_size>16*count+64*c.MIB:
            raise ValueError("Invalid previous snapshot")
        with publish(out) as stage:
            target = stage/"latest.pt"
            shutil.copyfile(previous,target)
            digest = sha(target)
            if digest!=sha(previous):
                raise ValueError("Recovery copy changed")
            state = c.torch.load(target,weights_only=True,map_location="cpu",mmap=True)
            identity = state["identity"]
            if (identity["model"]!=cfg.to_dict() or identity["dataset_sha"]!=r["dataset_sha"]
                    or identity["params"]!=count or identity["initial_sha"]!=r["init_sha"]
                    or identity.get("fast_sha")!=r["fast_sha"]
                    or identity["runner_sha"]!=r["trainer_sha"] or identity["policy_sha"]!=r["policy_sha"]):
                raise ValueError("Previous checkpoint identity differs")
            model = c.depth.install(c.Nano1M(cfg)).to(r["device"])
            c.verify_state(state["model"],model)
            if set(state["optimizer"]["state"]) != set(range(len(list(model.parameters())))):
                raise ValueError("Missing optimizer moments")
            step = state["step"]
            if type(step) is not int or step < 1:
                raise ValueError("Invalid recovery step")
            del state, model
            write(stage/"recipe.json",r)
            summary = {"step":step,"sha256":digest,"source":"latest.previous.pt",
                       "status":"staged; full optimizer and device checks occur on resume"}
            write(stage/"recovery.json",summary)
    return summary

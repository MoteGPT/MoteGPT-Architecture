"""Portable single-node, full-parameter MoteGPT pretraining on local token IDs.

Example (CPU smoke; make train.npy and val.npy separately, 1D integer arrays):
  python tools/cloud_train.py --device cpu --precision fp32 --train train.npy \
      --validation val.npy --checkpoint checkpoints/native.pt --steps 2
CUDA and ROCm both use torch's cuda device API. No provider API, downloads,
PEFT, automatic device migration, sharding, or multi-node launch.
Explicit torchrun --nproc-per-node=N ... --ddp selects replicated DDP.
Ranks must be trusted, co-located and share the checkpoint filesystem.
Collective timeout includes rank-zero checkpoint/validation delays (default 120s). This is
the native Nano1M reference graph with configurable geometry, not a proof
of throughput or memory feasibility for billion-parameter models.
CPU mode has no automatic RAM admission guard; choose small geometry.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
import weakref

import numpy as np
import torch

NATIVE = Path(__file__).resolve().parents[1] / "modules" / "MoteGPT-Native"
sys.path.insert(0, str(NATIVE))
from model import ModelConfig, Nano1M

MIB = 1024**2
SCAN = 1 << 20


def file_identity(path):
    s = path.stat()
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


def digest(path):
    before = file_identity(path)
    with path.open("rb") as f:
        out = hashlib.file_digest(f, "sha256").hexdigest()
    if before != file_identity(path):
        raise ValueError(f"File changed while hashing: {path.name}")
    return out


class Tokens:
    """Read-only mmap; never load the whole corpus or an epoch permutation."""
    def __init__(self, path, vocab, context):
        self.path = Path(path).resolve(strict=True)
        if self.path.suffix.lower() != ".npy" or not self.path.is_file():
            raise ValueError("Token input must be an ordinary .npy file")
        self.identity = file_identity(self.path)
        self.sha = digest(self.path)
        self.data = np.load(self.path, mmap_mode="r", allow_pickle=False, max_header_size=4096)
        if isinstance(self.data, np.lib.npyio.NpzFile):
            self.data.close()
            raise ValueError("NPZ archives are not token NPY arrays")
        if (not isinstance(self.data, np.memmap) or self.data.ndim != 1
                or self.data.dtype.kind not in "iu" or self.data.dtype.itemsize not in (2, 4, 8)):
            raise ValueError("Expected 1D int16/int32/int64 or unsigned counterpart")
        if self.data.offset + self.data.nbytes != self.identity[2]:
            raise ValueError("Unexpected NPY trailing bytes")
        self.context = context
        self.rows = (len(self.data) - 1) // context
        if self.rows < 1:
            raise ValueError("Data too short for context+1 IDs")
        canonical = hashlib.sha256()
        for i in range(0, len(self.data), SCAN):
            part = self.data[i:i+SCAN]
            if int(part.min()) < 0 or int(part.max()) >= vocab:
                raise ValueError("Token outside configured vocabulary")
            canonical.update(np.asarray(part,dtype="<i8").tobytes())
        self.token_sha = canonical.hexdigest()
        self.unchanged()

    def unchanged(self):
        if self.identity != file_identity(self.path):
            raise ValueError("Dataset changed during run")

    def batch(self, start, count, device):
        # Wrap by rows; adjacent windows share one target/input boundary only.
        offsets = ((np.arange(count, dtype=np.int64) + (start % self.rows)) % self.rows) * self.context
        ids = np.asarray(self.data[offsets[:, None] + np.arange(self.context + 1)], dtype=np.int64)
        return torch.from_numpy(ids[:, :-1].copy()).to(device), torch.from_numpy(ids[:, 1:].copy()).to(device)


def enable_activation_checkpoint(model):
    """Checkpoint only native decoder blocks, without replacing parameters."""
    from torch.utils.checkpoint import checkpoint
    def make_forward(block):
        original = type(block).forward
        owner_ref = weakref.ref(block)
        # Avoid registering another module or altering the state_dict; inference
        # stays on native forward, and training recomputes only each block.
        def forward(x, x0, cos, sin, cache=None):
            owner = owner_ref()
            if owner is None:
                raise RuntimeError("Expired activation-checkpoint block")
            if owner.training and torch.is_grad_enabled():
                if cache is not None:
                    raise ValueError("Activation checkpointing cannot reuse an inference cache")
                return checkpoint(original, owner, x, x0, cos, sin, use_reentrant=False,
                                  preserve_rng_state=True)
            return original(owner, x, x0, cos, sin, cache=cache)
        return forward
    for block in model.blocks:
        if 'forward' in vars(block):
            raise ValueError("Native block forward already overridden")
        block.forward = make_forward(block)
    return model


def geometry(a):
    if not (16 <= a.width <= 8192 and 1 <= a.layers <= 128 and
            1 <= a.kv_heads <= a.heads <= 128 and a.heads % a.kv_heads == 0
            and a.width % a.heads == 0 and a.width // a.heads % 2 == 0
            and 16 <= a.vocab <= 262144 and 16 <= a.ff <= 32768
            and 2 <= a.context <= 16384):
        raise ValueError("Invalid native geometry (even head dimension required)")
    cfg = ModelConfig(vocab_size=a.vocab, d_model=a.width, n_layer=a.layers,
        n_head=a.heads, n_kv_head=a.kv_heads, head_dim=a.width//a.heads,
        d_ff=a.ff, max_seq_len=a.context)
    # Embedding + Q/O + K/V + ReLU-square MLP + two residual scalars/block.
    count = a.vocab*a.width + a.layers*(2*a.width*a.width +
        2*a.width*a.kv_heads*cfg.head_dim + 2*a.width*a.ff + 2)
    if count > 3_500_000_000:
        raise ValueError("Parameter count exceeds this entry point's 3.5B guard")
    return cfg, count


def select_device(a, rank=0):
    if a.device == "cpu":
        if a.precision != "fp32":
            raise ValueError("CPU reference path supports FP32 only")
        return torch.device("cpu")
    if a.device != "cuda" and not (a.device.startswith("cuda:") and a.device[5:].isdigit()):
        raise ValueError("Explicit --device cpu, cuda, or cuda:N required")
    if not torch.cuda.is_available():
        raise ValueError("Requested CUDA/ROCm is unavailable; no CPU fallback")
    index = rank if a.device == "cuda" else int(a.device[5:])
    if index >= torch.cuda.device_count():
        raise ValueError("CUDA/ROCm device index unavailable")
    torch.cuda.set_device(index)
    if a.precision == "bf16" and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise ValueError("Native BF16 not supported; choose FP16 or FP32 explicitly")
    return torch.device("cuda", index)


def validate_args(a):
    if not (1 <= a.steps <= 10**7 and 1 <= a.micro_batch <= 1024
            and 1 <= a.accum <= 4096 and 1 <= a.threads <= 64
            and 0 <= a.seed < 2**31 and 1 <= a.save_every <= 10**9
            and 1 <= a.val_batches <= 10000 and 30 <= a.collective_timeout <= 3600 and 0 < a.lr <= .1
            and math.isfinite(a.lr)):
        raise ValueError("Invalid training bounds")
    if a.micro_batch * a.context > 262144:
        raise ValueError("Microbatch exceeds 262144 token safety guard")


def amp(device, precision):
    if precision == "fp32":
        return nullcontext()
    return torch.autocast(device_type=device.type,
        dtype=torch.bfloat16 if precision == "bf16" else torch.float16)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def emit(**fields):
    print(json.dumps(fields, allow_nan=False, sort_keys=True), flush=True)


def atomic_save(path, payload):
    fd, temp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as file:
            torch.save(payload, file)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temp, path)
        if os.name == "posix":
            parent_fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(parent_fd)
            finally:
                os.close(parent_fd)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


@contextmanager
def locked_checkpoint(path):
    if path.suffix.lower() != ".pt" or path.is_symlink():
        raise ValueError("Checkpoint must be a non-symlink .pt path")
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_suffix(path.suffix + ".lock")
    fd = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.close(fd)
        yield
    finally:
        lock.unlink()


def verify_state(saved, model):
    actual = model.state_dict()
    if not isinstance(saved, dict) or set(actual) != set(saved):
        raise ValueError("Checkpoint tensor keys differ")
    for k, t in actual.items():
        s = saved[k]
        if (not isinstance(s, torch.Tensor) or s.shape != t.shape or s.dtype != t.dtype
                or not torch.isfinite(s).all().item()):
            raise ValueError(f"Invalid checkpoint weight: {k}")


def restore(path, identity, model, opt, scaler, params):
    # weights_only forbids arbitrary pickle globals; it is not a security sandbox.
    # Resume local trusted checkpoints only; also bound file size before loading.
    if path.stat().st_size > 16*params + 64*MIB:
        raise ValueError("Checkpoint exceeds expected size")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(saved, dict) or set(saved) != {"identity", "step", "model", "optimizer", "scaler"}:
        raise ValueError("Invalid checkpoint schema")
    if saved["identity"] != identity or type(saved["step"]) is not int or saved["step"] < 1:
        raise ValueError("Checkpoint run identity differs")
    verify_state(saved["model"], model)
    state = saved["optimizer"]
    ref = opt.state_dict()
    if not isinstance(state, dict) or set(state) != {"state", "param_groups"} or state["param_groups"] != ref["param_groups"]:
        raise ValueError("Checkpoint optimizer configuration differs")
    names = ref["param_groups"][0]["params"]
    if set(state["state"]) != set(names):
        raise ValueError("Checkpoint AdamW state missing or unexpected")
    for k, p in zip(names, model.parameters()):
        row = state["state"][k]
        if not isinstance(row, dict) or set(row) != {"step", "exp_avg", "exp_avg_sq"}:
            raise ValueError("Invalid checkpoint AdamW state")
        for key in ("exp_avg", "exp_avg_sq"):
            t = row[key]
            if (not isinstance(t, torch.Tensor) or t.dtype != p.dtype or t.shape != p.shape
                    or not torch.isfinite(t).all().item()):
                raise ValueError("Invalid checkpoint AdamW moment")
            if key == "exp_avg_sq" and (t < 0).any().item():
                raise ValueError("Negative checkpoint AdamW second moment")
        t = row["step"]
        if not isinstance(t, torch.Tensor) or t.numel() != 1 or t.item() != saved["step"]:
            raise ValueError("Checkpoint AdamW step differs")
    model.load_state_dict(saved["model"], strict=True)
    opt.load_state_dict(state)
    scaler.load_state_dict(saved["scaler"])
    return saved["step"]


@torch.no_grad()
def evaluate(model, data, device, a):
    model.eval()
    total, n = 0., 0
    count = min(data.rows, a.val_batches*a.micro_batch)
    try:
        for i in range(0, count, a.micro_batch):
            x, y = data.batch(i, min(a.micro_batch, count-i), device)
            with amp(device, a.precision):
                logits, loss = model(x, targets=y)
            del logits
            tokens = y.numel()
            total += loss.item()*tokens
            n += tokens
            del x, y, loss
        if not math.isfinite(total):
            raise ValueError("Nonfinite validation")
        return total/n, n
    finally:
        model.train()


def topology(a):
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_world = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if not a.ddp:
        if (world, local_world, rank, local_rank) != (1, 1, 0, 0):
            raise ValueError("Multiple ranks require explicit --ddp")
        return 0, 1
    if not (2 <= world <= 8 and local_world == world and rank == local_rank
            and 0 <= rank < world and a.device in ("cpu", "cuda")
            and "MASTER_ADDR" in os.environ and "MASTER_PORT" in os.environ):
        raise ValueError("DDP requires single-node torchrun, 2–8 local ranks, bare --device cpu or cuda")
    return rank, world


def peer_objects(dist, value, world):
    if dist is None:
        return [value]
    out = [None] * world
    dist.all_gather_object(out, value)
    return out


def root_call(dist, rank, fn):
    """Broadcast rank-zero success/failure before peers continue collectives."""
    result = None
    if rank == 0:
        try:
            result = (True, fn())
        except Exception as exc:
            result = (False, f"{type(exc).__name__}: {exc}")
    if dist is not None:
        box = [result]
        dist.broadcast_object_list(box, src=0)
        result = box[0]
    if not result[0]:
        raise RuntimeError(result[1])
    return result[1]


@contextmanager
def shared_lock(path, dist, rank):
    if dist is None:
        with locked_checkpoint(path):
            yield
        return
    lock = locked_checkpoint(path) if rank == 0 else None
    entered = False
    def acquire():
        nonlocal entered
        lock.__enter__()
        entered = True
    try:
        root_call(dist, rank, acquire)
        yield
    finally:
        if entered:
            lock.__exit__(None, None, None)


def run(a):
    validate_args(a)
    rank, world = topology(a)
    cfg, count = geometry(a)
    device = select_device(a, rank)
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    dist = None
    if a.ddp:
        dist = torch.distributed
        backend = "gloo" if device.type == "cpu" else "nccl"
        if not dist.is_available() or not (dist.is_gloo_available() if backend=="gloo" else dist.is_nccl_available()):
            raise ValueError(f"{backend} unavailable in this torch build; no backend fallback")
        if device.type=="cuda" and torch.cuda.device_count() < world:
            raise ValueError("DDP local GPU count below world size")
        if dist.is_initialized():
            raise ValueError("Do not nest this runner in an existing process group")
        dist.init_process_group(backend=backend, timeout=timedelta(seconds=a.collective_timeout))
    try:
        _run(a, cfg, count, device, rank, world, dist)
    finally:
        if dist is not None and dist.is_initialized():
            dist.destroy_process_group()


def _run(a, cfg, count, device, rank, world, dist):
    free_start = None
    if device.type == "cuda":
        # Conservative persistent-state/logits estimate, NOT a peak-memory prediction.
        lower = 16*count + 4*a.micro_batch*a.context*a.vocab
        free, capacity = torch.cuda.mem_get_info(device)
        free_start = {"free_start_bytes":free, "capacity_bytes":capacity}
        if lower > free*.9:
            raise ValueError("Full AdamW state/logit estimate exceeds 90% of free VRAM; reduce geometry or use another stack")
        torch.cuda.reset_peak_memory_stats(device)
    train = Tokens(a.train, a.vocab, a.context)
    val = Tokens(a.validation, a.vocab, a.context)
    if os.path.samefile(train.path, val.path) or train.sha == val.sha or train.token_sha == val.token_sha:
        raise ValueError("Train and validation corpus must be distinct files/content")
    if dist is not None and train.rows < world*a.micro_batch*a.accum:
        raise ValueError("Need at least one global update of distinct token rows for DDP")
    checkpoint = Path(a.checkpoint).absolute()
    if checkpoint.resolve() in (train.path, val.path):
        raise ValueError("Checkpoint overlaps dataset")
    identity = {"schema": 1, "model": cfg.to_dict(), "params": count,
        "native_sha": digest(NATIVE / "model.py"), "runner_sha": digest(Path(__file__)),
        "train_sha": train.sha, "validation_sha": val.sha, "seed": a.seed,
        "device": str(device) if dist is None else a.device, "precision": a.precision, "micro_batch": a.micro_batch,
        "accum": a.accum, "threads": a.threads, "lr": a.lr,
        "activation_checkpoint": a.activation_checkpoint,
        "torch": str(torch.__version__), "cuda": torch.version.cuda, "hip": torch.version.hip}
    if dist is not None:
        identity["world_size"] = world
        identity["backend"] = dist.get_backend()
        if device.type=="cuda":
            identity["gpu"] = peer_objects(dist, torch.cuda.get_device_name(device), world)
        signatures = peer_objects(dist, (identity, str(checkpoint.resolve()), a.steps,
                                    a.resume, a.save_every, a.val_batches, a.collective_timeout), world)
        if any(s != signatures[0] for s in signatures):
            raise ValueError("DDP ranks disagree on run identity/settings/output")
    elif device.type == "cuda":
        identity["gpu"] = torch.cuda.get_device_name(device)
    with shared_lock(checkpoint, dist, rank):
        if checkpoint.exists() != a.resume:
            raise ValueError("Use --resume only with an existing trusted checkpoint; never overwrite a fresh run")
        model = Nano1M(cfg).to(device)
        if a.activation_checkpoint:
            enable_activation_checkpoint(model)
        if model.num_params() != count:
            raise RuntimeError("Parameter count formula differs from native graph")
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, foreach=False, fused=False)
        scaler = torch.amp.GradScaler("cuda", init_scale=1024., enabled=a.precision == "fp16")
        start = restore(checkpoint, identity, model, opt, scaler, count) if a.resume else 0
        if start >= a.steps:
            raise ValueError("--steps must be greater than checkpoint's completed steps")
        wrapped = model if dist is None else torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[device.index] if device.type=="cuda" else None,
            broadcast_buffers=False, gradient_as_bucket_view=True)
        per_step = a.micro_batch*a.accum*a.context*world
        if rank == 0:
            emit(event="start", parameters=count, start_step=start, target_steps=a.steps,
                 target_tokens_per_step=per_step, device=a.device, precision=a.precision, world_size=world,
                 backend="rocm" if torch.version.hip and device.type=="cuda" else device.type,
                 train_sha=train.sha, validation_sha=val.sha, train_rows=train.rows, validation_rows=val.rows)
        wrapped.train()
        completed = start
        times = 0.

        def save():
            train.unchanged()
            val.unchanged()
            atomic_save(checkpoint, {"identity":identity, "step":completed,
                "model":model.state_dict(), "optimizer":opt.state_dict(), "scaler":scaler.state_dict()})

        for step in range(start, a.steps):
            if root_call(dist, rank, lambda: checkpoint.with_suffix(checkpoint.suffix + ".STOP").exists()):
                break
            train.unchanged()
            synchronize(device)
            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            total = 0.
            for micro in range(a.accum):
                # Each rank receives a different consecutive row slice.
                offset = ((step*a.accum+micro)*world+rank)*a.micro_batch
                x, y = train.batch(offset, a.micro_batch, device)
                sync_context = wrapped.no_sync() if dist is not None and micro+1<a.accum else nullcontext()
                with sync_context:
                    with amp(device, a.precision):
                        logits, loss = wrapped(x, targets=y)
                    del logits
                    value = loss.detach().item()
                    if not math.isfinite(value):
                        raise RuntimeError("Nonfinite loss; last committed checkpoint preserved")
                    total += value
                    scaler.scale(loss/a.accum).backward()
                del x, y, loss
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True,
                foreach=False)
            old_scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() < old_scale:
                raise RuntimeError("FP16 update skipped; last checkpoint preserved")
            opt.zero_grad(set_to_none=True)
            synchronize(device)
            seconds = time.perf_counter()-t0
            mean_loss = total/a.accum
            if dist is not None:
                # Equal labels per rank: arithmetic mean gives global token loss.
                stats = torch.tensor([mean_loss, seconds], dtype=torch.float64, device=device)
                dist.all_reduce(stats[0:1], op=dist.ReduceOp.SUM)
                dist.all_reduce(stats[1:2], op=dist.ReduceOp.MAX)
                mean_loss, seconds = stats[0].item()/world, stats[1].item()
            times += seconds
            completed = step+1
            if rank == 0:
                emit(event="step", step=completed, loss=mean_loss, processed_target_tokens=completed*per_step,
                    seconds=seconds, target_tokens_s=per_step/seconds)
            if completed % a.save_every == 0 or completed == a.steps:
                root_call(dist, rank, save)
        if completed > start and completed % a.save_every and completed != a.steps:
            root_call(dist, rank, save)

        # Rank zero evaluates the unwrapped model (no DDP collectives).
        def validate():
            val.unchanged()
            loss, labels = evaluate(model, val, device, a)
            val.unchanged()
            return loss, labels
        loss, labels = root_call(dist, rank, validate)
        memory = None
        if device.type=="cuda":
            synchronize(device)
            memory = peer_objects(dist, {"rank":rank, "device":str(device), **free_start,
                "free_end_bytes":torch.cuda.mem_get_info(device)[0],
                "peak_allocated_bytes":torch.cuda.max_memory_allocated(device),
                "peak_reserved_bytes":torch.cuda.max_memory_reserved(device)}, world)
        if rank == 0:
            emit(event="result", status="complete" if completed==a.steps else "stopped",
                 completed_steps=completed, processed_target_tokens=completed*per_step,
                 validation_loss=loss, validation_target_tokens=labels, training_seconds=times,
                 target_tokens_s=(completed-start)*per_step/times if times else 0.,
                 world_size=world, cuda_allocator=memory,
                 cuda_allocator_scope="PyTorch allocator from before model allocation through validation; not whole-device peak",
                 scope="native reference, full AdamW, replicated DDP or single device; split provenance is user's responsibility")


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("train", "validation", "checkpoint", "device"):
        p.add_argument("--"+name, required=True)
    p.add_argument("--precision", choices=("fp32","fp16","bf16"), required=True)
    p.add_argument("--steps", type=int, required=True, help="total completed optimizer steps, including resume")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--ddp", action="store_true", help="explicit single-node torchrun (Gloo CPU / NCCL CUDA or ROCm)")
    p.add_argument("--activation-checkpoint", action="store_true", help="non-reentrant recomputation of each native decoder block")
    p.add_argument("--collective-timeout", type=int, default=120, help="DDP collective timeout seconds, including save/eval delays")
    for name, default in (("width",128),("layers",4),("heads",4),("kv-heads",2),
        ("ff",272),("vocab",4096),("context",128),("micro-batch",1),("accum",1),
        ("seed",1234),("threads",1),("save-every",100),("val-batches",4)):
        p.add_argument("--"+name, type=int, default=default)
    p.add_argument("--lr", type=float, default=.001)
    return p


def main():
    p=parser()
    try:
        run(p.parse_args())
    except (OSError, ValueError, RuntimeError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()

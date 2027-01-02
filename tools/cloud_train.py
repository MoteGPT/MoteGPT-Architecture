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
from contextlib import ExitStack, contextmanager, nullcontext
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

if __package__:
    from . import training_policy as policy
else:
    import training_policy as policy

NATIVE = Path(__file__).resolve().parents[1] / "modules" / "MoteGPT-Native"
sys.path.insert(0, str(NATIVE))
from model import ModelConfig, Nano1M

if __package__:
    from . import depth
else:
    import depth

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
    """Read-only mmap. An optional binary mask selects supervised targets."""
    def __init__(self, path, vocab, context, *, mask=None, shuffle_seed=None):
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
        self.shuffle_seed = shuffle_seed
        self.mask = self.mask_sha = None
        if mask is not None:
            self.mask_path = Path(mask).resolve(strict=True)
            self.mask_identity = file_identity(self.mask_path)
            self.mask_sha = digest(self.mask_path)
            labels = np.load(self.mask_path, mmap_mode="r", allow_pickle=False, max_header_size=4096)
            if (not isinstance(labels, np.memmap) or labels.shape != self.data.shape
                    or labels.dtype != np.uint8 or len(labels) != self.rows*context+1
                    or labels.offset+labels.nbytes != self.mask_identity[2]
                    or labels[0] or labels[-1]):
                raise ValueError("Invalid aligned uint8 mask")
            for start in range(0, self.rows, max(1, SCAN//context)):
                part = labels[1+start*context:1+(start+max(1, SCAN//context))*context].reshape(-1, context)
                if part.max() > 1 or not part.any(axis=1).all() or part[:, -1].any():
                    raise ValueError("Masks must be binary, nonempty per row, and exclude next BOS")
            self.mask = labels
        self.unchanged()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        # No batch is a view into these mappings. Drop ownership even if the
        # calling process keeps a reference to the loader or an exception.
        self.data = self.mask = None

    def unchanged(self):
        if self.identity != file_identity(self.path):
            raise ValueError("Dataset changed during run")
        if self.mask is not None and file_identity(self.mask_path) != self.mask_identity:
            raise ValueError("Target mask changed during run")

    def indices(self, start, count):
        if self.shuffle_seed is None:
            return (np.arange(count, dtype=np.int64) + (start % self.rows)) % self.rows
        return np.fromiter((policy.row_number(i, self.rows, self.shuffle_seed)
                            for i in range(start, start+count)), dtype=np.int64, count=count)

    def targets(self, start, count):
        if self.mask is None:
            return self.context*count
        view = self.mask[1:].reshape(-1, self.context)
        stride = max(1, SCAN // self.context)
        return sum(int(view[self.indices(i, min(stride, start+count-i))].sum())
                   for i in range(start, start+count, stride))

    def batch(self, start, count, device, *, compact=False):
        # Wrap by rows; adjacent windows share one target/input boundary only.
        offsets = self.indices(start, count) * self.context
        columns = offsets[:, None] + np.arange(self.context + 1)
        ids = np.asarray(self.data[columns], dtype=np.int64)
        x, y = ids[:, :-1], ids[:, 1:].copy()
        if self.mask is not None:
            targets = self.mask[columns[:, 1:]]
            y[targets == 0] = -100
            # Only strip trailing columns that affect no target in this batch.
            width = int(np.flatnonzero(targets.any(axis=0))[-1]) + 1
            x, y = x[:, :width], y[:, :width]
        def transfer(array):
            return torch.from_numpy(np.ascontiguousarray(array)).to(device, non_blocking=True)
        if compact:
            selected = None
            if self.mask is not None:
                # Compute indices on the host: CUDA nonzero would synchronize every microbatch.
                positions = np.flatnonzero(y != -100)
                y = y.ravel()[positions]
                selected = transfer(positions)
            return transfer(x), transfer(y), selected
        return transfer(x), transfer(y)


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
    for block in model.blocks.children():
        if 'forward' in vars(block):
            raise ValueError("Native block forward already overridden")
        block.forward = make_forward(block)
    return model


def geometry(a):
    passes = getattr(a, "passes", 1)
    if type(passes) is not int or not 1 <= passes <= 8 or a.layers * passes > 128:
        raise ValueError("Expected 1..8 passes and at most 128 executed blocks")
    if not (16 <= a.width <= 8192 and 1 <= a.layers <= 128 and
            1 <= a.kv_heads <= a.heads <= 128 and a.heads % a.kv_heads == 0
            and a.width % a.heads == 0 and a.width // a.heads % 2 == 0
            and 16 <= a.vocab <= 262144 and 16 <= a.ff <= 32768
            and 2 <= a.context <= 16384):
        raise ValueError("Invalid native geometry (even head dimension required)")
    config = ModelConfig if passes == 1 else depth.LoopConfig
    cfg = config(vocab_size=a.vocab, d_model=a.width, n_layer=a.layers,
        n_head=a.heads, n_kv_head=a.kv_heads, head_dim=a.width//a.heads,
        d_ff=a.ff, max_seq_len=a.context, **({"passes": passes} if passes > 1 else {}))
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
    if a.device == "xpu" or (a.device.startswith("xpu:") and a.device[4:].isdigit()):
        if a.precision != "fp32":
            raise ValueError("Intel XPU beta requires FP32")
        index = rank if a.device == "xpu" else int(a.device[4:])
        if not torch.xpu.is_available() or index >= torch.xpu.device_count():
            raise ValueError("Intel XPU unavailable; check the Intel driver, XPU wheel and device index")
        torch.xpu.set_device(index)
        return torch.device("xpu", index)
    if a.device != "cuda" and not (a.device.startswith("cuda:") and a.device[5:].isdigit()):
        raise ValueError("Explicit --device cpu, cuda[:N] or xpu[:N] required")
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
    if a.fast and (a.precision != "bf16" or not a.device.startswith("cuda") or torch.version.hip):
        raise ValueError("--fast requires NVIDIA CUDA and --precision bf16")
    if not (1 <= a.steps <= 10**7 and 1 <= a.micro_batch <= 1024
            and 1 <= a.accum <= 4096 and 1 <= a.threads <= 64
            and 0 <= a.seed < 2**31 and 1 <= a.save_every <= 10**9
            and 1 <= a.val_batches <= 10000 and 30 <= a.collective_timeout <= 3600 and 0 < a.lr <= .1
            and math.isfinite(a.lr)):
        raise ValueError("Invalid training bounds")
    if a.micro_batch * a.context > 262144:
        raise ValueError("Microbatch exceeds 262144 token safety guard")
    if bool(a.train_mask) != bool(a.validation_mask):
        raise ValueError("Train and validation masks must be supplied together")
    if a.schedule_steps:
        if not (max(2, a.steps) <= a.schedule_steps <= 10**7 and 0 <= a.warmup < a.schedule_steps):
            raise ValueError("Invalid fixed schedule or warmup")
    elif a.warmup:
        raise ValueError("Warmup needs an explicit schedule horizon")
    if not 0 <= a.eval_every <= 10**7:
        raise ValueError("Invalid evaluation interval")


def amp(device, precision):
    if precision == "fp32":
        return nullcontext()
    return torch.autocast(device_type=device.type,
        dtype=torch.bfloat16 if precision == "bf16" else torch.float16)


def synchronize(device):
    if device.type in ("cuda", "xpu"):
        getattr(torch, device.type).synchronize(device)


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
    # OS-owned locks are released even if the worker dies between updates.
    # On POSIX never unlink a flock inode while another process may open it.
    if os.name == "nt":
        lock = path.with_suffix(path.suffix + ".lock")
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_TEMPORARY
    else:
        import fcntl
        lock = path.with_suffix(path.suffix + ".guard")
        flags = os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW
    fd = os.open(lock, flags, 0o600)
    try:
        if os.name != "nt":
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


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
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(saved, dict) or set(saved) != {"identity", "step", "model", "optimizer", "scaler", "supervised_tokens"}:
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
            if not isinstance(t, torch.Tensor) or t.dtype != p.dtype or t.shape != p.shape:
                raise ValueError("Invalid checkpoint AdamW moment")
            moment = t.to(p.device)
            if not torch.isfinite(moment).all().item():
                raise ValueError("Nonfinite checkpoint AdamW moment")
            if key == "exp_avg_sq" and (moment < 0).any().item():
                raise ValueError("Negative checkpoint AdamW second moment")
            del moment
        t = row["step"]
        if not isinstance(t, torch.Tensor) or t.numel() != 1 or t.to(p.device).item() != saved["step"]:
            raise ValueError("Checkpoint AdamW step differs")
    model.load_state_dict(saved["model"], strict=True)
    opt.load_state_dict(state)
    scaler.load_state_dict(saved["scaler"])
    targets = saved["supervised_tokens"]
    positions = (saved["step"] * identity["micro_batch"] * identity["accum"]
                 * identity.get("world_size", 1) * identity["model"]["max_seq_len"])
    if (type(targets) is not int or not 1 <= targets <= positions
            or (not identity["train_mask_sha"] and targets != positions)):
        raise ValueError("Invalid supervised token count")
    return saved["step"], targets


@torch.no_grad()
def evaluate(model, data, device, a):
    model.eval()
    total, n = 0., 0
    count = min(data.rows, a.val_batches*a.micro_batch)
    try:
        for i in range(0, count, a.micro_batch):
            batch = data.batch(i, min(a.micro_batch, count-i), device, compact=a.fast)
            with amp(device, a.precision):
                logits, loss = model(*batch)
            del logits
            tokens = batch[1].numel() if a.fast else data.targets(i, min(a.micro_batch, count-i))
            total += loss.double()*tokens
            n += tokens
            del batch, loss
        total = total.item()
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
    if a.fused_adamw and device.type != "cuda":
        raise ValueError("Fused AdamW requires CUDA or ROCm")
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
        with ExitStack() as resources:
            _run(a, cfg, count, device, rank, world, dist, resources)
    finally:
        if dist is not None and dist.is_initialized():
            dist.destroy_process_group()


def _run(a, cfg, count, device, rank, world, dist, resources):
    if a.fast:
        try:
            if __package__:
                from . import gpu_training
            else:
                import gpu_training
        except ImportError as exc:
            raise RuntimeError("--fast requires Triton for this PyTorch installation") from exc
    wall_start = time.perf_counter()
    free_start = None
    if device.type in ("cuda", "xpu"):
        accelerator = getattr(torch, device.type)
        # Conservative persistent-state/logits estimate, NOT a peak-memory prediction.
        lower = 16*count + 4*a.micro_batch*a.context*a.vocab
        free, capacity = accelerator.mem_get_info(device)
        free_start = {"free_start_bytes":free, "capacity_bytes":capacity}
        if lower > free*.9:
            raise ValueError("Full AdamW state/logit estimate exceeds 90% of free VRAM; reduce geometry or use another stack")
        accelerator.reset_peak_memory_stats(device)
    train = resources.enter_context(Tokens(a.train, a.vocab, a.context, mask=a.train_mask,
                                           shuffle_seed=a.seed if a.shuffle else None))
    val = resources.enter_context(Tokens(a.validation, a.vocab, a.context, mask=a.validation_mask))
    if os.path.samefile(train.path, val.path) or train.sha == val.sha or train.token_sha == val.token_sha:
        raise ValueError("Train and validation corpus must be distinct files/content")
    if dist is not None and train.rows < world*a.micro_batch*a.accum:
        raise ValueError("Need at least one global update of distinct token rows for DDP")
    checkpoint = Path(a.checkpoint).absolute()
    inputs = {Path(p).resolve() for p in (a.train, a.validation, a.train_mask, a.validation_mask,
                                         a.init_weights, a.dataset_manifest) if p}
    best = checkpoint.with_suffix(".best.pt")
    previous = checkpoint.with_suffix(".previous.pt")
    outputs = [checkpoint] + ([best] if a.eval_every else []) + ([previous] if a.keep_previous else [])
    if any(p.resolve() in inputs for p in outputs):
        raise ValueError("Checkpoint overlaps dataset")
    identity = {"schema": 2, "model": cfg.to_dict(), "params": count,
        "native_sha": digest(NATIVE / "model.py"), "runner_sha": digest(Path(__file__)),
        "policy_sha": digest(Path(policy.__file__)), "shuffle":a.shuffle, "fused_adamw":a.fused_adamw,
        "schedule_steps":a.schedule_steps, "warmup":a.warmup,
        "eval_every":a.eval_every, "val_batches":a.val_batches,
        "train_mask_sha":train.mask_sha, "validation_mask_sha":val.mask_sha,
        "dataset_sha":digest(Path(a.dataset_manifest)) if a.dataset_manifest else None,
        "initial_sha":digest(Path(a.init_weights)) if a.init_weights else None,
        "train_sha": train.sha, "validation_sha": val.sha, "seed": a.seed,
        "device": str(device) if dist is None else a.device, "precision": a.precision, "micro_batch": a.micro_batch,
        "accum": a.accum, "threads": a.threads, "lr": a.lr,
        "activation_checkpoint": a.activation_checkpoint,
        "torch": str(torch.__version__), "cuda": torch.version.cuda, "hip": torch.version.hip}
    if a.passes > 1:
        identity["depth_sha"] = digest(Path(depth.__file__))
    if a.fast:
        identity.update(fast_sha=digest(Path(gpu_training.__file__)),
                        triton=gpu_training.triton.__version__, cudnn=torch.backends.cudnn.version())
    if dist is not None:
        identity["world_size"] = world
        identity["backend"] = dist.get_backend()
        if device.type=="cuda":
            identity["gpu"] = peer_objects(dist, torch.cuda.get_device_name(device), world)
        signatures = peer_objects(dist, (identity, str(checkpoint.resolve()), a.steps,
                                    a.resume, a.save_every, a.keep_previous, a.val_batches, a.collective_timeout), world)
        if any(s != signatures[0] for s in signatures):
            raise ValueError("DDP ranks disagree on run identity/settings/output")
    elif device.type in ("cuda", "xpu"):
        identity["gpu"] = accelerator.get_device_name(device)
    with shared_lock(checkpoint, dist, rank):
        if checkpoint.exists() != a.resume:
            raise ValueError("Use --resume only with an existing trusted checkpoint; never overwrite a fresh run")
        for side in outputs[1:]:
            if side.is_symlink() or (side.exists() and not a.resume):
                raise ValueError(f"Existing checkpoint sidecar: {side.name}")
        model = gpu_training.FastDecoder(cfg, a.activation_checkpoint) if a.fast else Nano1M(cfg)
        model = depth.install(model).to(device)
        if a.activation_checkpoint and not a.fast:
            enable_activation_checkpoint(model)
        if model.num_params() != count:
            raise RuntimeError("Parameter count formula differs from native graph")
        if a.init_weights and not a.resume:
            from safetensors.torch import load_file
            if Path(a.init_weights).stat().st_size > 4*count+64*MIB:
                raise ValueError("Initial weights too large")
            initial = load_file(str(a.init_weights), device="cpu")
            verify_state(initial, model)
            model.load_state_dict(initial, strict=True)
            del initial
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, foreach=False, fused=a.fused_adamw)
        scaler = torch.amp.GradScaler("cuda", init_scale=1024., enabled=a.precision == "fp16")
        start, supervised = restore(checkpoint, identity, model, opt, scaler, count) if a.resume else (0, 0)
        starting_targets = supervised
        if start >= a.steps:
            raise ValueError("--steps must be greater than checkpoint's completed steps")
        wrapped = model if dist is None else torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[device.index] if device.type=="cuda" else None,
            broadcast_buffers=False, gradient_as_bucket_view=True)
        per_step = a.micro_batch*a.accum*a.context*world
        def previous_score():
            if not (a.eval_every and best.exists()):
                return None
            if best.stat().st_size > 4*count + 64*MIB:
                raise ValueError("Oversized best checkpoint")
            prior = torch.load(best, weights_only=True, map_location="cpu")
            if prior["identity"] != identity or not math.isfinite(prior["validation_loss"]):
                raise ValueError("Best snapshot identity differs")
            verify_state(prior["model"], model)
            return (prior["step"], prior["validation_loss"])
        best_score = root_call(dist, rank, previous_score)
        if rank == 0:
            emit(event="start", parameters=count, start_step=start, target_steps=a.steps,
                 unique_blocks=cfg.n_layer, executed_blocks=len(model.blocks),
                 target_tokens_per_step=per_step if train.mask is None else None,
                 positions_per_step=per_step, device=a.device, precision=a.precision, world_size=world, fast=a.fast,
                 backend="rocm" if torch.version.hip and device.type=="cuda" else device.type,
                 train_sha=train.sha, validation_sha=val.sha, train_rows=train.rows, validation_rows=val.rows)
        wrapped.train()
        completed = start
        times = 0.

        def save():
            train.unchanged()
            val.unchanged()
            if a.keep_previous and checkpoint.exists():
                policy.retain_previous(checkpoint)
            atomic_save(checkpoint, {"identity":identity, "step":completed,
                "supervised_tokens":supervised,
                "model":model.state_dict(), "optimizer":opt.state_dict(), "scaler":scaler.state_dict()})

        def validate():
            val.unchanged()
            loss, labels = evaluate(model, val, device, a)
            val.unchanged()
            if a.eval_every and completed and (not best_score or loss < best_score[1]):
                atomic_save(best, {"identity":identity, "step":completed,
                                   "model":model.state_dict(), "validation_loss":loss})
                current = (completed, loss)
            else:
                current = best_score
            if a.eval_every:
                emit(event="validation", step=completed, validation_loss=loss,
                     validation_target_tokens=labels, best=current)
            return loss, labels, current

        last_validated = -1

        for step in range(start, a.steps):
            if root_call(dist, rank, lambda: checkpoint.with_suffix(checkpoint.suffix + ".STOP").exists()):
                break
            train.unchanged()
            synchronize(device)
            t0 = time.perf_counter()
            lr = policy.learning_rate(a, step+1)
            for group in opt.param_groups:
                group["lr"] = lr
            opt.zero_grad(set_to_none=True)
            total = 0.
            rows_per_step = world*a.accum*a.micro_batch
            global_targets = train.targets(step*rows_per_step, rows_per_step)
            local_targets = 0
            for micro in range(a.accum):
                # Each rank receives a different consecutive row slice.
                offset = ((step*a.accum+micro)*world+rank)*a.micro_batch
                batch = train.batch(offset, a.micro_batch, device, compact=a.fast)
                labels = batch[1].numel() if a.fast else train.targets(offset, a.micro_batch)
                local_targets += labels
                sync_context = wrapped.no_sync() if dist is not None and micro+1<a.accum else nullcontext()
                with sync_context:
                    with amp(device, a.precision):
                        logits, loss = wrapped(*batch)
                    del logits
                    total += loss.detach().double() * labels
                    # DDP averages gradients. Weight by supervised tokens, not padded rows.
                    scaler.scale(loss * (labels * world / global_targets)).backward()
                del batch, loss
            total = total.item()
            if not math.isfinite(total):
                raise RuntimeError("Nonfinite loss; last committed checkpoint preserved")
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True, foreach=a.fast)
            old_scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            for group in opt.param_groups:
                group["lr"] = a.lr  # checkpoint uses base rate, schedule is indexed by step
            if scaler.get_scale() < old_scale:
                raise RuntimeError("FP16 update skipped; last checkpoint preserved")
            opt.zero_grad(set_to_none=True)
            synchronize(device)
            seconds = time.perf_counter()-t0
            if dist is not None:
                stats = torch.tensor([total, local_targets, seconds], dtype=torch.float64, device=device)
                dist.all_reduce(stats[:2], op=dist.ReduceOp.SUM)
                dist.all_reduce(stats[2:], op=dist.ReduceOp.MAX)
                total, local_targets, seconds = stats.tolist()
            if local_targets != global_targets:
                raise RuntimeError("Inconsistent supervised token count")
            mean_loss = total/global_targets
            times += seconds
            completed = step+1
            supervised += global_targets
            if rank == 0:
                emit(event="step", step=completed, lr=lr, loss=mean_loss, processed_target_tokens=supervised,
                     live_cuda_bytes=torch.cuda.memory_allocated(device) if device.type == "cuda" else None,
                     processed_positions=completed*per_step, seconds=seconds, target_tokens_s=global_targets/seconds)
            if completed % a.save_every == 0 or completed == a.steps:
                root_call(dist, rank, save)
            if a.eval_every and completed % a.eval_every == 0:
                loss, labels, best_score = root_call(dist, rank, validate)
                last_validated = completed
        if completed > start and completed % a.save_every and completed != a.steps:
            root_call(dist, rank, save)
        if last_validated != completed:
            loss, labels, best_score = root_call(dist, rank, validate)
        memory = None
        if device.type in ("cuda", "xpu"):
            synchronize(device)
            memory = peer_objects(dist, {"rank":rank, "device":str(device), **free_start,
                "free_end_bytes":accelerator.mem_get_info(device)[0],
                "peak_allocated_bytes":accelerator.max_memory_allocated(device),
                "peak_reserved_bytes":accelerator.max_memory_reserved(device)}, world)
        if rank == 0:
            wall = time.perf_counter()-wall_start
            emit(event="result", status="complete" if completed==a.steps else "stopped",
                 completed_steps=completed, processed_target_tokens=supervised,
                 processed_positions=completed*per_step, best=best_score,
                 validation_loss=loss, validation_target_tokens=labels, training_seconds=times,
                 target_tokens_s=(supervised-starting_targets)/times if times else 0.,
                 run_seconds=wall, run_target_tokens_s=(supervised-starting_targets)/wall,
                 world_size=world, cuda_allocator=memory if device.type=="cuda" else None,
                 xpu_allocator=memory if device.type=="xpu" else None,
                 cuda_allocator_scope="PyTorch allocator from before model allocation through validation; not whole-device peak",
                  fast=a.fast, scope="Native training, full AdamW, replicated DDP or single device; split provenance is user's responsibility")


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("train", "validation", "checkpoint", "device"):
        p.add_argument("--"+name, required=True)
    p.add_argument("--precision", choices=("fp32","fp16","bf16"), required=True)
    p.add_argument("--steps", type=int, required=True, help="total completed optimizer steps, including resume")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--ddp", action="store_true", help="explicit single-node torchrun (Gloo CPU / NCCL CUDA or ROCm)")
    p.add_argument("--activation-checkpoint", action="store_true", help="non-reentrant recomputation of each native decoder block")
    p.add_argument("--shuffle", action="store_true", help="stateless permutation within each epoch")
    p.add_argument("--fused-adamw", action="store_true", help="opt in to PyTorch fused AdamW on accelerator")
    p.add_argument("--fast", action="store_true", help="CUDA BF16: Triton loss and RoPE, fused GQA and compact SFT")
    p.add_argument("--passes", type=int, default=1, help="execute the same ordered stack 1..8 times with shared weights")
    p.add_argument("--schedule-steps", type=int, default=0, help="fixed warmup/cosine horizon, 0 for constant LR")
    p.add_argument("--warmup", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=0, help="also save best weights (0: final evaluation only)")
    p.add_argument("--keep-previous", action="store_true", help="retain the prior full checkpoint")
    p.add_argument("--dataset-manifest", help="bind a dataset manifest digest to the run")
    p.add_argument("--init-weights", help="initial FP32 .safetensors model for a fresh stage")
    p.add_argument("--train-mask", help="uint8 NPY selecting non-padding assistant responses")
    p.add_argument("--validation-mask")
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

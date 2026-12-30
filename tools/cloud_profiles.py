"""Offline accelerator inventory, device probe and conservative memory planning.

No training, rental, networking, package installation or paid API calls. Catalog
capacity is advertised decimal GB, not available memory or tested support.
Probe requires an explicit accelerator backend; never invokes CUDA on CPU.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
import sys

GB = 10**9
GIB = 2**30
DTYPES = ("fp32", "fp16", "bf16")
SOURCES = {
    "modal": "https://modal.com/docs/guide/gpu",
    "templar": "https://www.tplr.ai/grants",
    "cloudrift": "https://www.cloudrift.ai/gpu-rentals",
    "local": "Local hardware reference; inspect effective memory with probe.",
}


@dataclass(frozen=True)
class SKU:
    name: str
    memory_gb: int
    backend: str
    native_bf16: bool
    max_count: int | None = None  # None: provider count not verified


def nvidia(name, gb, bf16=True, maximum=None):
    return SKU(name, gb, "cuda", bf16, maximum)


CATALOG = {
    "modal": (
        nvidia("T4", 16, False, 8), nvidia("L4", 24, True, 8),
        nvidia("A10", 24, True, 4), nvidia("L40S", 48, True, 8),
        nvidia("A100-40GB", 40, True, 8), nvidia("A100-80GB", 80, True, 8),
        nvidia("H100", 80, True, 8), nvidia("H200", 141, True, 8),
        nvidia("RTX-PRO-6000", 96), nvidia("B200", 180, True, 8),
        nvidia("B300", 288, True, 8),
    ),
    "templar": (
        nvidia("A100-40GB", 40), nvidia("A100-80GB", 80),
        nvidia("H100", 80),
    ),
    "cloudrift": (
        nvidia("V100-16GB", 16, False), nvidia("V100-32GB", 32, False),
        nvidia("A100-40GB", 40), nvidia("A100-80GB", 80),
        nvidia("RTX-4090", 24), nvidia("RTX-5090", 32, True, 8),
        nvidia("L40S", 48), nvidia("RTX-PRO-6000", 96),
        nvidia("H100", 80), nvidia("H200", 141),
        nvidia("B200", 180, True, 8), nvidia("B300", 288, True, 8),
        nvidia("GB200", 186, True, 72), nvidia("GB300", 288, True, 72),
        SKU("MI350X", 288, "rocm", True, 8),
    ),
    "local": (nvidia("RTX-5060", 8, True, 1),),
}
# Templar's grant page names A100/H100 but not A100 variants or node sizes.
# Its entries are planning alternatives, not a confirmed inventory.
# Quoted rack GPU counts are not evidence of a single torchrun-capable node.


@dataclass(frozen=True)
class Device:
    name: str
    backend: str
    total_bytes: int
    available_bytes: int
    dtypes: tuple[str, ...]
    evidence: str = "catalog"
    partition: str = "unverified"
    capability: str = "unverified"


def integer(value, name, minimum=1, maximum=2**63 - 1):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
    return value


def catalog_devices(provider, gpu, count=1):
    integer(count, "gpus", maximum=72)
    if provider not in CATALOG:
        raise ValueError(f"unknown provider: {provider}")
    aliases = {"A100": "A100-40GB", "A100-40": "A100-40GB",
               "A100-80": "A100-80GB", "V100-16": "V100-16GB",
               "V100-32": "V100-32GB", "RTX4090": "RTX-4090",
               "RTX5090": "RTX-5090", "RTX5060": "RTX-5060"}
    key = gpu.strip().upper().replace(" ", "-")
    key = aliases.get(key, key)
    sku = next((s for s in CATALOG[provider] if s.name == key), None)
    if sku is None:
        raise ValueError(f"unknown {provider} GPU: {gpu}; run catalog")
    if sku.max_count is not None and count > sku.max_count:
        raise ValueError(f"{provider} {sku.name} documented limit is {sku.max_count}")
    dtypes = DTYPES if sku.native_bf16 else DTYPES[:2]
    device = Device(sku.name, sku.backend, sku.memory_gb * GB,
                    sku.memory_gb * GB, dtypes)
    return (device,) * count


def _read_int(path):
    try:
        value = path.read_text(encoding="ascii").strip()
        return int(value) if value != "max" else None
    except (OSError, ValueError):
        return None


def _linux_cgroup_limit(total, available):
    # Standard cgroup-v2 root, current path, and parent constraints; plus
    # conventional v1 memory-controller root. Custom mount locations require
    # manual verification; this is not authoritative container accounting.
    root = Path("/sys/fs/cgroup")
    paths = {root}
    v1root = root / "memory"
    v1paths = {v1root}
    try:
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            _, controllers, raw = line.split(":", 2)
            parts = Path(raw.lstrip("/")).parts
            if ".." in parts:
                continue
            if not controllers:
                paths.update(root.joinpath(*parts[:i]) for i in range(len(parts)+1))
            elif "memory" in controllers.split(","):
                v1paths.update(v1root.joinpath(*parts[:i]) for i in range(len(parts)+1))
    except (OSError, ValueError):
        pass
    for folders, limit_file, usage_file in (
            (paths, "memory.max", "memory.current"),
            (v1paths, "memory.limit_in_bytes", "memory.usage_in_bytes")):
        for folder in folders:
            limit, usage = _read_int(folder / limit_file), _read_int(folder / usage_file)
            if limit is not None and 0 < limit < 2**60:
                total = min(total, limit)
                available = min(available, max(0, limit - usage) if usage is not None else 0)
    return total, min(available, total)


def cpu_device():
    if os.name == "nt":
        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (n, ctypes.c_ulonglong) for n in
                ("total", "available", "page_total", "page_available",
                 "virtual_total", "virtual_available", "extended_available")]
        status = Status()
        status.length = ctypes.sizeof(status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise ValueError("could not read Windows memory status")
        total, available = int(status.total), int(status.available)
    elif sys.platform.startswith("linux"):
        fields = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, rest = line.split(":", 1)
            if key in ("MemTotal", "MemAvailable"):
                fields[key] = int(rest.split()[0]) * 1024
        if set(fields) != {"MemTotal", "MemAvailable"}:
            raise ValueError("Linux MemAvailable is unavailable")
        total, available = _linux_cgroup_limit(fields["MemTotal"], fields["MemAvailable"])
    else:
        raise ValueError("CPU memory probe supported on Linux and Windows only")
    return Device("CPU", "cpu", total, available, ("fp32",),
                  "os_memory_snapshot", "host_or_detected_container_limit", "fp32_reference")


def _dtype_smoke(torch, index, dtype):
    """Explicit probe only: verify a tiny matrix product, not a train step."""
    try:
        with torch.no_grad():
            t = torch.ones((8, 8), dtype=getattr(torch, dtype),
                           device=f"cuda:{index}")
            result = t @ t
            torch.cuda.synchronize(index)
            return result.dtype == t.dtype and bool((result == 8).all().item())
    except (RuntimeError, NotImplementedError):
        return False


def probe(backend="cpu", torch_module=None):
    if backend == "cpu":
        return (cpu_device(),)
    if backend not in ("cuda", "rocm"):
        raise ValueError("backend must be cpu, cuda or rocm")
    if torch_module is None:
        try:
            import torch as torch_module
        except ImportError as exc:
            raise ValueError("install the matching PyTorch build before probing") from exc
    torch = torch_module
    actual = "rocm" if getattr(torch.version, "hip", None) else (
        "cuda" if getattr(torch.version, "cuda", None) else None)
    if actual != backend:
        raise ValueError(f"requested {backend} but PyTorch build is {actual or 'CPU'}")
    if not torch.cuda.is_available():
        raise ValueError(f"{backend} device unavailable; refusing CPU fallback")
    count = integer(torch.cuda.device_count(), "visible devices", maximum=72)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    result = []
    for i in range(count):
        with torch.cuda.device(i):
            props = torch.cuda.get_device_properties(i)
            capability = getattr(props, "gcnArchName", None) if backend == "rocm" else (
                f"{props.major}.{props.minor}")
            supported = []
            if not _dtype_smoke(torch, i, "float32"):
                raise ValueError(f"device {i}: FP32 smoke failed")
            supported.append("fp32")
            if _dtype_smoke(torch, i, "float16"):
                supported.append("fp16")
            # No emulated BF16 advertised. A passing op cannot certify all kernels.
            native = backend == "rocm" or props.major >= 8
            if native:
                try:
                    native = bool(torch.cuda.is_bf16_supported(including_emulation=False))
                except (TypeError, AttributeError, RuntimeError):
                    native = False
            if native and _dtype_smoke(torch, i, "bfloat16"):
                supported.append("bf16")
            free, reported_total = map(int, torch.cuda.mem_get_info(i))
            total = min(int(props.total_memory), reported_total)
            partition = "MIG_reported" if (
                "MIG" in props.name.upper() or "MIG-" in visible.upper()) else "not_attested"
            result.append(Device(props.name, backend, total, min(free, total),
                                 tuple(supported), "pytorch_dtype_smoke",
                                 partition, str(capability or "unverified")))
    return tuple(result)


@dataclass(frozen=True)
class Model:
    params: int
    layers: int  # effective executed block calls, including any recurrent passes
    hidden: int
    heads: int
    context: int
    vocab: int
    mode: str = "dense"
    trainable: int | None = None  # LoRA additional adapter parameters
    quantized: int | None = None  # count of base parameters stored in NF4
    dequant_workspace: int | None = None  # number of base elements potentially materialized
    checkpoint: bool = False
    attention: str = "eager"  # sdpa estimate requires separate fused-kernel proof

    def validate(self):
        for name in ("params", "layers", "hidden", "heads", "context", "vocab"):
            integer(getattr(self, name), name)
        if self.hidden % self.heads:
            raise ValueError("hidden must be divisible by heads")
        if self.mode not in ("dense", "lora", "qlora"):
            raise ValueError("invalid mode")
        if self.attention not in ("eager", "sdpa") or type(self.checkpoint) is not bool:
            raise ValueError("invalid attention/checkpoint options")
        if self.mode == "dense":
            if self.trainable is not None or self.quantized is not None or self.dequant_workspace is not None:
                raise ValueError("dense mode does not take adapter/quantization counts")
        else:
            integer(self.trainable, "trainable", maximum=self.params)
        if self.mode == "qlora":
            integer(self.quantized, "quantized", maximum=self.params)
            if self.dequant_workspace is not None:
                integer(self.dequant_workspace, "dequant_workspace", maximum=self.quantized)
        elif self.quantized is not None or self.dequant_workspace is not None:
            raise ValueError("quantization counts only valid for QLoRA")
        return self


def estimate(model, dtype, micro, ranks=1):
    model.validate()
    integer(micro, "micro", maximum=2**20)
    integer(ranks, "ranks", maximum=72)
    if dtype not in DTYPES:
        raise ValueError("invalid dtype")
    width = 4 if dtype == "fp32" else 2
    # Full FP32 master parameters + gradients + 2 Adam FP32 moment buffers,
    # temporary optimizer working storage (8 B/param), and autocast copies.
    trainable = model.params if model.mode == "dense" else model.trainable
    persistent = trainable * (24 + (2 if width == 2 else 0))
    if model.mode == "lora":
        # Conservative resident FP32 base plus optional autocast copies.
        persistent += model.params * (4 + (2 if width == 2 else 0))
    elif model.mode == "qlora":
        # 0.75 B/NF4 weight upper budgeting allowance: packed value, scales,
        # metadata/padding; other parameters remain densely resident.
        persistent += (3 * model.quantized + 3) // 4
        persistent += (model.params - model.quantized) * (4 + (2 if width == 2 else 0))
    dequant = 0
    if model.mode == "qlora":
        # Default budgets a full frozen FP32 dequantized copy; override only
        # after validating the actual tile backend and largest live workspace.
        dequant = (model.quantized if model.dequant_workspace is None
                   else model.dequant_workspace) * 4
    # DDP does not shard; budget an extra FP32 gradient bucket.
    ddp = trainable * 4 if ranks > 1 else 0
    tokens = model.context * micro
    hidden_elements = tokens * model.hidden
    if model.checkpoint:
        # Boundary activations of every executed block; one recomputed block.
        activation = hidden_elements * width * (model.layers + 24)
        attention_layers = 1
    else:
        activation = hidden_elements * width * 24 * model.layers
        attention_layers = model.layers
    if model.attention == "eager":
        activation += micro * model.heads * model.context**2 * 8 * attention_layers
    # FP32 logits, loss/softmax temporary and derivative allowance.
    logits = tokens * model.vocab * 12
    return {"persistent_and_optimizer_bytes": persistent,
            "dequant_workspace_bytes": dequant, "ddp_bucket_bytes": ddp,
            "activation_bytes": activation, "logits_bytes": logits,
            "estimated_peak_bytes": persistent + dequant + ddp + activation + logits}


def plan(devices, model, global_batch, dtype="auto", reserve_percent=20,
         max_micro=1024, allow_heterogeneous=False, native_runner=False):
    model.validate()
    count = integer(len(devices), "device count", maximum=72)
    integer(global_batch, "global batch", maximum=2**20)
    integer(max_micro, "max micro", maximum=2**20)
    integer(reserve_percent, "reserve percent", minimum=10, maximum=90)
    if type(native_runner) is not bool:
        raise ValueError("native_runner must be boolean")
    if native_runner:
        if model.mode != "dense":
            raise ValueError("cloud_train native runner supports dense mode only")
        if not (count <= 8 and 16 <= model.hidden <= 8192
                and 1 <= model.layers <= 128 and 1 <= model.heads <= 128
                and model.hidden // model.heads % 2 == 0
                and 16 <= model.vocab <= 262144 and 2 <= model.context <= 16384
                and model.params <= 3_500_000_000):
            raise ValueError("outside native runner geometry/rank limits")
        max_micro = min(max_micro, 1024, 262144 // model.context)
    for d in devices:
        integer(d.total_bytes, "total_bytes")
        integer(d.available_bytes, "available_bytes", minimum=0, maximum=d.total_bytes)
        if d.backend not in ("cpu", "cuda", "rocm") or not d.dtypes or not set(d.dtypes) <= set(DTYPES):
            raise ValueError("invalid device backend or dtypes")
    if global_batch % count:
        raise ValueError("fixed global batch must divide evenly by device count")
    if len({d.backend for d in devices}) != 1:
        raise ValueError("mixed backends are not supported")
    if devices[0].backend == "cpu" and count != 1:
        raise ValueError("CPU planner supports one process")
    heterogeneous = len({(d.name, d.total_bytes, d.capability, d.dtypes)
                         for d in devices}) != 1
    if heterogeneous and not allow_heterogeneous:
        raise ValueError("heterogeneous devices require explicit --allow-heterogeneous")
    common = set.intersection(*(set(d.dtypes) for d in devices))
    requested_dtype = dtype
    precision_order = ([x for x in ("bf16", "fp16", "fp32") if x in common]
                       if dtype == "auto" else [dtype])
    if not precision_order or any(x not in common for x in precision_order):
        raise ValueError("requested dtype is not established on every device; no fallback")
    available = min(d.available_bytes for d in devices)
    reserve = max(GIB if devices[0].backend != "cpu" else 512 * 2**20,
                  (available * reserve_percent + 99) // 100)
    budget = max(0, available - reserve)
    per_rank = global_batch // count
    divisors = set()
    for x in range(1, math.isqrt(per_rank)+1):
        if per_rank % x == 0:
            divisors.update((x, per_rank//x))
    by_precision = {}
    alternatives = []
    for precision in precision_order:
        options = []
        for micro in sorted((m for m in divisors if m <= max_micro), reverse=True):
            if native_runner and per_rank // micro > 4096:
                continue
            memory = estimate(model, precision, micro, count)
            options.append({"micro_batch": micro, "gradient_accumulation": per_rank//micro,
                            **memory, "estimated_fit": memory["estimated_peak_bytes"] <= budget})
        candidate = next((c for c in options if c["estimated_fit"]), None)
        by_precision[precision] = (options, candidate)
        alternatives.append({"precision": precision, "selected": candidate,
                             "minimum_estimated_peak_bytes": min(
                                 (c["estimated_peak_bytes"] for c in options), default=None)})
    dtype = next((p for p in precision_order if by_precision[p][1] is not None),
                 precision_order[0])
    options, candidate = by_precision[dtype]
    warnings = [
        "Estimate only; not a measured peak or a guarantee of fitting/training.",
        "Catalog memory is nominal, not runtime free memory; availability and provider count may vary.",
        "Use measured CUDA/ROCm memory, then a short synchronized forward/backward/optimizer smoke before a paid run.",
        "DDP memory is per device, not pooled. NCCL/RCCL, multi-node topology and communication are not validated.",
        "Activation factor/logits and allocator reserve are heuristics; model-specific MLP, masks, loss and extra buffers can exceed them.",
        "The pinned CPU research fixtures and custom native kernels must pass their own backend-specific gates; this planner does not port them.",
    ]
    if requested_dtype == "auto" and dtype != precision_order[0]:
        warnings.append(f"Auto plan selected {dtype}: preferred {precision_order[0]} had no estimated fit. This is a planning choice, not a runtime fallback.")
    if native_runner:
        warnings.append("Native runner bounds applied: dense only, up to 8 ranks, <=262144 tokens/microbatch, <=4096 accumulation; exact parameter geometry needs KV heads and FF width validation in cloud_train.py.")
        if not options:
            warnings.append("No microbatch/accumulation pair satisfies the native runner bounds and fixed global batch.")
    if model.mode == "qlora":
        warnings.append("NF4 backend/library and actual trainable/dequantized weights must be verified; no QLoRA implementation is selected.")
    if model.dequant_workspace is not None:
        warnings.append("Reduced dequant estimate is an explicit assumption requiring proven live-workspace bound.")
    if model.attention == "sdpa":
        warnings.append("SDPA estimate excludes materialized T^2 attention; prove fused/memory-efficient backend or use eager estimate.")
    if any(d.backend == "rocm" for d in devices):
        warnings.append("ROCm is separate from NVIDIA CUDA; no CUDA-only custom kernel, NCCL or bitsandbytes support is inferred.")
    if any(d.partition != "not_attested" for d in devices) or heterogeneous:
        warnings.append("GPU topology and MIG slice size are not inferred from product names; use actual free memory for every rank.")
    return {"status": "ESTIMATED_FIT" if candidate else "NO_ESTIMATED_FIT",
            "model": asdict(model), "devices": [asdict(d) for d in devices],
            "precision": dtype, "requested_precision": requested_dtype,
            "precision_alternatives": alternatives,
            "global_batch": global_batch, "ranks": count,
            "native_runner_bounds": native_runner,
            "budget_per_device_bytes": budget, "reserved_bytes": reserve,
            "selected": candidate, "candidates": options, "warnings": warnings}


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    catalog = sub.add_parser("catalog", help="static planning catalog; no GPU access")
    catalog.add_argument("--provider", choices=CATALOG)
    probing = sub.add_parser("probe", help="inspect current hardware")
    probing.add_argument("--backend", choices=("cpu", "cuda", "rocm"), default="cpu")
    planner = sub.add_parser("plan", help="estimate, never train")
    target = planner.add_mutually_exclusive_group()
    target.add_argument("--provider", choices=CATALOG)
    target.add_argument("--probe-backend", choices=("cpu", "cuda", "rocm"))
    planner.add_argument("--gpu")
    planner.add_argument("--gpus", type=int)
    for name in ("parameters", "layers", "hidden", "heads", "context", "vocab",
                 "global-batch"):
        planner.add_argument("--"+name, type=int, required=True)
    planner.add_argument("--mode", choices=("dense", "lora", "qlora"), default="dense")
    planner.add_argument("--trainable", type=int)
    planner.add_argument("--quantized", type=int)
    planner.add_argument("--dequant-workspace", type=int)
    planner.add_argument("--checkpoint", action="store_true")
    planner.add_argument("--attention", choices=("eager", "sdpa"), default="eager")
    planner.add_argument("--dtype", choices=("auto", *DTYPES), default="auto")
    planner.add_argument("--reserve-percent", type=int, default=20)
    planner.add_argument("--max-micro", type=int, default=1024)
    planner.add_argument("--allow-heterogeneous", action="store_true")
    planner.add_argument("--native-runner", action="store_true", help="limit dense candidate settings to cloud_train.py safety bounds")
    args = parser.parse_args(argv)
    try:
        if args.command == "catalog":
            providers = [args.provider] if args.provider else list(CATALOG)
            output = {"status": "CATALOG_ONLY", "advertised_decimal_GB": True,
                      "availability": "Not confirmed; no cloud requests made",
                      "providers": {p: {"source": SOURCES[p],
                                        "skus": [asdict(s) for s in CATALOG[p]]}
                                    for p in providers}}
        elif args.command == "probe":
            output = {"status": "PROBE_ONLY", "devices": [asdict(d) for d in probe(args.backend)],
                      "warning": "Memory snapshot and tiny dtype operations only; training is not tested."}
        else:
            if args.provider:
                if not args.gpu:
                    raise ValueError("--gpu required with --provider")
                devices = catalog_devices(args.provider, args.gpu,
                                          1 if args.gpus is None else args.gpus)
            else:
                if args.gpu is not None or args.gpus is not None:
                    raise ValueError("--gpu and --gpus require --provider; probe uses visible devices")
                devices = probe(args.probe_backend or "cpu")
            model = Model(args.parameters, args.layers, args.hidden, args.heads,
                          args.context, args.vocab, args.mode, args.trainable,
                          args.quantized, args.dequant_workspace, args.checkpoint, args.attention)
            output = plan(devices, model, args.global_batch, args.dtype,
                          args.reserve_percent, args.max_micro, args.allow_heterogeneous, args.native_runner)
        print(json.dumps(output, indent=2, allow_nan=False))
        return 2 if output["status"] == "NO_ESTIMATED_FIT" else 0
    except (ValueError, OSError, RuntimeError, OverflowError) as exc:
        print(json.dumps({"status": "REFUSED", "reason": str(exc)}, allow_nan=False))
        return 2


if __name__ == "__main__":
    raise SystemExit(cli())

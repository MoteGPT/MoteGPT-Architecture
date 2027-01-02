"""Compare matched Native training runs on generated data. No model downloads."""
import argparse
import gc
import io
import json
import statistics
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch

if __package__:
    from . import cloud_train as trainer
else:
    import cloud_train as trainer


def measure(root, shape, steps, batch, masked, fast):
    args = ["--train", str(root/"train.npy"), "--validation", str(root/"val.npy"),
            "--device", "cuda:0", "--precision", "bf16", "--fused-adamw",
            "--micro-batch", str(batch), "--steps", str(steps), "--val-batches", "1",
            "--checkpoint", str(root/"latest.pt"), "--seed", "41"]
    for key, value in shape.items():
        args.extend(["--"+key.replace("_", "-"), str(value)])
    if masked:
        args.extend(["--train-mask", str(root/"mask.npy"), "--validation-mask", str(root/"mask.npy")])
    if fast:
        args.append("--fast")
    gc.collect()
    torch.cuda.empty_cache()
    before = torch.cuda.memory_allocated()
    stream = io.StringIO()
    with redirect_stdout(stream):
        trainer.run(trainer.parser().parse_args(args))
    torch.cuda.synchronize()
    retained = torch.cuda.memory_allocated() - before
    size = (root/"latest.pt").stat().st_size
    (root/"latest.pt").unlink()
    events = [json.loads(line) for line in stream.getvalue().splitlines()]
    timed = [e for e in events if e["event"] == "step"][4:]
    live = [e["live_cuda_bytes"] for e in timed]
    result = events[-1]
    return {
        "parameters": events[0]["parameters"], "checkpoint_bytes": size,
        "unique_blocks": events[0]["unique_blocks"], "executed_blocks": events[0]["executed_blocks"],
        "fp32_gradient_bytes": events[0]["parameters"] * 4,
        "fast": fast, "masked": masked, "measured_steps": len(timed),
        "median_ms": round(1000*statistics.median(e["seconds"] for e in timed), 2),
        "targets_s": round(sum(e["target_tokens_s"]*e["seconds"] for e in timed)
                           / sum(e["seconds"] for e in timed)),
        "peak_mib": round(result["cuda_allocator"][0]["peak_allocated_bytes"]/2**20, 1),
        "live_range_bytes": max(live)-min(live), "retained_bytes": retained,
        "first_loss": events[1]["loss"], "validation_loss": result["validation_loss"],
        "wall_s": round(result["run_seconds"], 3),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--steps", type=int, default=20)
    cli.add_argument("--batch", type=int, default=4)
    cli.add_argument("--profile", choices=["tiny", "pilot"], default="pilot")
    cli.add_argument("--mode", choices=["reference", "fast", "both"], default="both")
    cli.add_argument("--compare-depth", action="store_true", help="compare dense, half-depth and two-pass models")
    cli.add_argument("--rounds", type=int, default=1, help="rotate architecture order between rounds")
    cli.add_argument("--out", type=Path, help="write a new JSON report")
    a = cli.parse_args()
    if not (6 <= a.steps <= 200 and 1 <= a.batch <= 16 and 1 <= a.rounds <= 5):
        cli.error("Use 6..200 steps, batch 1..16 and 1..5 rounds")
    if a.out and a.out.exists():
        cli.error("Use a new report path")
    path = Path(__file__).resolve().parents[1]/"foundation/profiles.json"
    profiles = json.loads(path.read_text())
    shape = profiles[a.profile]
    variants = [("dense", shape)]
    if a.compare_depth:
        loop = profiles[a.profile+"-loop"]
        shallow = {k: v for k, v in loop.items() if k != "passes"}
        variants.extend([("loop", loop), ("shallow", shallow)])
    report = {
        "gpu": torch.cuda.get_device_name(0), "torch": str(torch.__version__),
        "cudnn": torch.backends.cudnn.version(), "numpy": np.__version__,
        "seed": 41, "warmup": 4, "shapes": dict(variants),
        **{k: v for k, v in vars(a).items() if k != "out"},
        "sha256": {p.name: trainer.digest(p) for p in (
            Path(__file__), path, Path(trainer.__file__), Path(trainer.depth.__file__),
            Path(trainer.policy.__file__), trainer.NATIVE/"model.py")},
    }
    if a.mode != "reference":
        import triton
        report["triton"] = triton.__version__
        report["sha256"]["gpu_training.py"] = trainer.digest(Path(__file__).with_name("gpu_training.py"))
    print(json.dumps(report))
    report["results"] = []
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        rng = np.random.default_rng(41)
        size = shape["context"]*a.batch*8 + 1
        for name in ("train", "val"):
            np.save(root/f"{name}.npy", rng.integers(0, shape["vocab"], size, dtype=np.int32))
        mask = np.zeros(size, dtype=np.uint8)
        mask[2::4] = 1
        np.save(root/"mask.npy", mask)
        for i in range(a.rounds):
            for masked in (False, True):
                for fast in {"both": (False, True), "fast": (True,), "reference": (False,)}[a.mode]:
                    for variant, config in variants:
                        result = measure(root, config, a.steps, a.batch, masked, fast)
                        result.update(variant=variant, round=i+1)
                        report["results"].append(result)
                        print(json.dumps(result), flush=True)
            variants = variants[1:] + variants[:1]
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        with a.out.open("x", encoding="utf8") as file:
            json.dump(report, file, indent=2, allow_nan=False)
            file.write("\n")


if __name__ == "__main__":
    main()

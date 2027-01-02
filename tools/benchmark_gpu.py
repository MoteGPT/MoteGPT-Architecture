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
    (root/"latest.pt").unlink()
    events = [json.loads(line) for line in stream.getvalue().splitlines()]
    timed = [e for e in events if e["event"] == "step"][4:]
    live = [e["live_cuda_bytes"] for e in timed]
    result = events[-1]
    return {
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
    a = cli.parse_args()
    if not (6 <= a.steps <= 200 and 1 <= a.batch <= 16):
        cli.error("Use 6..200 steps and a batch of 1..16")
    shape = json.loads((Path(__file__).resolve().parents[1]/"foundation/profiles.json").read_text())[a.profile]
    print(json.dumps(dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, **vars(a))))
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        rng = np.random.default_rng(41)
        size = shape["context"]*a.batch*8 + 1
        for name in ("train", "val"):
            np.save(root/f"{name}.npy", rng.integers(0, shape["vocab"], size, dtype=np.int32))
        mask = np.zeros(size, dtype=np.uint8)
        mask[2::4] = 1
        np.save(root/"mask.npy", mask)
        for masked in (False, True):
            for fast in {"both": (False, True), "fast": (True,), "reference": (False,)}[a.mode]:
                print(json.dumps(measure(root, shape, a.steps, a.batch, masked, fast)), flush=True)


if __name__ == "__main__":
    main()

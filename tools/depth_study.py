"""Paired associative recall with tied, shallow and untied Native decoders."""
import argparse
import gc
import io
import json
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch

if __package__:
    from . import cloud_train as trainer
else:
    import cloud_train as trainer


CONTEXT = 20
BATCH = 64
TRIALS = {"shallow": (2, 1), "loop": (2, 2), "dense": (4, 1)}


def examples(seed, count, pairs):
    """Same query twice. Exchange the answer with a distractor in the twin."""
    rng = np.random.default_rng(seed)
    keys = rng.random((count, 16)).argsort(axis=1)[:, :pairs] + 2
    values = rng.random((count, 32)).argsort(axis=1)[:, :pairs] + 18
    query = rng.integers(0, pairs, size=count)
    other = (query + rng.integers(1, pairs, size=count)) % pairs
    row = np.arange(count)
    prompts = np.zeros((count, 2*pairs+3), dtype=np.int32)
    prompts[:, 0] = 1
    prompts[:, 1:-2:2] = keys
    prompts[:, 2:-2:2] = values
    prompts[:, -2] = 50
    prompts[:, -1] = keys[row, query]
    twin = prompts.copy()
    twin[row, 2*query+2] = values[row, other]
    twin[row, 2*other+2] = values[row, query]
    return np.stack((prompts, twin), axis=1), np.stack((values[row, query], values[row, other]), axis=1)


def save_rows(root, name, prompts, answers):
    n, length = prompts.shape
    data = np.zeros(n*CONTEXT+1, dtype=np.int32)
    rows = data[:-1].reshape(n, CONTEXT)
    rows[:, :length] = prompts
    rows[:, length] = answers
    mask = np.zeros(len(data), dtype=np.uint8)
    mask[length::CONTEXT] = 1
    np.save(root/f"{name}.npy", data)
    np.save(root/f"{name}.mask.npy", mask)


def dataset(root, seed, steps):
    prompts, answers = examples(seed, BATCH*steps, 4)
    save_rows(root, "train", prompts[:, 0], answers[:, 0])
    heldout = {n: examples(seed + 10000 + n, 1024, n) for n in (4, 8)}
    seen = {r.tobytes() for r in prompts[:, 0]}
    x, y = heldout[4]
    if any(r.tobytes() in seen for r in x.reshape(-1, x.shape[-1])):
        raise ValueError("Held-out prompt was used in training")
    save_rows(root, "val", x[:, 0], y[:, 0])
    return heldout


@torch.no_grad()
def evaluate(net, data, device):
    prompts, truth = data
    x = torch.from_numpy(prompts.reshape(-1, prompts.shape[-1])).long()
    guesses = torch.cat([net(batch.to(device))[0][:, -1].argmax(-1).cpu()
                         for batch in x.split(128)]).view(-1, 2).numpy()
    hits = guesses == truth
    return {"pairs": len(hits), "correct": int(hits.sum()), "both_correct": int(hits.all(1).sum())}


def run(root, seed, steps, variant, heldout, device):
    layers, passes = TRIALS[variant]
    checkpoint = root/"last.pt"
    args = ["--train", str(root/"train.npy"), "--validation", str(root/"val.npy"),
            "--train-mask", str(root/"train.mask.npy"), "--validation-mask", str(root/"val.mask.npy"),
            "--checkpoint", str(checkpoint), "--device", device, "--steps", str(steps),
            "--seed", str(seed), "--micro-batch", str(BATCH), "--context", str(CONTEXT),
            "--save-every", str(steps), "--val-batches", "16", "--schedule-steps", str(steps),
            "--warmup", "10", "--lr", "0.001", "--vocab", "64", "--layers", str(layers),
            "--passes", str(passes)]
    if device == "cpu":
        args += ["--precision", "fp32"]
    else:
        args += ["--precision", "bf16", "--fused-adamw", "--fast"]
    config = trainer.parser().parse_args(args)
    gc.collect()
    log = io.StringIO()
    with redirect_stdout(log):
        trainer.run(config)
    result = json.loads(log.getvalue().splitlines()[-1])
    if result["status"] != "complete" or result["processed_target_tokens"] != steps*BATCH:
        raise RuntimeError("Incomplete run or target count mismatch")
    cfg, count = trainer.geometry(config)
    net = trainer.depth.install(trainer.Nano1M(cfg)).eval().to(device)
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    net.load_state_dict(state["model"])
    row = {
        "seed": seed, "variant": variant, "unique_blocks": layers, "calls": layers*passes,
        "parameters": count, "checkpoint_bytes": checkpoint.stat().st_size,
        "validation_loss": result["validation_loss"],
        "recall": {str(n): evaluate(net, xy, device) for n, xy in heldout.items()},
    }
    checkpoint.unlink()
    return row


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", choices=["cpu", "cuda:0"], required=True)
    cli.add_argument("--steps", type=int, default=400)
    cli.add_argument("--seeds", type=int, nargs="+", default=[41, 42, 43])
    cli.add_argument("--out", type=Path, required=True)
    a = cli.parse_args()
    if (not 12 <= a.steps <= 2000 or len(set(a.seeds)) != len(a.seeds)
            or not 1 <= len(a.seeds) <= 10 or any(not 0 <= s < 2**31 for s in a.seeds)):
        cli.error("Use 12..2000 steps and 1..10 distinct seeds")
    if a.out.exists():
        cli.error("Use a new report path")
    report = {
        "device": torch.cuda.get_device_name(0) if a.device != "cpu" else "cpu",
        "torch": str(torch.__version__), "numpy": np.__version__, "steps": a.steps,
        "batch": BATCH, "seeds": a.seeds, "results": [],
        "sha256": {p.name: trainer.digest(p) for p in (
            Path(__file__), Path(trainer.__file__), Path(trainer.depth.__file__),
            Path(trainer.policy.__file__), trainer.NATIVE/"model.py")},
    }
    if a.device != "cpu":
        import triton
        report["triton"] = triton.__version__
        report["sha256"]["gpu_training.py"] = trainer.digest(Path(__file__).with_name("gpu_training.py"))
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        for seed in a.seeds:
            heldout = dataset(root, seed, a.steps)
            for variant in TRIALS:
                row = run(root, seed, a.steps, variant, heldout, a.device)
                report["results"].append(row)
                print(json.dumps(row), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x", encoding="utf8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()

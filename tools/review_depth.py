"""Recompute the published comparisons from local reports. Standard library only."""
import argparse
import hashlib
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("shallow", "loop", "dense")


def load(name, check_source):
    report = json.loads((ROOT/"docs/results"/name).read_text("utf8"))
    if check_source:
        paths = {p.name: p for p in (ROOT/"tools").glob("*.py")}
        paths.update({"model.py": ROOT/"modules/MoteGPT-Native/model.py",
                      "profiles.json": ROOT/"foundation/profiles.json"})
        for key, digest in report["sha256"].items():
            if hashlib.sha256(paths[key].read_bytes()).hexdigest() != digest:
                raise ValueError(f"{name}: {key} differs from the measured revision")
    return report


def summarize(check_source=False):
    perf = load("pilot-depth.json", check_source)
    expected = {(i, mask, variant) for i in range(1, 4)
                for mask in (False, True) for variant in VARIANTS}
    for row in perf["results"]:
        expected.remove((row["round"], row["masked"], row["variant"]))
        if (row["fp32_gradient_bytes"] != row["parameters"]*4 or not row["fast"]
                or row["measured_steps"] != perf["steps"]-perf["warmup"]):
            raise ValueError("Inconsistent performance measurement")
    if expected:
        raise ValueError(f"Missing measurements: {expected}")
    print("Pilot medians: variant, workload, targets/s, peak MiB, checkpoint bytes, FP32 gradient bytes")
    for variant in VARIANTS:
        for masked in (False, True):
            rows = [r for r in perf["results"] if r["variant"] == variant and r["masked"] == masked]
            fields = ("targets_s", "peak_mib", "checkpoint_bytes", "fp32_gradient_bytes")
            print(variant, "masked" if masked else "dense",
                  *(statistics.median(r[k] for r in rows) for k in fields))
    for steps in (400, 800):
        study = load(f"recall-{steps}.json", check_source)
        if study["steps"] != steps or len(study["results"]) != 9:
            raise ValueError("Unexpected recall study size")
        print(f"Recall at {steps} steps: variant, facts, pairs correct per seed, pooled rate")
        for variant in VARIANTS:
            rows = [r for r in study["results"] if r["variant"] == variant]
            if [r["seed"] for r in rows] != study["seeds"] or len(set(study["seeds"])) != 3:
                raise ValueError("Unmatched recall seeds")
            for facts in ("4", "8"):
                tests = [r["recall"][facts] for r in rows]
                if any(t["pairs"] != 1024 or not 0 <= 2*t["both_correct"] <= t["correct"] <= 2048
                       for t in tests):
                    raise ValueError("Inconsistent paired counts")
                counts = [t["both_correct"] for t in tests]
                print(variant, facts, counts, f"{sum(counts)/3072:.2%}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check-source", action="store_true", help="also check the experiment code against its hashes")
    summarize(cli.parse_args().check_source)

"""Connect model profiles to the existing memory estimates and local run receipts."""
from pathlib import Path
import math

from tools import cloud_profiles as cp

from .files import PROFILES, read


def plan(profile, global_batch, provider=None, gpu=None, gpus=None, probe=None,
         checkpointing=False, reserve=20):
    from .runtime import geometry
    if bool(provider)==bool(probe):
        raise ValueError("Select exactly one of --provider or --probe")
    if provider:
        if not gpu:
            raise ValueError("Specify a catalog GPU for --provider")
        devices=cp.catalog_devices(provider,gpu,1 if gpus is None else gpus)
    else:
        if gpu or gpus is not None:
            raise ValueError("A hardware probe uses all visible devices")
        devices=cp.probe(probe)
    shape = PROFILES[profile]
    _, count = geometry(profile)
    executed = shape["layers"] * shape.get("passes", 1)
    model = cp.Model(count,executed,shape["width"],shape["heads"],shape["context"],
                     shape["vocab"],checkpoint=checkpointing)
    report = cp.plan(devices,model,global_batch,reserve_percent=reserve,native_runner=True)
    estimate = report["selected"]
    output = {"status":report["status"],"profile":profile,"parameters":count,"devices":report["devices"],
              "unique_blocks": shape["layers"], "executed_blocks": executed,
              "fp32_gradient_bytes_per_rank": count * 4,
              "precision":report["precision"],"positions_per_update":global_batch*shape["context"],
              "reserve_percent":reserve, "estimate":estimate, "warnings":report["warnings"]}
    if estimate:
        world = len(devices)
        mb, accum = estimate["micro_batch"], estimate["gradient_accumulation"]
        if world*mb*accum!=global_batch:
            raise RuntimeError("Planner changed global batch")
        args = (["torchrun","--standalone",f"--nproc-per-node={world}","-m","foundation","train","--ddp"]
                if world>1 else ["python","-m","foundation","train"])
        args.extend(["--device","cuda" if world>1 else "cuda:0","--precision",report["precision"],
                     "--batch",str(mb),"--accum",str(accum),"--every","1","--steps","2",
                     "--data",f"datasets/{profile}","--out",f"runs/{profile}-smoke"])
        if checkpointing:
            args.append("--checkpointing")
        output["example_smoke_argv"] = args
        output["disk_bytes_weights_previous_latest_best_approx"] = 32*count
    return output


def budget(run: Path, hours: float, reserve: int=20, node_hourly: float | None=None):
    if (not math.isfinite(hours) or not 0<hours<=8760 or not 10<=reserve<=90 or
            (node_hourly is not None and (not math.isfinite(node_hourly) or node_hourly<0))):
        raise ValueError("Invalid hours, reserve or whole-node price")
    r,recipe = read(run/"result.json"),read(run/"recipe.json")
    if not r["run_target_tokens_s"]>0:
        raise ValueError("No useful throughput measured")
    seconds = hours*3600*(1-reserve/100)
    output = {"profile":recipe["profile"],"task":recipe["task"],"device":recipe["device"],
              "precision":recipe["precision"],"ranks":r["world_size"],
              "measured_targets_s":r["run_target_tokens_s"],"usable_seconds":seconds,
              "estimated_target_exposures":math.floor(seconds*r["run_target_tokens_s"]),
              "scope":"Last invocation on the same hardware, data and settings only. Includes validation and saves. Repeats count. No cloud allocation."}
    if node_hourly is not None:
        output["max_node_cost"]=hours*node_hourly
    return output

"""Reproducible GPU-only Pilot comparison on sealed controls and MoteEval."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import random

import torch

from .acceptance import accept
from .diagnostic import diagnose
from .evaluate import compare, evaluate
from .files import read, sha, write
from .gpu_checks import check_graph
from .pair_eval import run as score_pairs
from .runtime import Engine, export, verify_export

VARIANTS = ("pilot-1","pilot-sft","pilot-dialogue","pilot-pairs","pilot-transfer")
MODEL_DATA = ("data-pilot","sft-pilot","sft-dialogue","sft-pairs","sft-transfer")


def order_control(bundle, device):
    """Ask for either entry under both permutations. Never use as a training source."""
    engine = Engine(bundle,device,cuda_graph=True)
    rng = random.Random(231431)
    labels = "Гранит Кварц Лён Риф Оникс Графит Турмалин Воск Опал Вишня Альбатрос Шёлк".split()
    results = []
    for i in range(32):
        names = rng.sample(labels,2)
        values = list(map(str,rng.sample(range(81000,99000),2)))
        correct, predictions = [], []
        for order in [(0,1),(1,0)]:
            facts = " ".join(f"Партия «{names[j]}» содержит {values[j]} деталей." for j in order)
            for requested in (0,1):
                prompt = facts + f" Сколько деталей в партии «{names[requested]}»? Укажи только число."
                reply=engine.generate([{"role":"user","content":prompt}],limit=16)
                predictions.append(reply.content.strip())
                correct.append(predictions[-1]==values[requested])
        results.append({"names":names,"values":values,"predictions":predictions,"correct":correct})
    return {"groups":len(results), "all_four":sum(all(r["correct"]) for r in results),
            "answers":sum(sum(r["correct"]) for r in results), "details":results}


def release_criteria(scores, diagnostics, criteria):
    bounds=criteria["required"]
    values={
        "pair_exact_both_min":scores["both_exact"],
        "positive_paired_margin_min":scores["positive_paired_margin"],
        "assistant_nll_max":diagnostics["assistant"]["validation"]["mean_nll"],
        "english_dense_nll_max":diagnostics["dense"]["validation-en"]["mean_nll"],
        "repetition_max":diagnostics["repeated"],"no_empty":diagnostics["empty"]==0,
        "novel_short_exact_min":diagnostics["exact"]}
    failed=[]
    for name,value in values.items():
        required=bounds[name]
        ok=value>=required if name.endswith("_min") else value<=required if name.endswith("_max") else value==required
        if not ok:
            failed.append(name)
    return {"criteria":bounds,"observed":values,"failed":failed,"passed":not failed}


def trial(root: Path, suite: Path, requests: Path, out: Path, device: str):
    if torch.device(device).type != "cuda" or not torch.cuda.is_available():
        raise ValueError("This trial requires CUDA. No fallbacks.")
    torch.cuda.set_device(device)
    criteria=read(root/"cuda/transfer-criteria.json")
    pairs=root/"source-transfer/unseen.jsonl"
    if sha(pairs)!=criteria["unseen_sha256"]:
        raise ValueError("The sealed question file changed")
    candidate_dir=root/"pilot-transfer"
    result=read(candidate_dir/"result.json")
    recipe=read(candidate_dir/"recipe.json")
    train=read(root/"sft-transfer/manifest.json")["splits"]["train"]
    global_batch=recipe["batch"]*recipe["accum"]*result["world_size"]
    expected=(train["windows"]+global_batch-1)//global_batch
    if (result["status"]!="complete" or result["completed_steps"]!=expected
            or recipe["horizon"]!=expected or result["processed_target_tokens"]<train["targets"]):
        raise ValueError("Transfer needs one complete pass before evaluation")
    out.mkdir(exist_ok=False,parents=True)
    receipt={"device":device,"gpu":torch.cuda.get_device_name(device),"held_out":sha(pairs),
             "suite":sha(suite),"requests":sha(requests),"torch":str(torch.__version__),
             "criteria_sha":sha(root/"cuda/transfer-criteria.json"),"models":{}}
    for model,dataset in zip(VARIANTS,MODEL_DATA):
        d=root/model
        bundle=d/"bundle"
        ckpt=d/("latest.best.pt" if model in ("pilot-1","pilot-sft") else "latest.pt")
        if model=="pilot-transfer" and not bundle.exists():
            export(ckpt, root/dataset, bundle, device)
        metrics=out/model
        metrics.mkdir()
        check=verify_export(bundle,ckpt,root/dataset,device)
        if model=="pilot-transfer" and check["step"]!=expected:
            raise ValueError("The evaluated snapshot is not the final update")
        write(metrics/"verified.json",check)
        print(model,"export OK",flush=True)
        s=score_pairs(bundle,pairs,metrics/"pairs.json",device)["overall"]
        order=order_control(bundle,device)
        write(metrics/"order.json",order)
        print(model,"pairs",s,"order",order["all_four"],flush=True)
        diag=diagnose(bundle,root/"data-pilot",root/"sft-pilot",metrics/"diagnostic.json",
                      device,limit=64,cuda_graph=True)
        receipt["models"][model]={"paired":s,"diagnostic":diag,
            "order":{k:v for k,v in order.items() if k!="details"}}
        if model=="pilot-transfer":
            receipt["verdict"]=release_criteria(s,diag,criteria)
        write(out/"progress.json",receipt)
        gc.collect()
        torch.cuda.empty_cache()
    for model in VARIANTS:
        print(model,"MoteEval",flush=True)
        metrics=out/model
        bundle=root/model/"bundle"
        groups=evaluate(bundle,suite,requests,metrics/"evaluation",device,limit=128,cuda_graph=True)
        receipt["models"][model]["mote_eval"]=groups
        if model!=VARIANTS[0]:
            compare(suite,out/VARIANTS[0]/"evaluation",metrics/"evaluation",metrics/"comparison.json")
        write(out/"progress.json",receipt)
        gc.collect()
        torch.cuda.empty_cache()
    candidate=root/"pilot-transfer/bundle"
    receipt["graph"]=check_graph(candidate,out/"graph.json",device,repeats=5,steps=32)
    receipt["http"]=accept(candidate,out/"api.json",device)
    write(out/"results.json",receipt)
    print(json.dumps(receipt["verdict"]),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("runs/foundation"))
    parser.add_argument("--suite",type=Path,required=True)
    parser.add_argument("--requests",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--device",default="cuda:0")
    trial(**vars(parser.parse_args()))

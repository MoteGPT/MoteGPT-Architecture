"""CUDA-only free generation and matched/changed likelihood on private record pairs."""
from collections import defaultdict
import json
from pathlib import Path
import statistics

import torch
from torch.nn import functional as F

from .codec import EOS, PAD
from .files import sha, write
from .runtime import Engine


@torch.no_grad()
def score_choices(engine, items):
    """Mean log likelihood of the last answer (including EOS), not earlier dialogue."""
    codec = engine.codec
    tokenized = []
    for messages, _ in items:
        prefix, _ = codec.conversation(messages,prompt=True)
        for _, answer in items:
            ids = prefix + codec.encode(answer) + [EOS]
            tokenized.append((ids,len(prefix)))
    width = max(len(ids) for ids,_ in tokenized)
    if width>engine.context:
        raise ValueError("Counterfactual exceeds context")
    x = torch.tensor([ids+[PAD]*(width-len(ids)) for ids,_ in tokenized],device=engine.device)
    starts = torch.tensor([p for _,p in tokenized],device=engine.device)
    ends = torch.tensor([len(ids) for ids,_ in tokenized],device=engine.device)
    pos = torch.arange(1,width,device=engine.device)[None,:]
    labels = (pos>=starts[:,None]) & (pos<ends[:,None])
    logits,_ = engine.model(x[:,:-1])
    losses = F.cross_entropy(logits.transpose(1,2),x[:,1:],reduction="none")
    scores = -(losses*labels).sum(dim=1)/labels.sum(dim=1)
    if not torch.isfinite(scores).all().item():
        raise ValueError("Nonfinite answer likelihood")
    return scores.view(2,2)


def summarize(rows):
    return {"pairs":len(rows), "exact_answers":sum(sum(r["correct"]) for r in rows),
            "both_exact":sum(all(r["correct"]) for r in rows),
            "changed_response":sum(r["changed"] for r in rows),
            "ranked_correctly_both_ways":sum(r["both_ranked"] for r in rows),
            "positive_paired_margin":sum(r["margin"]>0 for r in rows),
            "mean_paired_margin":statistics.mean(r["margin"] for r in rows)}


def run(bundle: Path, pairs: Path, out: Path, device="cuda:0", limit=16):
    if torch.device(device).type != "cuda" or not torch.cuda.is_available():
        raise ValueError("Requires CUDA")
    if out.exists():
        raise FileExistsError(out)
    engine = Engine(bundle,device,cuda_graph=True)
    records = [json.loads(line) for line in pairs.read_text("utf8").splitlines()]
    if not records or len({r["id"] for r in records})!=len(records):
        raise ValueError("Empty suite or repeated ID")
    details,groups = [],defaultdict(list)
    for record in records:
        items = record["items"]
        if len(items)!=2 or items[0][1]==items[1][1] or items[0][0]==items[1][0]:
            raise ValueError("A pair must change both evidence and answer")
        replies = [engine.generate(msgs,limit).content.strip() for msgs,_ in items]
        correct = [s==item[1] for s,item in zip(replies,items)]
        scores = score_choices(engine, items)
        diffs = scores.diagonal()-scores.flip(1).diagonal()
        row = dict(id=record["id"],family=record["family"],correct=correct,
                   changed=replies[0]!=replies[1],replies=replies,
                   scores=scores.tolist(),both_ranked=bool((diffs>0).all().item()),
                   margin=diffs.mean().item())
        details.append(row)
        groups[row["family"]].append(row)
    result = dict(bundle=sha(bundle/"manifest.json"),suite=sha(pairs),device=device,
                  token_limit=limit,mode="greedy, independent CUDA graph requests",
                  overall=summarize(details),by_family={k:summarize(v) for k,v in groups.items()})
    out.parent.mkdir(parents=True,exist_ok=True)
    write(out,{**result,"details":details})
    return result

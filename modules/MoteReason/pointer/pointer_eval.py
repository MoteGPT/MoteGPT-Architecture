"""Frozen P1 trajectory stress: new graph identities, labels never passed to model.
2/4/5/6/7/8 hops were unseen in training. Post-hoc diagnostic, not prereg gate.
"""
from pathlib import Path
import argparse,hashlib,json,time
import numpy as np
import torch
from pointer import SYMBOLS,B,SEEDS,graph_data,restore

N=2048
STEPS=8
SEED=2026122603

def canonical_seen():
    seen=set()
    for part in graph_data():
        for src,dst in zip(part["src"],part["dst"]):
            f=np.empty(SYMBOLS,np.uint8);f[src]=dst;seen.add(f.tobytes())
    return seen

def challenge_data():
    rng=np.random.default_rng(SEED);seen=canonical_seen()
    challenge={}
    base=[];relabeled=[];names=[]
    for i in range(N):
        while True:
            c=rng.permutation(SYMBOLS);f=np.empty(SYMBOLS,np.uint8);f[c]=np.roll(c,-1)
            if f.tobytes() not in seen:seen.add(f.tobytes());break
        while True:
            p=rng.permutation(SYMBOLS)
            fp=np.empty(SYMBOLS,np.uint8);fp[p]=p[f]
            if fp.tobytes() not in seen:seen.add(fp.tobytes());break
        base.append(f);relabeled.append(fp);names.append(p)
    def pack(maps,start=None):
        maps=np.asarray(maps,dtype=np.uint8)
        if start is None:start=rng.integers(SYMBOLS,size=len(maps))
        # Table positions independent of symbol names and of original training order.
        src=np.stack([rng.permutation(SYMBOLS) for _ in maps])
        dst=np.take_along_axis(maps,src,axis=1).astype(np.int64)
        labels=[]
        s=np.array(start,copy=True,dtype=np.int64)
        for _ in range(STEPS):
            s=maps[np.arange(len(maps)),s].astype(np.int64)
            labels.append(s.copy())
        return {"map":maps,"src":src,"dst":dst,"start":np.asarray(start,dtype=np.int64),
                "labels":np.stack(labels,axis=1)}
    challenge["new_cycles"]=pack(base)
    names=np.array(names,dtype=np.int64)
    relabel_start=names[np.arange(N),challenge["new_cycles"]["start"]]
    challenge["symbol_relabeling"]=pack(relabeled,relabel_start)
    challenge["new_start_same_cycles"]=pack(base,(challenge["new_cycles"]["start"]+rng.integers(1,SYMBOLS,size=N))%SYMBOLS)
    random_maps=[]
    for _ in range(N):
        while True:
            f=rng.integers(SYMBOLS,size=SYMBOLS,dtype=np.uint8)
            # OOD non-permutations only, allowing merges and self-loops.
            if len(set(f))<SYMBOLS and f.tobytes() not in seen:
                seen.add(f.tobytes());break
        random_maps.append(f)
    challenge["ood_nonbijective"]=pack(random_maps)
    # Exact graph-disjoint identities except deliberate same-cycle new-start control.
    for p in challenge.values():
        p["sha"]=hashlib.sha256(b"".join(p[k].astype(np.uint8).tobytes() for k in ("map","src","dst","start","labels"))).hexdigest()
    return challenge,names

@torch.inference_mode()
def rollout(model,src,dst,start,steps,marker=3):
    """Loop a frozen model; existing learned marker 3 for all depth>1."""
    if type(steps) is not int or not 1<=steps<=8 or marker not in (1,3):
        raise ValueError("supported frozen diagnostic steps1..8 and marker1/3")
    h=torch.full_like(start,marker)
    s,k,v=model.prepare(src,dst,start,h)
    result=[]
    for _ in range(steps):
        s=model.loop(s,k,v)
        result.append(model.logits(s))
    return torch.stack(result,dim=1)

@torch.inference_mode()
def score(model,p,marker):
    pieces=[]
    for i in range(0,len(p["src"]),B):
        z=[torch.from_numpy(p[k][i:i+B]) for k in ("src","dst","start")]
        pieces.append(rollout(model,*z,STEPS,marker).argmax(-1).cpu().numpy())
    pred=np.concatenate(pieces,axis=0)
    return pred

def run(root,out):
    torch.set_num_threads(1)
    if out.exists():raise FileExistsError(out)
    challenge,names=challenge_data()
    result={"scope":"POST-HOC frozen extensions. All new graph identities disjoint from all original partitions except deliberate new start on same NEW graph. h=2,4,5,6,7,8 were not supervised depths. Hops explicitly supplied, not inferred.",
            "marker":"reuse learned marker 3 for all steps; repeat same block unchanged",
            "graph_count_per_case":N,"new_cases":list(challenge),"challenge_sha":{k:p["sha"] for k,p in challenge.items()},
            "rows":[]}
    for seed in SEEDS:
        d=root/f"query_loop-{seed}";p=d/"weights.npz"
        original=json.loads((d/"RESULT.json").read_text())
        digest=original["weight_sha"]
        if not isinstance(digest,str) or len(digest)!=64:raise ValueError("invalid checkpoint digest")
        model=restore(p,expected_sha=digest)
        rec={"seed":seed,"weight_sha":digest,"cases":{}}
        pred0=None
        for k,case in challenge.items():
            preds=score(model,case,3)
            correctness=preds==case["labels"]
            rec["cases"][k]={"examples":N,"correct_by_hop":correctness.sum(0).tolist(),
                "all_8_correct":int(correctness.all(1).sum()),"pred_sha":hashlib.sha256(preds.astype(np.uint8).tobytes()).hexdigest()}
            if k=="new_cycles":pred0=preds
            if k=="symbol_relabeling":
                equiv=preds==names[np.arange(N)[:,None],pred0]
                rec["symbol_equivariance_correct_by_hop"]=equiv.sum(0).tolist()
        with p.open("rb") as f:raw=f.read((1<<20)+1)
        if len(raw)>1<<20 or hashlib.sha256(raw).hexdigest()!=digest:raise RuntimeError("changed input checkpoint")
        result["rows"].append(rec)
        print(json.dumps(rec,allow_nan=False),flush=True)
    out.write_text(json.dumps(result,indent=2,allow_nan=False))

def query(path,mapping,start,hops):
    torch.set_num_threads(1)
    f=np.array([int(x) for x in mapping.split(",")],dtype=np.int64)
    if f.shape!=(SYMBOLS,) or any((f<0)|(f>=SYMBOLS)) or not 0<=start<SYMBOLS:
        raise ValueError("mapping must be exactly 16 comma-separated destinations 0..15; start 0..15")
    src=torch.arange(SYMBOLS,dtype=torch.long)[None,:];dst=torch.from_numpy(f)[None,:]
    model=restore(path/"weights.npz")
    logits=rollout(model,src,dst,torch.tensor([start]),hops,1 if hops==1 else 3)
    pred=logits.argmax(-1)[0].tolist()
    return {"start":start,"requested_hops":hops,"predicted_chain":pred,"answer":pred[-1],
            "note":"synthetic graph task, explicit repeated learned attention; no broad language/reasoning claim"}

def main():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest="cmd",required=True)
    c=s.add_parser("challenge");c.add_argument("--results",type=Path,required=True);c.add_argument("--out",type=Path,required=True)
    q=s.add_parser("query");q.add_argument("--artifact",type=Path,required=True);q.add_argument("--mapping",required=True);q.add_argument("--start",type=int,required=True);q.add_argument("--hops",type=int,required=True)
    a=p.parse_args()
    if a.cmd=="challenge":run(a.results,a.out)
    else:print(json.dumps(query(a.artifact,a.mapping,a.start,a.hops),ensure_ascii=False,indent=2))
if __name__=="__main__":main()

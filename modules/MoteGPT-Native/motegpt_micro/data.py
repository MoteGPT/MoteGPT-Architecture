"""Explicit synthetic endpoint tasks, deterministic split and collision audit."""
import hashlib
import numpy as np
from .model import CONTEXT

TASKS=("lookup","twohop","mod16","position")
def row(rng,task,split):
    x=rng.integers(80,96,size=CONTEXT,dtype=np.int64)
    x[0]=task+2
    if task==0:
        keys=rng.choice(np.arange(16,32),size=9,replace=False)
        vals=rng.integers(32,48,size=9)
        records=np.stack((keys,vals,np.full(9,8)),axis=1).reshape(-1)
        offset=int(rng.integers(2,15));x[offset:offset+len(records)]=records
        j=int(rng.integers(9));x[-3:]=[9,keys[j],10];y=vals[j]
        semantic=(task,tuple(sorted(zip(map(int,keys),map(int,vals)))),int(keys[j]))
    elif task==1:
        nodes=rng.choice(np.arange(16,32),size=9,replace=False)
        # Permutation cycle gives unambiguous two-hop for every queried key.
        ring=np.roll(nodes,-1)
        perm=rng.permutation(9)
        rec=np.stack((nodes[perm],ring[perm],np.full(9,8)),axis=1).reshape(-1)
        offset=int(rng.integers(2,15));x[offset:offset+len(rec)]=rec
        j=int(rng.integers(9));x[-3:]=[9,nodes[j],10];y=nodes[(j+2)%9]
        semantic=(task,tuple(sorted(zip(map(int,nodes),map(int,ring)))),int(nodes[j]))
    elif task==2:
        while True:
            a,b=map(int,rng.integers(0,16,size=2))
            # Unordered operand pair split: holdout cannot repeat a training
            # pair in reverse order. About 1/5 of pairs held out.
            test=(min(a,b)*16+max(a,b))%5==0
            if test==(split=="test"):break
        x[-5:]=[9,32+a,11,32+b,10];y=32+(a+b)%16
        semantic=(task,min(a,b),max(a,b))
    else:
        vals=rng.integers(32,48,size=9)
        offset=int(rng.integers(2,14));x[offset:offset+10]=np.r_[12,vals]
        first=bool(rng.integers(2));x[-3:]=[9,13 if first else 14,10];y=vals[0 if first else -1]
        semantic=(task,tuple(map(int,vals)),first)
    return x,int(y),semantic

def dataset(seed,n,seen=None,split="train"):
    if split not in ("train","test"):raise ValueError("Invalid split")
    rng=np.random.default_rng(seed)
    xs=[];ys=[];ts=[]
    old_prompt,old_semantic=(set(),set()) if seen is None else seen
    prompts=set();semantic_set=set()
    for i in range(n):
        while True:
            x,y,semantic=row(rng,i%len(TASKS),split)
            digest=hashlib.sha256(x.tobytes()).digest()
            if digest not in old_prompt and digest not in prompts and semantic not in old_semantic:
                prompts.add(digest);semantic_set.add(semantic);break
        xs.append(x);ys.append(y);ts.append(i%len(TASKS))
    order=rng.permutation(n)
    return np.stack(xs)[order],np.asarray(ys,dtype=np.int64)[order],np.asarray(ts,dtype=np.int64)[order],(prompts,semantic_set)
def fingerprint(*arrays):
    h=hashlib.sha256()
    for a in arrays:
        h.update(str(a.shape).encode());h.update(str(a.dtype).encode());h.update(a.tobytes())
    return h.hexdigest()

"""Control A and F with the local 30,003-token vocabulary. No checkpoint is deployed."""
import argparse
from dataclasses import replace
import hashlib
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from .ablation import low_priority,DATA,OUT,MODELS,digest,TOKENIZER_SHA256
from .network import MoteV3,MoteV3Research

class Pack:
    def __init__(self,length=384):
        self.length=length
        self.train=[np.memmap(f,mode='r',dtype='<u2') for f in sorted((DATA/'shards').glob('shard_*.bin'))]
        self.val=np.memmap(DATA/'val.bin',mode='r',dtype='<u2')
        if not self.train or digest((DATA/'tokenizer.json').read_bytes())!=TOKENIZER_SHA256:
            raise ValueError('Corpus or tokenizer missing')
        self.test_starts=np.random.default_rng(10800002).integers(0,len(self.val)-length,32)
    def draw(self,seed,n):
        rng=np.random.default_rng(991220+seed)
        return [(int(j),int(rng.integers(0,len(self.train[j])-self.length))) for j in rng.integers(len(self.train),size=n)]
    def read(self,source,start,h):
        raw=source[start:start+self.length+1]
        h.update(raw.tobytes())
        x=torch.tensor(raw.astype(np.int64))
        return x[:-1][None,:],x[1:]

@torch.no_grad()
def check(net,pack):
    net.eval()
    h=hashlib.sha256()
    losses=[]
    hits=0
    for start in pack.test_starts:
        x,y=pack.read(pack.val,start,h)
        z=net(x)[0][0]
        losses.append(F.cross_entropy(z,y).item())
        hits+=int((z.argmax(-1)==y).sum())
    return dict(valid=sum(losses)/len(losses),correct=hits,targets=len(losses)*pack.length,val_sha=h.hexdigest())

def run(pack,name,seed,n,rest):
    torch.manual_seed(seed)
    c=replace(MODELS[name],vocab=30003)
    net=(MoteV3 if name=='F' else MoteV3Research)(c)
    params=sum(p.numel() for p in net.parameters())
    opt=torch.optim.AdamW(net.parameters(),lr=.0012,weight_decay=.05,betas=(.9,.95))
    order=pack.draw(seed,n)
    outputs=[]
    h=hashlib.sha256()
    start=time.monotonic()
    work=0.
    for i,(shard,offset) in enumerate(order):
        if (OUT/'PAUSE_TOKEN').exists():raise SystemExit('Paused by marker')
        begin=time.monotonic()
        x,y=pack.read(pack.train[shard],offset,h)
        net.train()
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]['lr']=.0012*min(1,(i+1)/100)*(.1+.9*math.cos(.5*math.pi*i/n)**2)
        loss=F.cross_entropy(net(x)[0][0],y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        work+=time.monotonic()-begin
        if (i+1) in (n//2,n):
            results=check(net,pack)
            outputs.append(dict(step=i+1,**results))
        if (i+1)%200==0 or (i+1) in (1,20,n):
            print(name,seed,i+1,round(loss.item(),4),round(time.monotonic()-start,1),
                  round(outputs[-1]['valid'],4) if outputs else '-',flush=True)
        time.sleep(rest*(time.monotonic()-begin))
    return dict(name=name,seed=seed,steps=n,vocab=c.vocab,tokens=n*pack.length,train_sha=h.hexdigest(),
             tokenizer=TOKENIZER_SHA256,params=params,metrics=outputs,train_seconds=work,seconds=time.monotonic()-start)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--steps',type=int,default=2000)
    p.add_argument('--rest',type=float,default=.85)
    args=p.parse_args()
    low_priority()
    pack=Pack()
    for seed,order in [(1211,'AF'),(1243,'FA'),(7891,'AF')]:
        for variant in order:
            path=OUT/f'bpe_{args.steps}_{seed}_{variant}.json'
            if path.exists():continue
            val=run(pack,variant,seed,args.steps,args.rest)
            tmp=path.with_suffix('.tmp')
            tmp.write_text(json.dumps(val,indent=2),encoding='utf8')
            tmp.replace(path)

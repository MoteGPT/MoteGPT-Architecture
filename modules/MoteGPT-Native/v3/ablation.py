"""Single-thread CPU ablation on bytes from local train and validation files.

Intentionally small enough to run alongside the active GPU job. No model is deployed.
"""
from pathlib import Path
import argparse, ctypes, hashlib, json, math, os, time
import numpy as np
import torch
import torch.nn.functional as F
from .research.candidate_v3 import Config, MoteV3Research
from .network import MoteV3
from v2.tokenizer_v2 import load_tokenizer, TOKENIZER_SHA256

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'v3/results'
DATA=ROOT.parent/'MachineLearning/data'
MODELS={
    'A': Config(vocab=256,d=128,layers=4,q=8,kv=2,f=472,window=96,global_every=1,max_positions=512),
    'B': Config(vocab=256,d=96,layers=6,q=6,kv=2,f=432,window=96,global_every=1,max_positions=512),
    'C': Config(vocab=256,d=96,layers=6,q=6,kv=2,f=432,window=96,global_every=3,max_positions=512),
    'D': Config(vocab=256,d=128,layers=4,q=8,kv=2,f=472,window=96,global_every=4,max_positions=512),
    'E': Config(vocab=256,d=128,layers=4,q=8,kv=2,f=472,window=96,global_every=2,max_positions=512),
    'F': Config(vocab=256,d=128,layers=4,q=8,kv=2,f=472,window=96,global_every=4,max_positions=512),
}

def low_priority():
    if os.name=='nt':
        k=ctypes.windll.kernel32
        if not k.SetPriorityClass(ctypes.c_void_p(-1),0x00004000):raise ctypes.WinError()
    torch.set_num_threads(1)

def digest(a):
    return hashlib.sha256(a).hexdigest()

def corpus():
    assert digest((DATA/'tokenizer.json').read_bytes())==TOKENIZER_SHA256
    tok=load_tokenizer()
    rng=np.random.default_rng(59172)
    def sample(files, count):
        parts=[]
        for path in files:
            mm=np.memmap(path,mode='r',dtype='<u2')
            for pos in rng.integers(16,len(mm)-4097,count):
                parts.append(tok.decode(mm[pos:pos+4096].tolist()).encode('utf-8'))
        return b'\n'.join(parts)
    train=sample(sorted((DATA/'shards').glob('shard_*.bin')),3)
    val=sample([DATA/'val.bin'],48)
    return train,val

def get(data, ids, n=384):
    v=np.frombuffer(data,dtype=np.uint8)[np.asarray(ids)[:,None]+np.arange(n+1)]
    t=torch.from_numpy(v.astype(np.int64))
    return t[:,:-1],t[:,1:]

@torch.no_grad()
def val_loss(net,data,indices):
    net.eval()
    totals=[]
    for i in range(0,len(indices),2):
        x,y=get(data,indices[i:i+2])
        out,_=net(x)
        l=F.cross_entropy(out.transpose(1,2),y,reduction='none')
        totals.append(l)
    all_loss=torch.cat(totals)
    return [v.mean().item()/math.log(2) for v in (all_loss,all_loss[:,96:])]

def experiment(kind,seed,steps,train,val,rest,eval_seed=888):
    c=MODELS[kind]
    torch.manual_seed(seed)
    net=(MoteV3 if kind=='F' else MoteV3Research)(c)
    opt=torch.optim.AdamW(net.parameters(),lr=0.0012,weight_decay=.05,betas=(.9,.95))
    rg=np.random.default_rng(seed+1000)
    order=rg.integers(0,len(train)-385,(steps,2))
    dev=np.random.default_rng(eval_seed).integers(0,len(val)-385,64)
    stamp=time.monotonic()
    work=0.
    outcome={'kind':kind,'seed':seed,'steps':steps,'parameters':sum(p.numel() for p in net.parameters()),
          'config':vars(c),'train_bytes':len(train),'val_bytes':len(val),'train_sha':digest(train),
          'val_sha':digest(val),'order_sha':digest(order.tobytes()),'bpb':[],
          'eval_seed':eval_seed,'eval_sha':digest(dev.tobytes())}
    for i,ids in enumerate(order):
        if (OUT/'PAUSE_AB').exists():raise SystemExit('Paused by marker')
        begin=time.monotonic()
        net.train()
        x,y=get(train,ids)
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]['lr']=.0012*min(1,(i+1)/100)*(.1+.9*math.cos(.5*math.pi*i/steps)**2)
        out,_=net(x)
        loss=F.cross_entropy(out.flatten(0,1),y.flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        work+=time.monotonic()-begin
        if i+1 in (1,100,steps//2,steps) or (i+1)%500==0:
            bpb,tail=val_loss(net,val,dev)
            outcome['bpb'].append(dict(step=i+1,valid=bpb,tail=tail))
            print(kind,seed,i+1,round(bpb,4),round(tail,4),round(work,1),flush=True)
        if rest:time.sleep(rest*(time.monotonic()-begin))
    outcome.update(tokens=steps*768,train_seconds=work,seconds=time.monotonic()-stamp)
    return outcome

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--steps',type=int,default=2000)
    p.add_argument('--rest',type=float,default=.65)
    p.add_argument('--variants',default='ABC')
    p.add_argument('--seeds',type=int,nargs='+',default=[140,186,375])
    p.add_argument('--eval-seed',type=int,default=888)
    a=p.parse_args()
    low_priority()
    train,val=corpus()
    print('local data',len(train),len(val),flush=True)
    if not a.variants or set(a.variants)-set(MODELS):p.error('Unknown variant')
    for i,seed in enumerate(a.seeds):
        j=i%len(a.variants)
        sequence=a.variants[j:]+a.variants[:j]
        for name in sequence:
            out=OUT/f'cpu_{a.steps}_{seed}_{name}.json'
            if out.exists():continue
            rec=experiment(name,seed,a.steps,train,val,a.rest,a.eval_seed)
            tmp=out.with_suffix('.tmp')
            tmp.write_text(json.dumps(rec,indent=2),encoding='utf8')
            tmp.replace(out)


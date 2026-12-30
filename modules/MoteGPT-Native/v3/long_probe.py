"""Run the streaming model on a full input. Keep raw target and answer separate."""
import argparse, json, time, random
from pathlib import Path
import torch
from v25.architecture import load_reviewed, TOKEN, Engine25, Profile, STOP
from .stream import StreamingRequest
from .ablation import low_priority, OUT

def make(length,position,seed):
    rng=random.Random(seed)
    ids=[30000,30002]
    key=rng.randint(40000,49999)
    val=rng.randint(12000,28999)
    fact=TOKEN.encode(f' Склад {key}. Код {val}. ').ids
    suffix=[7376,7375]+TOKEN.encode(f'Найди код склада {key}. Ответь только числом.').ids+[7376,7374]
    want=length-len(ids)-len(fact)-len(suffix)
    noise=[]
    while len(noise)<want:
        record=rng.randint(50000,99999)
        value=rng.randint(30000,99999)
        noise.extend(TOKEN.encode(f' Склад {record}. Код {value}. ').ids)
    cut=int(position*want)
    ids+=noise[:cut]+fact+noise[cut:want]+suffix
    assert len(ids)==length
    return ids,str(val)

@torch.inference_mode()
def trial(m,capacity,position,method,seed,rest=0.,show=False,quiet=False):
    budget=16
    seq,answer=make(capacity-budget,position,seed)
    engine=Engine25(m,Profile())
    device=engine.device
    x=torch.tensor([seq],device=device)
    cuda=device.type=='cuda'
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    started=time.perf_counter()
    last=started
    active=0.
    def point(n):
        nonlocal last,active
        if cuda and quiet:
            torch.cuda.synchronize()
            duration=time.perf_counter()-last
            active+=duration
            time.sleep(max(.9*duration,n/13000-(time.perf_counter()-started),0.))
            last=time.perf_counter()
        if show and n%8192==0:
            print('position',n,'wall',round(time.perf_counter()-started,1),flush=True)
        if not cuda and rest:
            dt=time.perf_counter()-last
            active+=dt
            time.sleep(rest*dt)
            last=time.perf_counter()
    cache=StreamingRequest(m,capacity,2,method,engine.bank)
    strings=[]
    with engine.autocast():
        h=cache.feed(x,progress=point)
        y=m.head(h[:,0]).argmax(-1)[:,None]
        token=int(y.item())
        first=time.perf_counter()-started
        for i in range(budget):
            if token in STOP:break
            strings.append(token)
            if i+1==budget:break
            h=cache.feed(y)
            y=m.head(h[:,0]).argmax(-1)[:,None]
            token=int(y.item())
    generated=TOKEN.decode(strings).strip()
    return dict(capacity=capacity,prompt_tokens=len(seq),max_output=budget,seed=seed,
           method=method,position=position,expected=answer,answer=generated,exact=generated==answer,
           prefill_and_first_seconds=first,wall=time.perf_counter()-started,
           active_prefill_cpu_seconds=active if not cuda and active else None,cache_mib=cache.kv_bytes/2**20,
           quiet_gpu=quiet and cuda,
           gpu_peak_mib=torch.cuda.max_memory_allocated()/2**20 if cuda else None)

@torch.inference_mode()
def check(m):
    device=m.base.embed.weight.device
    engine=Engine25(m,Profile.portable())
    tokens,_=make(579,.35,18)
    x=torch.tensor([tokens],device=device)
    with engine.autocast():
        ref=m(x,2)[0]
        req=StreamingRequest(m,len(tokens),2)
        out=torch.cat([req.feed(x[:,a:b],last_only=False) for a,b in [(0,1),(1,29),(29,333),(333,579)]],1)
        error=float((ref-out).abs().max())
        greedy=(m.head(ref[:,-12:]).argmax(-1)==m.head(out[:,-12:]).argmax(-1)).sum().item()
        assert torch.isfinite(out).all()
        if device.type=='cpu':torch.testing.assert_close(ref,out,atol=.005,rtol=.001)
        assert req.position==579 and req.slots[0,0].capacity==512
        try:req.feed(x[:,:1])
        except ValueError:pass
        else:raise AssertionError('limit ignored')
        return dict(error=error,greedy_last12=greedy,slots=len(req.slots),device=str(device))

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    a.add_argument('--lengths',type=int,nargs='+',default=[2048,8192,65536])
    a.add_argument('--positions',type=float,nargs='+',default=[.5])
    a.add_argument('--methods',choices=('mixed','linear','native','hybrid'),nargs='+',default=['mixed'])
    a.add_argument('--weights',choices=('reviewed','day-best'),default='reviewed')
    a.add_argument('--rest',type=float,default=.65)
    a.add_argument('--seed',type=int,default=985)
    a.add_argument('--tag',default='first')
    a.add_argument('--quiet',action='store_true',help='Pace GPU prefill and exclude the run from speed comparisons')
    args=a.parse_args()
    if args.device=='cpu':low_priority()
    m=load_reviewed(args.device)
    if args.weights=='day-best':
        from .selected import apply_best
        apply_best(m)
    baseline=check(m)
    baseline['weights']=args.weights
    print(baseline,flush=True)
    path=OUT/f'stream_{args.device}_{args.tag}.jsonl'
    with path.open('x',encoding='utf8',buffering=1) as f:
        print(json.dumps(baseline),file=f)
        for length in args.lengths:
            for method in args.methods:
                for pos in args.positions:
                    result=trial(m,length,pos,method,args.seed,args.rest,True,args.quiet)
                    print(json.dumps(result,ensure_ascii=False),flush=True)
                    print(json.dumps(result,ensure_ascii=False),file=f)

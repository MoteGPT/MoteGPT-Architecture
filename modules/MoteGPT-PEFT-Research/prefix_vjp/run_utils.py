from pathlib import Path
import torch, json, time, sys, os, hashlib
import prefix_vjp as p
_here=Path(__file__).resolve().parent
root=Path(os.environ['MOTE_NEXT_ROOT']) if 'MOTE_NEXT_ROOT' in os.environ else _here.parent/'MoteGPT-Next'
if 'MOTE_NEXT_ROOT' not in os.environ and not root.is_dir():
    # Also support a separate local research staging tree, without embedding
    # any user machine or cloud absolute paths in the distributed scripts.
    root=_here.parent.parent/'night_inputs'/'release'/'MoteGPT-Next'
if not root.is_dir(): raise SystemExit('Set MOTE_NEXT_ROOT to the exact extracted MoteGPT-Next directory')
torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_float32_matmul_precision('highest')
SOURCE=p.bind_next(root)
from nexus import peft, engine, production_engine
from nexus.fixture import Tiny
from nexus.head import Config,NexusHead

def state(seed=55,mode='lora',dropout=0.,micro=1,backend='grouped'):
    torch.manual_seed(seed);net=Tiny().requires_grad_(False)
    spec=peft.Spec.create(mode,4,8.,dropout,'all',14)
    if mode=='qlora':
        packed=peft.make_cache(net);peft.attach(net,spec,packed_state=packed,expected_content_id=peft.content_id(packed))
    else:peft.attach(net,spec)
    peft.training(net,True)
    with torch.no_grad():
        for m in net.modules():
            if isinstance(m,peft.LoRALinear):m.B.normal_(0,.015)
    head=NexusHead(Config(width=24,heads=2,head_dim=8,vocab=30003,context=16384),copy_policy='source')
    opt=torch.optim.AdamW(list(head.parameters())+peft.trainable(net),lr=.001)
    exe=engine.Execution(peft_train=True,backbone_mode=backend,query_chunk=4,microbatch=micro,token_budget=8192)
    return net,head,opt,exe

def rows(P=128,B=4,seed=5,unique=False,extra_tail=0):
    g=torch.Generator().manual_seed(seed)
    def rnd(n):return torch.randint(99,5000,(n,),generator=g).tolist()
    prefix=[30000,30002]+rnd(P-2)
    out=[]
    for i in range(B):
        pf=prefix if not unique else [30000,30002,9000+i]+rnd(P-3)
        q=pf+[9000+i,7376,7375]+rnd(4+i%3+extra_tail)+[7376,7374]
        ans=rnd(2)+[7376,30001]
        out.append((q+ans,len(q)))
    return out

def compare(a,b):
    na,ha,oa,ea=a;nb,hb,ob,eb=b
    pa=list(ha.parameters())+peft.trainable(na);pb=list(hb.parameters())+peft.trainable(nb)
    ga=torch.cat([q.grad.ravel() if q.grad is not None else torch.zeros_like(q).ravel() for q in pa]);gb=torch.cat([q.grad.ravel() if q.grad is not None else torch.zeros_like(q).ravel() for q in pb])
    xa=torch.cat([q.detach().ravel() for q in pa]);xb=torch.cat([q.detach().ravel() for q in pb])
    # Active slot and all Adam moment differences.
    astate=[];bstate=[]
    for q,r in zip(pa,pb):
        assert (q.grad is None)==(r.grad is None)
        assert (q in oa.state)==(r in ob.state)
        if q in oa.state:
            assert float(oa.state[q]['step'])==float(ob.state[r]['step'])
            for k in ('exp_avg','exp_avg_sq'):
                astate.append(oa.state[q][k].ravel());bstate.append(ob.state[r][k].ravel())
    am,bm=torch.cat(astate),torch.cat(bstate)
    names=[k for k in na.state_dict() if not k.endswith(('.A','.B'))]
    for k in names:assert torch.equal(na.state_dict()[k],nb.state_dict()[k]),k
    return dict(max_grad=float((ga-gb).abs().max()),rel_grad=float((ga-gb).norm()/ga.norm().clamp_min(1e-30)),max_weight=float((xa-xb).abs().max()),rel_weight=float((xa-xb).norm()/xa.norm().clamp_min(1e-30)),max_adam=float((am-bm).abs().max()),rel_adam=float((am-bm).norm()/am.norm().clamp_min(1e-30)),slots=len(oa.state),params=sum(x.numel() for x in na.parameters())+sum(x.numel() for x in ha.parameters()),train_params=sum(x.numel() for x in pa))

def step(st,batch,which):
    net,head,opt,exe=st
    t=time.perf_counter();cpu=time.process_time()
    if which=='baseline':r=production_engine.optimize_step(net,head,opt,batch,'cpu',exe);stats=None
    else:r,stats=p.step(net,head,opt,batch,exe)
    return r,stats,time.perf_counter()-t,time.process_time()-cpu


def frozen_digest(net):
    h=hashlib.sha256()
    for k,v in sorted(net.state_dict().items()):
        if k.endswith((".A",".B")):continue
        h.update(k.encode());h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode());h.update(v.detach().numpy().tobytes())
    return h.hexdigest()

def gates(a,b,x,y,*,exact=False):
    r=compare(a,b);r["loss_abs"]=abs(x[0][0]-y[0][0]);assert x[0][1]==y[0][1]
    thresholds=dict(loss_abs=2e-5,max_grad=2e-5,rel_grad=1e-4,max_weight=2e-5,max_adam=2e-6)
    for key,v in thresholds.items():assert r[key]<=(0 if exact else v),(key,r[key],v)
    return r

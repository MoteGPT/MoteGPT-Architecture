"""QA ONLY: synthetic primitive and real N24/N25 head/optimizer CPU fixtures."""
import copy,json,math
from contextlib import nullcontext
from unittest.mock import patch
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode
from nexus import bank_tiles as bt

class ShapeLog(TorchDispatchMode):
    def __init__(self):self.shapes=[]
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        out=func(*args,**(kwargs or {}))
        for t in (out if isinstance(out,(tuple,list)) else (out,)):
            if torch.is_tensor(t):self.shapes.append((tuple(t.shape),str(t.dtype)))
        return out

def ordinary(ids):
    result=torch.ones_like(ids,dtype=torch.bool)
    for token in (7374,7375,7376,30000,30001,30002):result&=(ids!=token)
    return result

def dense(q,k,v,w,pos,qid,prev,kid,kprev,successors,regular,source,source_rows,labels):
    allow=(torch.arange(k.size(1))[None,:]<pos[:,None]) & torch.where(source_rows[:,None],source[None,:],regular[None,:])
    lexical=(qid[:,None]==kid[None,:]) & ordinary(qid)[:,None]
    pair=lexical & (prev[:,None]==kprev[None,:]) & prev.ge(0)[:,None] & ordinary(prev)[:,None]
    scores=torch.matmul(q,k.transpose(-1,-2))/math.sqrt(q.shape[-1])
    scores=scores+ (lexical.to(q.dtype)*w[0]+pair.to(q.dtype)*w[1])[None,:,:]
    masked=scores.masked_fill(~allow[None,:,:],-torch.inf)
    masked=torch.where(allow.any(-1)[None,:,None],masked,torch.zeros_like(masked))
    p=masked.softmax(-1)*allow[None,:,:].to(q.dtype)
    aggregate=torch.matmul(p,v)
    if labels is None:return (aggregate,)
    prob=p.mean(0)
    return aggregate,prob.max(-1).values,-(prob*prob.clamp_min(bt.EPS).log()).sum(-1),(prob*(successors[None,:]==labels[:,None])).sum(-1)

def metadata(Q,N,seed,*,empty=False,tie=False):
    rng=torch.Generator().manual_seed(seed)
    pos=torch.randint(0,N+1,(Q,),generator=rng)
    pos[0]=N
    if Q>1:pos[1]=0
    qid=torch.randint(0,7,(Q,),generator=rng);prev=torch.randint(-1,7,(Q,),generator=rng)
    kid=torch.randint(0,7,(N,),generator=rng);kprev=torch.randint(-1,7,(N,),generator=rng)
    successors=torch.randint(0,7,(N,),generator=rng)
    regular=torch.rand(N,generator=rng)>.2
    source=regular & (torch.rand(N,generator=rng)>.5)
    source_rows=torch.rand(Q,generator=rng)>.5
    lab=torch.randint(0,7,(Q,),generator=rng);lab[0]=3
    if Q>1:qid[1]=7374;prev[0]=7375
    if N>2:kid[2]=30000;successors[1]=7376
    if empty:regular.zero_();source.zero_()
    if tie:regular.fill_(True);source.fill_(True);source_rows.fill_(False);pos.fill_(N)
    return pos,qid,prev,kid,kprev,successors,regular,source,source_rows,lab

def compare(H,Q,N,D,t,seed,dtype=torch.float32,summary=True,empty=False,tie=False,full=False,confidence=False):
    rng=torch.Generator().manual_seed(seed)
    q=torch.randn(H,Q,D,dtype=dtype,generator=rng)
    k=torch.randn(H,N,D,dtype=dtype,generator=rng)
    v=torch.randn(H,N,D,dtype=dtype,generator=rng)
    w=torch.rand(2,dtype=dtype,generator=rng)
    m=list(metadata(Q,N,seed+7,empty=empty,tie=tie))
    if not summary:m[-1]=None
    if tie:q.zero_();w.zero_()
    if confidence:
        # Controlled nonambiguous physical geometry for storage proof. A strong
        # shared first key is visible for every nonempty query; not a benchmark.
        q.zero_();q[:,:,0]=2.;k[:,:,0].clamp_(-3.,3.);k[:,0,0]=20.
        m[6][0]=True;m[7][0]=True
    def leaf(x):return x.clone().requires_grad_()
    old=[leaf(x) for x in (q,k,v,w)]
    new=[leaf(x) for x in (q,k,v,w)]
    a=dense(*old,*m)
    g=[torch.randn(x.shape,dtype=dtype,generator=rng) for x in a]
    oldg=torch.autograd.grad(a,old,g,allow_unused=True)
    logger=ShapeLog();saved=[]
    def pack(x):saved.append((tuple(x.shape),str(x.dtype),x.data_ptr()));return x
    with logger if full else nullcontext(),torch.autograd.graph.saved_tensors_hooks(pack,lambda x:x) if full else nullcontext():
        b0=bt.read_tiles(*new,*m,tile=t)
        b=b0 if summary else b0[:1]
        newg=torch.autograd.grad(b,new,g,allow_unused=True)
    forward=max(float((x-y).detach().abs().max()) for x,y in zip(a,b))
    backward=max(float((x-y).detach().abs().max()) for x,y in zip(oldg,newg) if x is not None)
    if dtype==torch.float64:rtol,atol=2e-10,2e-11
    else:rtol,atol=(3e-4,3e-5) if full else (4e-5,4e-6)
    for x,y in zip(a,b):torch.testing.assert_close(x,y,rtol=rtol,atol=atol)
    for x,y in zip(oldg,newg):
        assert (x is None)==(y is None)
        if x is not None:torch.testing.assert_close(x,y,rtol=rtol,atol=atol)
    if empty:
        assert all(not x.count_nonzero() for x in b)
        assert all(x is None or not x.count_nonzero() for x in newg)
    if full:
        forbidden={(H,Q,N),(Q,N)}
        assert all(shape not in forbidden for shape,_ in logger.shapes)
        assert all(shape not in forbidden for shape,_,_ in saved)
        assert any(shape==(H,N,D) and p==new[1].data_ptr() for shape,_,p in saved)
        assert any(shape==(H,N,D) and p==new[2].data_ptr() for shape,_,p in saved)
    result=dict(H=H,Q=Q,N=N,D=D,tile=t,dtype=str(dtype),summary=summary,empty=empty,tie=tie,controlled_confidence=confidence,max_abs_output=forward,max_abs_grad=backward)
    if full:
        result.update(full_score_or_pointer_allocated_or_saved=False,bytes_one_dense_score=H*Q*N*4,bytes_one_tile_score=H*Q*t*4,
                      bytes_one_dense_pointer=Q*N*4,bytes_one_tile_pointer=Q*t*4,bank_saved_by_reference=True,
                      saved_tensor_shapes=[(sh,ty) for sh,ty,_ in saved])
    return result

def primitives():
    reports=[]
    for dtype in (torch.float32,torch.float64):
        for tile in (1,5,13,31,37):
            for summary in (False,True):
                for seed in (51,734):
                    reports.append(compare(3,5,31,7,tile,seed,dtype,summary))
    for dtype in (torch.float32,torch.float64):
        for t in (1,4,8):
            reports.append(compare(2,4,9,5,t,934,dtype,True,empty=True))
            try:compare(2,4,9,5,t,935,dtype,True,tie=True)
            except bt.AmbiguousPeakError as exc:assert exc.rows==exc.queries==4
            else:raise AssertionError("Uniform pointer tie not refused")
    reports.append(compare(1,1,1,3,1,936,summary=True))
    # Independent finite-difference VJP across query/key/value/bias, no ties.
    q=torch.randn(2,2,3,dtype=torch.float64,requires_grad=True)
    k=torch.randn(2,5,3,dtype=torch.float64,requires_grad=True)
    v=torch.randn(2,5,3,dtype=torch.float64,requires_grad=True)
    w=torch.randn(2,dtype=torch.float64,requires_grad=True)
    m=list(metadata(2,5,41,tie=True));m[0][0]=4
    assert torch.autograd.gradcheck(lambda *x:bt.read_tiles(*x,*m,tile=2),(q,k,v,w),fast_mode=False)
    # Independent adversarial example: symmetric per-head swaps have an
    # identical mathematical pointer peak but distinct subgradient indices.
    # Strict tiles must decline in BOTH FP32 and FP64, rather than silently
    # choosing a different winner from native dense torch.max.
    ambiguous_cases=[]
    for dtype,seed in ((torch.float32,0),(torch.float64,9)):
        x=torch.randn(37,dtype=dtype,generator=torch.Generator().manual_seed(seed)).clamp(-4,0)
        x[1]=1.75;x[35]=-.7;y=x.clone();y[1],y[35]=x[35],x[1]
        q=torch.ones(2,1,1,dtype=dtype,requires_grad=True);k=torch.stack((x,y))[:,:,None].requires_grad_()
        v=torch.randn_like(k,requires_grad=True);w=torch.zeros(2,dtype=dtype,requires_grad=True)
        m=[torch.tensor([37]),torch.tensor([100]),torch.tensor([-1]),torch.zeros(37,dtype=torch.long),torch.full((37,),-1,dtype=torch.long),
           torch.arange(37),torch.ones(37,dtype=torch.bool),torch.ones(37,dtype=torch.bool),torch.tensor([False]),torch.tensor([1])]
        probs=(q@k.transpose(-1,-2)).softmax(-1).mean(0)[0]
        native_gap=float((probs[1]-probs[35]).detach().abs())
        assert native_gap<=8*torch.finfo(dtype).eps
        for t in (2,7,16):
            try:bt.read_tiles(q,k,v,w,*m,tile=t)
            except bt.AmbiguousPeakError as exc:assert exc.rows==1
            else:raise AssertionError("Symmetric swapped peak tie escaped guard")
        ambiguous_cases.append(dict(dtype=str(dtype),dense_peak_gap=native_gap,tiles_refused=3))
    # Label changes never influence aggregate/peak/entropy or their VJP, on
    # a clear peak. Absent-summary rows are actually masked, not a bypass.
    q=torch.zeros(2,3,2,requires_grad=True)
    with torch.no_grad():q[:,:,0]=1.
    k=torch.randn(2,10,2,requires_grad=True)
    with torch.no_grad():k[:,:,0].clamp_(-2,2);k[:,0,0]=20.
    v=torch.randn_like(k,requires_grad=True);w=torch.zeros(2,requires_grad=True)
    m=list(metadata(3,10,99,tie=True))
    again=list(m);again[-1]=(m[-1]+1)%7
    a=bt.read_tiles(q,k,v,w,*m,tile=3);b=bt.read_tiles(q,k,v,w,*again,tile=3)
    for x,y in zip(a[:3],b[:3]):torch.testing.assert_close(x,y,rtol=0,atol=0)
    d0=torch.autograd.grad(sum(x.sum() for x in a[:3]),(q,k,v,w))
    d1=torch.autograd.grad(sum(x.sum() for x in b[:3]),(q,k,v,w))
    for x,y in zip(d0,d1):torch.testing.assert_close(x,y,rtol=0,atol=0)
    with torch.no_grad():q.zero_();w.zero_()
    masked=bt.read_tiles(q,k,v,w,*m,tile=3,summary_rows=torch.zeros(3,dtype=torch.bool))
    assert all(not x.count_nonzero() for x in masked[1:])
    assert torch.autograd.grad(sum(x.sum() for x in masked[1:]),(q,k,w))[0].count_nonzero()==0
    return reports,dict(gradcheck=True,uniform_ties_refused=6,symmetric_ambiguous_cases=ambiguous_cases,
                        absent_summary_masked=True,labels_do_not_change_read_or_gate_features=True)

def guard_tests():
    q=torch.randn(2,3,4,requires_grad=True);k=torch.randn(2,17,4,requires_grad=True)
    v=torch.randn_like(k,requires_grad=True);w=torch.ones(2,requires_grad=True)
    m=metadata(3,17,23)
    for f in (lambda:bt.read_tiles(q,k,v,w,*m,tile=0),lambda:bt.read_tiles(q.double(),k,v,w,*m),
              lambda:bt.read_tiles(q,k,v,w,m[0]+18,*m[1:]),lambda:bt.read_tiles(q,k,v,w,*m[:-1],torch.zeros(3))):
        try:f()
        except ValueError:pass
        else:raise AssertionError("Invalid BankTiles input accepted")
    with torch.autocast("cpu"):
        try:bt.read_tiles(q,k,v,w,*m)
        except ValueError:pass
        else:raise AssertionError("AMP accepted")
    # Explicitly disabled autocast inside backward, even if caller switches.
    o=bt.read_tiles(q,k,v,w,*m,tile=5)
    g0=torch.autograd.grad(sum(x.sum() for x in o),(q,k,v,w))
    o=bt.read_tiles(q,k,v,w,*m,tile=5)
    with torch.autocast("cpu"):g1=torch.autograd.grad(sum(x.sum() for x in o),(q,k,v,w))
    for a,b in zip(g0,g1):torch.testing.assert_close(a,b,rtol=0,atol=0)
    kk=k.detach().clone().requires_grad_();o=bt.read_tiles(q,kk,v,w,*m)
    with torch.no_grad():kk.add_(1)
    try:o[0].sum().backward()
    except RuntimeError as exc:assert "modified by an inplace" in str(exc)
    else:raise AssertionError("Modified bank accepted")
    n=[0]
    def poll():
        n[0]+=1
        if n[0]==2:raise RuntimeError("QA cancelled forward tile")
    try:bt.read_tiles(q,k,v,w,*m,tile=5,poll=poll)
    except RuntimeError as exc:assert str(exc)=="QA cancelled forward tile"
    else:raise AssertionError("Forward cancellation failed")
    return dict(invalid_inputs_refused=5,ambient_autocast_switch_exact=True,changed_bank_version_refused=True,forward_cancelled=True)

def head_rows_geometry(confident=False):
    from nexus.head import NexusHead,Config,Memory,SOURCE_READER
    rng=torch.Generator().manual_seed(971)
    L=16384;cfg=Config()
    # Full actual trained geometry and source framing, no pretrained weights.
    hidden=torch.randn(L,cfg.width,generator=rng)*.3
    ids=torch.arange(L).remainder(997)+100
    ids[0]=30000;ids[1]=30002;ids[-5:]=torch.tensor([7376,7375,5,7376,7374])
    pos=torch.tensor([0,1,2,3,4,5,10,33,63,64,511,512,1023,1024,2047,2048,3000,4096,5000,6000,7000,8191,8192,
                      10000,12000,14000,15000,16000,16377,16379,16382,16383])
    labels=(pos.remainder(997)+100).long()
    if confident:hidden[pos,0]=3.
    head=NexusHead(cfg,copy_policy="source",refine_steps=2,reader_policy=SOURCE_READER)
    with torch.no_grad():
        head.output.weight.normal_(0,.02,generator=rng);head.copy_gate.weight.normal_(0,.02,generator=rng);head.copy_gate.bias.fill_(-.7)
        if confident:head.query.weight.zero_();head.query.weight[:,0]=.1
        b0=head.transitions(hidden,ids)
        if confident:b0.keys[:,1,:].fill_(1.2) # one distinct eligible synthetic source key
    grad_h=torch.randn(len(pos),cfg.width,generator=rng)*.01
    grad_c=torch.randn(len(pos),1,generator=rng);grad_g=torch.randn(len(pos),1,generator=rng)
    def run(tiled):
        model=copy.deepcopy(head)
        bank=Memory(b0.keys.detach().requires_grad_(),b0.values.detach().requires_grad_(),b0.key_ids,b0.prev_ids,b0.successors,b0.valid,b0.read_valid)
        params=[bank.keys,bank.values,*model.parameters()]
        logger=ShapeLog();saved=[]
        def pack(x):saved.append(tuple(x.shape));return x
        with logger if tiled else nullcontext(),torch.autograd.graph.saved_tensors_hooks(pack,lambda x:x) if tiled else nullcontext():
            if tiled:
                out=bt.rows_tiled(model,hidden,ids,pos,labels,bank,tile=512)
            else:
                h,ptr,gate=model.rows_from_bank(hidden,ids,pos,bank)
                out=(h,(ptr*(bank.successors[None,:]==labels[:,None])).sum(-1,keepdim=True),gate)
            grads=torch.autograd.grad(out,params,(grad_h,grad_c,grad_g),allow_unused=True)
        if tiled:
            forbidden={(cfg.heads,len(pos),L-1),(len(pos),L-1)}
            assert all(sh not in forbidden for sh,_ in logger.shapes)
            assert all(sh not in forbidden for sh in saved)
        return tuple(v.detach() for v in out),tuple(None if g is None else g.detach() for g in grads)
    base,bg=run(False)
    try:tile,tg=run(True)
    except bt.AmbiguousPeakError as exc:
        if confident:raise
        return dict(actual_NexusHead_geometry=True,L=L,Q=len(pos),controlled_confidence=False,strict_guard_rejected=True,
                    ambiguous_rows=exc.rows,no_universal_memory_claim=True)
    for x,y in zip(base,tile):torch.testing.assert_close(x,y,rtol=1e-4,atol=2e-5)
    for x,y in zip(bg,tg):
        assert (x is None)==(y is None)
        if x is not None:torch.testing.assert_close(x,y,rtol=3e-4,atol=4e-5)
    return {"actual_NexusHead_geometry":True,"L":L,"Q":len(pos),"H":cfg.heads,"D":cfg.head_dim,"hidden":cfg.width,"tile":512,
            "source_first":True,"refine_depth":2,"controlled_confidence":confident,"full_score_or_pointer_created_or_saved":False,
            "max_abs_modified":float((base[0]-tile[0]).abs().max()),"max_abs_copied":float((base[1]-tile[1]).abs().max()),
            "max_abs_gate":float((base[2]-tile[2]).abs().max()),
            "max_abs_KV_gradient":max(float((bg[i]-tg[i]).abs().max()) for i in (0,1)),
            "max_abs_head_gradient":max(float((x-y).abs().max()) for x,y in zip(bg[2:],tg[2:]) if x is not None)}

def engine_fixtures():
    from nexus import fixture,engine,base as frozen
    from nexus.head import SOURCE_READER,LEGACY_READER
    reports=[]
    for mode in ("head","lora","qlora"):
        for policy,reader,pure,depth,remat in (("all",LEGACY_READER,False,0,False),("source",LEGACY_READER,True,1,True),("source",SOURCE_READER,False,2,True)):
            u=fixture.create(mode,policy);v=fixture.create(mode,policy)
            for net,head,opt,exe,_ in (u,v):head.reader_policy=reader;head.set_refine_steps(depth);exe.activation_checkpoint=remat
            with torch.no_grad():
                torch.manual_seed(345);u[1].output.weight.normal_(0,.02);u[1].copy_gate.weight.normal_(0,.02);u[1].copy_gate.bias.fill_(-1.3);v[1].load_state_dict(u[1].state_dict())
            rows=[([7374,30002,4,5,4,5,7376,7375,5,7376,30000,4,5,30001],11),
                  ([7374,7375,7,9,7376,30000,10,12,30001],6)]
            stats=[];usage=bt.Usage()
            for j,(net,head,opt,exe,_) in enumerate((u,v)):
                torch.manual_seed(19);before=fixture.frozen_copy(net)
                loss,cnt=(bt.optimize_step_banktiles(net,head,opt,rows,"cpu",exe,tile=5,ambiguity="dense-fallback",usage=usage,nll_only=[pure]*len(rows)) if j else
                          engine.optimize_step(net,head,opt,rows,"cpu",exe,nll_only=[pure]*len(rows)))
                assert all(torch.equal(value,net.state_dict()[name]) for name,value in before.items())
                params={n:p for n,p in [*(("head."+n,p) for n,p in head.named_parameters()),*(("peft."+n,p) for n,p in net.named_parameters() if p.requires_grad)]}
                grads={n:p.grad.clone() for n,p in params.items() if p.grad is not None}
                vals={n:p.detach().clone() for n,p in params.items()}
                stats.append((loss,cnt,grads,vals))
            (a,ac,ag,av),(b,bc,bg,bv)=stats
            assert ac==bc==6 and ag.keys()==bg.keys() and av.keys()==bv.keys()
            d=max((ag[k]-bg[k]).abs().max().item() for k in ag);p=max((av[k]-bv[k]).abs().max().item() for k in av)
            assert abs(a-b)<5e-5 and d<1e-5 and p<1e-4,(mode,policy,reader,a,b,d,p)
            reports.append(dict(mode=mode,copy=policy,reader=reader,anchor=not pure,depth=depth,remat=remat,targets=ac,loss_abs_delta=abs(a-b),grad_abs_delta=d,parameter_abs_delta=p,usage=usage.report()))
    # Actual segmented backbone path, logical bank genuinely extends >2048.
    u=fixture.create("head","source");v=fixture.create("head","source")
    for run in (u,v):run[1].reader_policy=SOURCE_READER
    with torch.no_grad():
        torch.manual_seed(346);u[1].output.weight.normal_(0,.02);u[1].copy_gate.weight.normal_(0,.02);v[1].load_state_dict(u[1].state_dict())
    prefix=frozen.prompt("What is the exact code?","A"+(" text"*2040)+" Code=jade.")
    assert len(prefix)>2048
    row=[(prefix+[4,5,7376,30001],len(prefix))]
    results=[];usage=bt.Usage()
    for j,(net,head,opt,exe,_) in enumerate((u,v)):
        loss,cnt=(bt.optimize_step_banktiles(net,head,opt,row,"cpu",exe,tile=512,ambiguity="dense-fallback",usage=usage) if j else engine.optimize_step(net,head,opt,row,"cpu",exe))
        results.append((loss,cnt,{n:p.grad.clone() for n,p in head.named_parameters() if p.grad is not None},
                        {n:p.detach().clone() for n,p in head.named_parameters()}))
    (a,ac,ag,av),(b,bc,bg,bv)=results
    assert ac==bc==4 and ag.keys()==bg.keys() and av.keys()==bv.keys()
    d=max((ag[k]-bg[k]).abs().max().item() for k in ag);p=max((av[k]-bv[k]).abs().max().item() for k in av)
    assert abs(a-b)<5e-5 and d<1e-5 and p<1e-4,(a,b,d,p)
    reports.append(dict(mode="head",logical_tokens=len(row[0][0])-1,reader=SOURCE_READER,segmented_backbone=True,targets=ac,
                        loss_abs_delta=abs(a-b),grad_abs_delta=d,parameter_abs_delta=p,usage=usage.report()))
    # Real source-eligible rows: first only one source candidate (confidence),
    # second multiple equally scored source positions (forced uniform tie).
    one=([30000,30002,4,7376,7375,9,7376,7374,20,7376,30001],8)
    ambiguous=([30000,30002,4,5,6,7376,7375,9,7376,7374,20,7376,30001],10)
    def symmetric_fixture():
        run=fixture.create("lora","source");net,head,opt,exe,_=run
        head.reader_policy=SOURCE_READER;head.set_refine_steps(2);exe.activation_checkpoint=True
        with torch.no_grad():
            head.query.weight.zero_();head.update[-1].weight.zero_();head.update[-1].bias.zero_();head.hop.zero_()
            head.output.weight.normal_(0,.02);head.copy_gate.weight.normal_(0,.02)
        return run
    # Strict rejection AFTER a prior safe row: gradients and CPU RNG restore,
    # no optimizer state/parameter commit.
    torch.manual_seed(923);net,head,opt,exe,_=symmetric_fixture()
    state={n:p.clone().detach() for n,p in [*(("head."+n,p) for n,p in head.named_parameters()),*(("peft."+n,p) for n,p in net.named_parameters() if p.requires_grad)]}
    usage=bt.Usage();rng=torch.get_rng_state().clone()
    try:bt.optimize_step_banktiles(net,head,opt,[one,ambiguous],"cpu",exe,tile=4,usage=usage)
    except bt.AmbiguousPeakError:pass
    else:raise AssertionError("Strict ambiguity failure expected")
    assert usage.tiled_calls>=1 and usage.rejected_calls==1 and not opt.state and torch.equal(torch.get_rng_state(),rng)
    current={n:p for n,p in [*(("head."+n,p) for n,p in head.named_parameters()),*(("peft."+n,p) for n,p in net.named_parameters() if p.requires_grad)]}
    assert all(p.grad is None and torch.equal(p,state[n]) for n,p in current.items())
    strict=dict(usage=usage.report(),optimizer_updates=0,rng_restored=True,all_trainable_unchanged=True,partial_grads_cleared=True)
    # Entire original dense head-loss fallback (including all hops) on a
    # symmetric batch under activation checkpoint. No tile-path VJP executed
    # for the rejected loss. Match old loss, params and grads bit for bit.
    torch.manual_seed(924);a=symmetric_fixture()
    torch.manual_seed(924);b=symmetric_fixture()
    usage=bt.Usage();stats=[]
    for j,(net,head,opt,exe,_) in enumerate((a,b)):
        torch.manual_seed(925)
        loss,count=(bt.optimize_step_banktiles(net,head,opt,[ambiguous],"cpu",exe,tile=4,ambiguity="dense-fallback",usage=usage)
                    if j else engine.optimize_step(net,head,opt,[ambiguous],"cpu",exe))
        params=[*head.parameters(),*fixture.peft.trainable(net)]
        stats.append((loss,count,[p.clone().detach() for p in params],[None if p.grad is None else p.grad.clone() for p in params],opt.state_dict()))
    assert usage.fallback_calls>=1 and usage.tiled_calls==0 and stats[0][:2]==stats[1][:2]
    for lhs,rhs in zip(stats[0][2],stats[1][2]):torch.testing.assert_close(lhs,rhs,rtol=0,atol=0)
    for lhs,rhs in zip(stats[0][3],stats[1][3]):
        assert (lhs is None)==(rhs is None)
        if lhs is not None:torch.testing.assert_close(lhs,rhs,rtol=0,atol=0)
    for key in stats[0][4]["state"]:
        for n,val in stats[0][4]["state"][key].items():torch.testing.assert_close(val,stats[1][4]["state"][key][n],rtol=0,atol=0)
    fallback=dict(usage=usage.report(),dense_loss_and_grad_and_optimizer_exact=True,remat=True)
    # Real tiled mid-VJP cancellation after first completed gradient tile.
    net,head,opt,exe,_=symmetric_fixture()
    t=4;tiles=math.ceil((len(one[0])-2)/t);cancel_at=tiles+2
    inside=[False,0];before={k:v.detach().clone() for k,v in head.state_dict().items()};orig=bt._BankTiles._vjp
    rng=torch.get_rng_state().clone()
    def in_vjp(*a,**kw):
        inside[0]=True
        try:return orig(*a,**kw)
        finally:inside[0]=False
    def stop():
        if inside[0]:
            inside[1]+=1
            if inside[1]>=cancel_at:return True
        return False
    with patch.object(bt._BankTiles,"_vjp",side_effect=in_vjp):
        try:bt.optimize_step_banktiles(net,head,opt,[one],"cpu",exe,stop=stop,tile=t)
        except engine.StepCancelled:pass
        else:raise AssertionError("BankTiles STOP failed")
    assert inside[1]==cancel_at and not opt.state and all(p.grad is None for p in head.parameters()) and torch.equal(torch.get_rng_state(),rng)
    assert all(torch.equal(v,head.state_dict()[k]) for k,v in before.items())
    return reports,{"vjp_polls":inside[1],"normalizer_gradient_tiles":tiles,"completed_gradient_tiles":1,"optimizer_updates":0,"all_trainable_unchanged":True,"partial_grads_cleared":True,"rng_restored":True},strict,fallback

def score_domain_tests():
    H,Q,N,D=1,2,37,64
    torch.manual_seed(110)
    q=torch.randn(H,Q,D)*1000.;k=q[:,0:1,:].expand(H,N,D).clone()+torch.randn(H,N,D)*.0005
    v=torch.randn_like(k);w=torch.zeros(2);pos=torch.full((Q,),N,dtype=torch.long)
    qid=prev=torch.full((Q,),-1,dtype=torch.long);kid=kprev=succ=torch.arange(N)
    regular=source=torch.ones(N,dtype=torch.bool);source_rows=torch.zeros(Q,dtype=torch.bool)
    args=(q,k,v,w,pos,qid,prev,kid,kprev,succ,regular,source,source_rows)
    # This was specifically a v0 failure: labels=None or a no-source
    # summary allowed ill-conditioned large common logits; v1 refuses.
    for labels,summary_rows in ((None,None),(torch.tensor([1,1]),torch.zeros(Q,dtype=torch.bool))):
        try:bt.read_tiles(*args,labels,tile=1,summary_rows=summary_rows)
        except bt.ScoreDomainError as exc:assert exc.rows==exc.queries==Q
        else:raise AssertionError("Correlated high-score aggregate escaped guard")
    # Empty causal mask remains exactly zero even with large/ineligible keys.
    zargs=list(args);zargs[4]=torch.zeros_like(pos)
    out=bt.read_tiles(*zargs,None,tile=1)
    assert all(not x.count_nonzero() for x in out)
    # A huge future key is not a guard or attention input: it must neither
    # trigger conditioning fallback nor alter the earlier query aggregate.
    g=torch.Generator().manual_seed(523);q=torch.randn(2,3,8,generator=g)
    k=torch.randn(2,17,8,generator=g);v=torch.randn_like(k);w=torch.ones(2)
    m=list(metadata(3,17,54));m[0].fill_(17);m[6].fill_(True);m[7].fill_(True)
    base=bt.read_tiles(q,k,v,w,*m[:-1],None,tile=5)[0]
    k2=torch.cat((k,torch.full((2,2,8),1e9)),1);v2=torch.cat((v,torch.ones(2,2,8)),1)
    z=list(m)
    for i in (3,4,5):z[i]=torch.cat((z[i],torch.zeros(2,dtype=torch.long)))
    for i in (6,7):z[i]=torch.cat((z[i],torch.ones(2,dtype=torch.bool)))
    ext=bt.read_tiles(q,k2,v2,w,*z[:-1],None,tile=5)[0]
    torch.testing.assert_close(base,ext,rtol=1e-6,atol=1e-6)
    # Finite, causally forbidden huge tail must not cause 0*inf NaN in
    # aggregate VJP. The same huge value when visible is safely refused.
    q=torch.ones(1,1,1,requires_grad=True);k=torch.tensor([[[.25],[.5]]],requires_grad=True)
    v=torch.tensor([[[1.],[1e20]]],requires_grad=True);w=torch.zeros(2,requires_grad=True)
    pos=torch.tensor([1]);qid=prev=torch.tensor([-1]);kid=kprev=succ=torch.arange(2);mask=torch.ones(2,dtype=torch.bool);sel=torch.zeros(1,dtype=torch.bool)
    args=(q,k,v,w,pos,qid,prev,kid,kprev,succ,mask,mask,sel,None)
    a=bt.read_tiles(*args,tile=1)[0]
    dq,dk,dv,dw=torch.autograd.grad(a,(q,k,v,w),torch.full_like(a,1e20))
    assert dq.count_nonzero()==dk.count_nonzero()==dw.count_nonzero()==0
    torch.testing.assert_close(dv,torch.tensor([[[1e20],[0.]]]),rtol=0,atol=0)
    args=list(args);args[4]=torch.tensor([2])
    a=bt.read_tiles(*args,tile=1)[0]
    try:torch.autograd.grad(a,(q,k,v,w),torch.full_like(a,1e20))
    except bt.NonfiniteBankVJP:pass
    else:raise AssertionError("Nonfinite visible VJP should abort (no fallback after backward began)")
    return dict(correlated_aggregate_only_refused=True,absent_summary_refused=True,all_empty_unchanged=True,causal_future_large_key_no_guard_effect=True,
                finite_masked_tail_vjp_exact=True,nonfinite_visible_vjp_refused=True)

def main():
    torch.set_num_threads(1);torch.manual_seed(901)
    cases,extra=primitives()
    try:random_full=compare(4,32,16383,64,512,981,full=True)
    except bt.AmbiguousPeakError as exc:random_full=dict(strict_guard_rejected=True,ambiguous_rows=exc.rows,queries=exc.queries)
    full=compare(4,32,16383,64,512,981,full=True,confidence=True)
    act_head_random=head_rows_geometry()
    act_head=head_rows_geometry(confident=True)
    engine,stop,strict,fallback=engine_fixtures()
    print(json.dumps({"scope":"CPU FP32 isolated research; synthetic; no production training, CUDA, speed or model quality claim",
        "summary":{"primitive_cases":len(cases),"fp32_max_output":max(r["max_abs_output"] for r in cases if r["dtype"]=="torch.float32"),
                   "fp32_max_gradient":max(r["max_abs_grad"] for r in cases if r["dtype"]=="torch.float32"),
                   "fp64_max_output":max(r["max_abs_output"] for r in cases if r["dtype"]=="torch.float64"),
                   "fp64_max_gradient":max(r["max_abs_grad"] for r in cases if r["dtype"]=="torch.float64")},
        "primitive":cases,"extra":extra,"random_full_source_geometry":random_full,"controlled_full_source_geometry":full,"actual_head_random_geometry":act_head_random,"actual_head_controlled_geometry":act_head,"actual_N25_engine_steps":engine,"stop":stop,"strict_partial_reject":strict,"explicit_dense_fallback":fallback,"guards":guard_tests(),"score_domain":score_domain_tests()},indent=2))
if __name__=="__main__":main()

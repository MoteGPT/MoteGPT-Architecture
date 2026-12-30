"""Independent geometry/rollback/negative controls for R1; fixture only."""
from run_utils import *
import dataclasses,copy,tempfile,unittest,argparse


def equal_nested(a,b):
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and a.dtype==b.dtype and a.shape==b.shape and torch.equal(a,b)
    if type(a)!=type(b):return False
    if isinstance(a,dict):return list(a)==list(b) and all(equal_nested(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(equal_nested(x,y) for x,y in zip(a,b))
    return a==b


def snapshot(st):
    m,h,o,e=st
    return copy.deepcopy(dict(base=m.state_dict(),head=h.state_dict(),opt=o.state_dict(),slots=getattr(o,'_nexus_rc_active_slots',()),execution=vars(e)))


def paired(left,right,batch,exact=False):
    rng=torch.get_rng_state();sha=frozen_digest(left[0]);assert sha==frozen_digest(right[0])
    torch.set_rng_state(rng);x=step(left,batch,'baseline');xrng=torch.get_rng_state()
    torch.set_rng_state(rng);y=step(right,batch,'candidate');yrng=torch.get_rng_state()
    assert torch.equal(xrng,yrng);assert frozen_digest(left[0])==frozen_digest(right[0])==sha
    return gates(left,right,x,y,exact=exact),dataclasses.asdict(y[1])


def geometry_tests():
    from nexus.encoder import forward
    receipts=[]
    for sd in (2027,2028):
        for w in (0,32,33):
            st=state(seed=sd,mode='lora');net=st[0];net.window=w
            for P in (64,65,95,96,97,129,257):
                batch=rows(P,3,seed=sd+P)
                pre=torch.tensor([batch[0][0][:P]],dtype=torch.long)
                with torch.no_grad():h,slots=p.prefix_graph(net,pre,'grouped')
                actual_bytes=h.numel()*4+sum(k.numel()*4+v.numel()*4 for k,v in slots);assert actual_bytes==p.tape_bound(net,P)
                d=[]
                for ids,_ in batch:
                    inp=torch.tensor([ids[:-1]],dtype=torch.long)
                    with torch.no_grad():
                        tail=p.suffix_graph(net,inp[:,P:],pre,slots,'grouped',remat=False);combined=torch.cat((h,tail),0)
                        ref=forward(net,inp,2,checkpoint_layers=False,use_grouped=True)[0][0]
                    torch.testing.assert_close(combined,ref,rtol=3e-5,atol=2e-5);d.append(float((combined-ref).abs().max()))
                receipts.append(dict(seed=sd,window=w,prefix=P,rows=3,max_hidden_abs=max(d),cut_bytes=actual_bytes))
    return receipts


def objective_tests():
    receipts=[]
    for sd in (2027,2028):
        for mode,backend,P,kind in [('lora','reference',128,'mixed'),('lora','grouped',257,'long_suffix'),('qlora','grouped',129,'prefix_targets'),('lora','grouped',95,'duplicate'),('qlora','grouped',95,'dropout'),('lora','grouped',65,'unique')]:
            left=state(seed=sd,mode=mode,backend=backend,dropout=.17 if kind=='dropout' else 0.,micro=2)
            right=state(seed=sd,mode=mode,backend=backend,dropout=.17 if kind=='dropout' else 0.,micro=2)
            batch=rows(P,3,seed=sd,unique=(kind=='unique'),extra_tail=90 if kind=='long_suffix' else 0)
            if kind=='prefix_targets':batch=[(ids,P-3) for ids,_ in batch]
            if kind=='duplicate':batch=[batch[0]]*3
            eq,stats=paired(left,right,batch,exact=kind in ('dropout','unique'))
            if kind=='dropout':assert stats['fallback_reason']=='stochastic'
            if kind=='unique':assert stats['fallback_reason']=='short_or_nonshared'
            if kind=='long_suffix':assert stats['checkpointed_suffix_rows']==3
            if kind=='duplicate':assert stats['suffix_tokens']==0
            if kind=='prefix_targets':assert stats['prefix_tokens']==P and stats['mode']=='shared'
            receipts.append(dict(seed=sd,peft=mode,backend=backend,kind=kind,correctness=eq,stats=stats))
            print('PASS objective',sd,mode,kind,eq['max_weight'],flush=True)
    return receipts


def cancellation_test():
    st=state(seed=992,mode='lora');other=state(seed=992,mode='lora');a=rows(129,3,seed=991);b=rows(257,3,seed=990)
    # Active optimizer slots exist, not just before first update.
    step(st,a,'candidate');step(other,a,'candidate')
    before=snapshot(st);rng=torch.get_rng_state()
    observed=0
    def no_stop():
        nonlocal observed
        observed+=1;return False
    p.step(*other[:3],b,other[3],no_stop)
    results=[]
    for threshold in (1,5,10,observed-2):
        ticks=0
        def stop():
            nonlocal ticks
            ticks+=1;return ticks>=threshold
        try:p.step(*st[:3],b,st[3],stop)
        except engine.StepCancelled:pass
        else:raise AssertionError('Expected STOP')
        assert equal_nested(snapshot(st),before);assert torch.equal(torch.get_rng_state(),rng)
        assert all(q.grad is None for q in list(st[1].parameters())+peft.trainable(st[0]))
        results.append(dict(stop_tick=threshold,state_exact=True,rng_exact=True,all_grad_none=True))
    p.step(*st[:3],b,st[3])
    assert equal_nested(snapshot(st),snapshot(other)), 'Retry diverged'
    return dict(stop_calls_total=observed,records=results,retry_exact=True)


def resume_test():
    st=state(seed=993,mode='qlora');a=rows(128,3,seed=32);b=rows(257,3,seed=33)
    step(st,a,'candidate');rng=torch.get_rng_state();initial=snapshot(st)
    with tempfile.TemporaryDirectory() as tmp:
        f=Path(tmp)/'synthetic_fixture_only.pt';torch.save(dict(**initial,rng=rng),f)
        ck=torch.load(f,map_location='cpu',weights_only=True);other=state(seed=993,mode='qlora');m,h,o,e=other
        m.load_state_dict(ck['base'],strict=True);h.load_state_dict(ck['head'],strict=True);o.load_state_dict(ck['opt']);o._nexus_rc_active_slots=ck['slots'];vars(e).update(ck['execution'])
        assert equal_nested(snapshot(other),initial);torch.set_rng_state(rng);x=step(st,b,'candidate');arng=torch.get_rng_state();torch.set_rng_state(ck['rng']);y=step(other,b,'candidate');brng=torch.get_rng_state();assert torch.equal(arng,brng)
        assert x[0]==y[0] and equal_nested(snapshot(st),snapshot(other))
    return dict(mode='qlora',checkpoint='temporary synthetic fixture only; not production schema',resume_1_to_2_exact=True,rng_exact=True)


def guard_tests():
    m,h,o,e=state(seed=312);b=rows(128,2,seed=88);calls=0
    # Extra optimizer parameter is forbidden by the canonical set check.
    bad=torch.optim.AdamW(list(h.parameters())+peft.trainable(m)[:-1],lr=.001)
    try:p.step(m,h,bad,b,e)
    except ValueError as ex:assert 'canonical' in str(ex)
    else:raise AssertionError('Incomplete optimizer slipped through')
    hook=m.register_forward_hook(lambda *x:None)
    try:
        try:p.step(m,h,o,b,e)
        except ValueError as ex:assert 'Hooks' in str(ex)
        else:raise AssertionError('Hook slipped through')
    finally:hook.remove()
    # Auxiliary-enabled profiles are not implicitly approximated by R1.
    e.teacher_weight=.03
    try:p.step(m,h,o,b,e)
    except ValueError as ex:assert 'Only ordinary' in str(ex)
    else:raise AssertionError('Auxiliary objective slipped through')
    e.teacher_weight=0.
    return dict(incomplete_optimizer_refused=True,forward_hook_refused=True,auxiliary_objective_refused=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',required=True,type=Path);args=a.parse_args();assert not args.out.exists()
    out=dict(geometry=geometry_tests(),objective=objective_tests(),stop=cancellation_test(),resume=resume_test(),guards=guard_tests(),source=SOURCE)
    args.out.write_text(json.dumps(out,indent=2,allow_nan=False));print('PASS',len(out['geometry']),'causal geometries',len(out['objective']),'paired objective cases',out['stop'],out['resume'],out['guards'],flush=True)

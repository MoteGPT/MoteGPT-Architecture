"""MotePrefixVJP R1a — research-only, native Tiny RC5 train-time prefix replay.
No native source edits, no persistent cache, no production checkpoint claims.
Schedule: deterministic prefix forward (no graph), independent differentiated
suffixes, then ONE differentiable prefix replay with summed adjoints. Only the
call-specific causal K,V and final hidden state cross phase boundaries.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import sys
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

PROFILE='prefix-vjp-r1a-tiny-cpu'
CALLS=tuple([(i,0) for i in range(11)] + [(i,1) for i in range(3,11)] + [(i,0) for i in range(11,14)])
MIN_PREFIX=64
MAX_DIRECT_SUFFIX=64
MAX_TAPE_BYTES=128*1024**2


def bind_next(root):
    """Use the already verified H1 source bind and exact RC5 verifier."""
    next_root=Path(root).resolve(strict=True)
    sys.path.insert(0,str(next_root/'next_efficient'))
    from prefix_reuse import bind_rc5
    return bind_rc5(next_root/'MoteGPT-Unified')


def _lc(rows):
    if not rows:return 0
    n=min(len(ids)-1 for ids,_ in rows)
    first=rows[0][0]
    for i in range(n):
        if any(ids[i]!=first[i] for ids,_ in rows[1:]):return i
    return n


def window_for(base,i):
    return base.window if i%4!=3 and i!=13 else 0


def crop_start(base,i,p):
    w=window_for(base,i)
    return max(0,(p//w-1)*w) if w else 0


def tape_bound(base,p):
    cfg=base.base.cfg
    # Two K/V FP32 tensors per logical call, plus full final prefix hidden.
    return 4*p*cfg.d_model+8*cfg.n_kv_head*cfg.head_dim*sum(p-crop_start(base,i,p) for i,_ in CALLS)


@dataclass
class Stats:
    profile:str=PROFILE
    mode:str='shared'
    fallback_reason:str=''
    rows:int=0
    logical_input_tokens:int=0
    prefix_tokens:int=0
    suffix_tokens:int=0
    prefix_replay_count:int=0
    api_forward_positions:int=0
    api_backward_positions:int=0
    tape_bytes:int=0
    adjoint_bytes:int=0
    prefix_outputs:int=0
    differentiated_prefix_outputs:int=0
    direct_suffix_rows:int=0
    checkpointed_suffix_rows:int=0
    # These are API-level position counts and cut-tensor storage, not FLOPs,
    # total process memory or PyTorch checkpoint-internal recompute counts.


def _validate(base,head,opt,rows,execution):
    from nexus import base as frozen, peft, tied_w8, engine
    from nexus.fixture import Tiny
    from nexus.head import NexusHead
    if type(base) is not Tiny or type(base).forward is not frozen.MoteGPT.forward or type(base)._experts is not frozen.MoteGPT._experts:
        raise ValueError('Experimental R1 accepts exact native Tiny fixture only, not Pilot20')
    if type(head) is not NexusHead or head.answerability is not None or head.cfg.width!=base.base.cfg.d_model:
        raise ValueError('Nexus head geometry or auxiliary head not supported')
    if type(execution) is not engine.Execution or not execution.peft_train or execution.head_precision!='fp32' or execution.backbone_mode not in ('grouped','reference') or execution.hidden_cache is not None or any(getattr(execution,n) for n in ('teacher_weight','retrieval_weight','status_weight','counterfactual_weight','depth_weight')):
        raise ValueError('Only ordinary native PEFT dense NLL + local anchor')
    if type(opt) is not torch.optim.AdamW or len(opt.param_groups)!=1:
        raise ValueError('Canonical native AdamW one group only')
    if torch.is_inference_mode_enabled() or not torch.is_grad_enabled() or torch.is_autocast_enabled('cpu') or torch.get_num_threads()!=1 or torch.get_default_dtype()!=torch.float32 or torch.get_float32_matmul_precision()!='highest':
        raise ValueError('Eager single-thread FP32 CPU highest precision required')
    if base.training or base.extended is not None or base.fp8 or len(base.base.blocks)!=14 or type(base.window) is not int or not 0<=base.window<=2048:
        raise ValueError('Unsupported backbone graph or context')
    if not (1<=execution.microbatch<=16 and 128<=execution.token_budget<=8192 and 4<=execution.query_chunk<=128 and type(execution.activation_checkpoint) is bool):
        raise ValueError('Invalid native execution settings')
    peft.require_training_source(base); peft.require_complete(base); peft.require_rank_profile(base)
    tied_w8.require_original(base);spec=peft.metadata(base)[0]
    if spec['mode'] not in ('lora','qlora') or spec.get('rank_profile',peft.rank_profiles.UNIFORM)!=peft.rank_profiles.UNIFORM:
        raise ValueError('Only standard uniform attached LoRA/NF4 QLoRA')
    if spec['mode']=='qlora' and (peft.metadata(base)[1] is None or peft.residual_id(base) is None):
        raise ValueError('Missing NF4/residual lineage')
    modules={name:m for name,m in base.named_modules() if isinstance(m,peft.LoRALinear)}
    if not modules:raise ValueError('Missing adapters')
    peft.validate_adapter_leaves(base,modules);peft.validate_head_storage(base,head)
    expected=tuple(head.parameters())+tuple(p for p in base.parameters() if p.requires_grad)
    actual=tuple(opt.param_groups[0]['params'])
    if len(actual)!=len(expected) or any(p is not q for p,q in zip(actual,expected)) or len({id(p) for p in actual})!=len(actual) or any(not p.requires_grad or not p.is_leaf or p.device.type!='cpu' or p.dtype!=torch.float32 for p in actual):
        raise ValueError('Incomplete/noncanonical trainable leaves')
    _require_unhooked(base,head,opt)
    for root in (base,head):
        for t in (*root.parameters(),*root.buffers()):
            if t.device.type!='cpu' or t.is_inference() or not t.is_contiguous():raise ValueError('CPU contiguous materialized tensors only')
    if type(rows) not in (tuple,list) or not 1<=len(rows)<=16:raise ValueError('Invalid logical row count')
    for row in rows:
        if type(row) not in (tuple,list) or len(row)!=2:raise ValueError('Bad row')
        ids,start=row
        if type(ids) is not list or type(start) is not int or not 1<=start<len(ids)<=8193 or any(type(v) is not int or not 0<=v<30003 for v in ids):raise ValueError('Bad native ids/start')
    # Dropout draws on repeated prefixes are independent in standard training.
    # Share only if no stochastic module; otherwise preserve native RNG exactly.
    stochastic=bool(spec['dropout']) or any(isinstance(m,torch.nn.Dropout) and m.p for root in (base,head) for m in root.modules())
    return actual,stochastic


def _require_unhooked(base,head,opt):
    # Prefix reuse changes the number and order of backward invocations.
    # Tensor hooks, optimizer callbacks, module hooks and saved-tensor hooks
    # can change semantics even if the parameters themselves are unchanged.
    g=torch.nn.modules.module
    if any(getattr(g,k,None) for k in ('_global_forward_hooks','_global_forward_pre_hooks','_global_backward_hooks','_global_backward_pre_hooks')):
        raise ValueError('Hooks unsupported: global module hooks')
    from torch.optim import optimizer as optim_impl
    global_optimizer_hooks=('_global_optimizer_pre_hooks','_global_optimizer_post_hooks')
    local_optimizer_hooks=('_optimizer_step_pre_hooks','_optimizer_step_post_hooks','_optimizer_state_dict_pre_hooks','_optimizer_state_dict_post_hooks','_optimizer_load_state_dict_pre_hooks','_optimizer_load_state_dict_post_hooks')
    if any(getattr(optim_impl,k,None) for k in global_optimizer_hooks) or any(getattr(opt,k,None) for k in local_optimizer_hooks) or any(k in vars(opt) for k in ('step','zero_grad')):
        raise ValueError('Hooks unsupported: optimizer hooks/overrides')
    # Runtime pinned to Torch 2.11 CPU; absent introspection is fail-closed.
    get_saved_hook=getattr(torch._C._autograd,'_top_saved_tensors_default_hooks',None)
    if get_saved_hook is None or get_saved_hook(True) is not None:
        raise ValueError('Hooks unsupported: saved tensor hooks or unknown hook state')
    for root in (base,head):
        for m in root.modules():
            if any(getattr(m,k,None) for k in ('_forward_hooks','_forward_pre_hooks','_backward_hooks','_backward_pre_hooks')) or 'forward' in vars(m) or getattr(m,'_compiled_call_impl',None) is not None:
                raise ValueError('Hooks/compiled overrides unsupported')
        # Inspect *all* parameters and buffers, including frozen ones to catch
        # a tensor hooked when trainable, then frozen before this invocation.
        for t in (*root.parameters(),*root.buffers()):
            if getattr(t,'_backward_hooks',None) or getattr(t,'_post_accumulate_grad_hooks',None):
                raise ValueError('Hooks unsupported: tensor backward/accumulate hooks')


def _stamp(base,head):
    # Ordinary tensor versions/identity; external .data mutation/concurrency
    # outside the contract, as with native runtime. Does not read parameter data.
    obj=tuple((name,id(t),t.data_ptr(),t._version,t.requires_grad,tuple(t.shape),t.dtype) for root in (base,head) for name,t in list(root.named_parameters())+list(root.named_buffers()))
    modes=tuple((id(m),m.training,getattr(m,'p',None)) for root in (base,head) for m in root.modules())
    return obj,modes,base.window,base.memory,base.moe,head.refine_steps,head.reader_policy


def _x0(base,tok,previous=None):
    from model import rms_norm
    b=base.base;z=b.embed(tok);n=tok.size(1)
    if previous is None:
        smear=F.pad(z[:,:-1],(0,0,1,0))
        h1=F.pad(tok[:,:-1],(1,0));h2=F.pad(tok,(2,0))[:,:n]
    else:
        smear=torch.cat((b.embed(previous[:,-1:]),z[:,:-1]),1)
        history=torch.cat((previous,tok),1)
        h1=history[:,1:-1];h2=history[:,:-2]
    x0=rms_norm(z+smear*b.smear,b._eps)
    if base.memory:
        keys=tok*1000003+h1*9176+h2
        x0=x0+base.read(base.mem(keys%base.mem.num_embeddings))
    return x0


def _project(base,i,x,x0,c,s):
    from model import rms_norm,apply_rope
    b=base.base;block=b.blocks[i];a=block.attn;cfg=a.cfg;n=x.size(1)
    # Match the reviewed reference block operation order where practical.
    x=block.lam_resid*x+block.lam_x0*x0
    z=rms_norm(x,b._eps)
    def proj(layer,heads):return layer(z).view(1,n,heads,cfg.head_dim).transpose(1,2)
    q=apply_rope(rms_norm(proj(a.q_proj,cfg.n_head),cfg.eps),c,s)
    k=apply_rope(rms_norm(proj(a.k_proj,cfg.n_kv_head),cfg.eps),c,s)
    v=proj(a.v_proj,cfg.n_kv_head)
    return x,q,k,v


def _finish(base,i,x,y):
    from model import rms_norm
    b=base.base;block=b.blocks[i];n=x.size(1);d=b.cfg.d_model
    x=x+block.attn.o_proj(y.transpose(1,2).reshape(1,n,d))
    return x+block.mlp(rms_norm(x,b._eps))


def _attend(q,k,v,backend,*,offset=0):
    # K spans [lo,hi) and Q spans [start,hi), so lower-right causal mask
    # is exact, unlike is_causal=True on non-square Q/K shapes.
    from nexus.encoder import grouped
    if backend=='grouped':return grouped(q,k,v,causal=(offset==0),lower_right=(offset>0))
    rep=q.size(1)//k.size(1)
    kk=k.repeat_interleave(rep,1);vv=v.repeat_interleave(rep,1)
    if offset==0:return F.scaled_dot_product_attention(q,kk,vv,is_causal=True)
    mask=torch.arange(k.size(2))[None,:]<=torch.arange(offset,offset+q.size(2))[:,None]
    return F.scaled_dot_product_attention(q,kk,vv,attn_mask=mask)


def _prefix_layer(base,i,x,x0,c,s,backend):
    from nexus.encoder import paired
    x,q,k,v=_project(base,i,x,x0,c,s)
    p=x.size(1);w=window_for(base,i)
    if w and p>w:
        if backend=='grouped':y=paired(q,k,v,w)
        else:
            y=torch.cat([_attend(q[:,:,a:min(a+w,p)],k[:,:,max(0,a-w):min(a+w,p)],v[:,:,max(0,a-w):min(a+w,p)],backend,offset=a-max(0,a-w)) for a in range(0,p,w)],2)
    else:y=_attend(q,k,v,backend)
    lo=crop_start(base,i,p)
    # Compact copies prevent a small local tail from retaining full storage
    # in the no-grad tape. During replay, gradients through the copy restore
    # the exact full-position K/V VJP including omitted zero adjoints.
    return _finish(base,i,x,y), k[:,:,lo:].contiguous(), v[:,:,lo:].contiguous()


def _loop(base,x0,layer,backend):
    from model import rms_norm
    from nexus.encoder import dense_experts
    x=x0; out=[]
    for i,repeat in CALLS[:11]:
        x,slot=layer(i,repeat,x);out.append(slot)
    gate=.25*torch.tanh(base.gate(rms_norm(x,base.base._eps)));before=x
    for i,repeat in CALLS[11:19]:
        x,slot=layer(i,repeat,x);out.append(slot)
    x=before+(x-before)*gate
    x=dense_experts(base,x) if backend=='grouped' else base._experts(x,None)[0]
    for i,repeat in CALLS[19:]:
        x,slot=layer(i,repeat,x);out.append(slot)
    return rms_norm(x,base.base._eps)[0],out


def prefix_graph(base,tokens,backend,*,remat=False):
    p=tokens.size(1);b=base.base;x0=_x0(base,tokens);c,s=b.cos[:p],b.sin[:p]
    def layer(i,repeat,x):
        def fn(z,root):return _prefix_layer(base,i,z,root,c,s,backend)
        y,k,v=checkpoint(fn,x,x0,use_reentrant=False,preserve_rng_state=True) if remat else fn(x,x0)
        return y,(k,v)
    return _loop(base,x0,layer,backend)


def _suffix_layer(base,i,p,x,x0,c,s,pk,pv,backend):
    x,q,k,v=_project(base,i,x,x0,c,s);n=x.size(1);end=p+n;w=window_for(base,i);lo0=crop_start(base,i,p)
    if pk.size(2)!=p-lo0 or pv.shape!=pk.shape:raise RuntimeError('Broken per-call cut geometry')
    pieces=[];start=p
    while start<end:
        if w and end>w:
            block_start=(start//w)*w;hi=min(end,block_start+w);lo=max(0,block_start-w)
        else:hi=end;lo=0
        if lo<p:
            if lo<lo0:raise RuntimeError('Causal prefix eviction error')
            kk=torch.cat((pk[:,:,lo-lo0:],k[:,:,:hi-p]),2);vv=torch.cat((pv[:,:,lo-lo0:],v[:,:,:hi-p]),2)
        else:kk=k[:,:,lo-p:hi-p];vv=v[:,:,lo-p:hi-p]
        qr=q[:,:,start-p:hi-p]
        if kk.size(2)!=hi-lo or qr.size(2)!=hi-start:raise RuntimeError('Bad causal spans')
        pieces.append(_attend(qr,kk,vv,backend,offset=start-lo));start=hi
    return _finish(base,i,x,torch.cat(pieces,2) if len(pieces)>1 else pieces[0])


def suffix_graph(base,tokens,prefix_tokens,prefix_slots,backend,*,remat=True):
    p=prefix_tokens.size(1);n=tokens.size(1)
    if n<1 or p<2:raise ValueError('Bad suffix dimensions')
    b=base.base;x0=_x0(base,tokens,prefix_tokens[:,-2:]);c,s=b.cos[p:p+n],b.sin[p:p+n]
    cursor=0
    def layer(i,repeat,x):
        nonlocal cursor
        if CALLS[cursor]!=(i,repeat):raise RuntimeError('Wrong recurrent slot')
        pk,pv=prefix_slots[cursor];cursor+=1
        def fn(z,root,k,v):return _suffix_layer(base,i,p,z,root,c,s,k,v,backend)
        # One short suffix graph fits the bounded branch budget and avoids
        # checkpoint overhead; long branches use the native layer policy.
        y=checkpoint(fn,x,x0,pk,pv,use_reentrant=False,preserve_rng_state=True) if remat else fn(x,x0,pk,pv)
        return y,None
    h,_=_loop(base,x0,layer,backend)
    if cursor!=22:raise RuntimeError('Missing logical calls')
    return h


def cut(base,head,opt,rows,p,execution,target_count,stop,stats):
    from nexus import engine,base as frozen
    backend=execution.backbone_mode
    ids=torch.tensor([rows[0][0][:p]],dtype=torch.long)
    before=_stamp(base,head);rng=torch.get_rng_state()
    def guard():
        engine.check_stop(stop)
        _require_unhooked(base,head,opt)
        if _stamp(base,head)!=before or not torch.equal(rng,torch.get_rng_state()):raise RuntimeError('Parameters/profile/RNG changed during prefix tape')
    guard()
    # Phase A: no graph. Retain the exact visible cut, compact and independent.
    with torch.no_grad():h,slots=prefix_graph(base,ids,backend)
    ph=h.detach().clone().requires_grad_()
    proxy_slots=[tuple(y.detach().clone().requires_grad_() for y in pair) for pair in slots]
    del h,slots
    leaves=(ph,*[y for pair in proxy_slots for y in pair]);actual_bytes=sum(y.numel()*y.element_size() for y in leaves)
    if actual_bytes!=tape_bound(base,p):raise RuntimeError('Cut storage accounting mismatch')
    stats.tape_bytes=actual_bytes;stats.prefix_outputs=len(leaves)
    total=head.match.new_zeros((),dtype=torch.float32)
    # Phase B: one suffix and native row head VJP at a time.
    for row in rows:
        guard();raw,start=row;n=len(raw)-1;tok=torch.tensor(raw[:-1],dtype=torch.long)
        remat=n-p>MAX_DIRECT_SUFFIX
        if n>p:
            if remat:stats.checkpointed_suffix_rows+=1
            else:stats.direct_suffix_rows+=1
        tail=suffix_graph(base,tok[p:][None],ids,proxy_slots,backend,remat=remat) if n>p else None
        hidden=torch.cat((ph,tail),0) if tail is not None else ph
        row_leaf=hidden.detach().requires_grad_()
        locations=torch.arange(start-1,n);targets=torch.tensor(raw[start:],dtype=torch.long)
        value=engine.accumulate_row(head,row_leaf,tok,locations,targets,lambda z:frozen.project(base,z),target_count,execution,'cpu',stop=stop)
        if row_leaf.grad is None:raise RuntimeError('Missing native row hidden VJP')
        total=total+value;engine.check_stop(stop);torch.autograd.backward(hidden,row_leaf.grad)
        del tail,hidden,row_leaf,tok,locations,targets,value
    guard();stats.adjoint_bytes=sum(y.grad.numel()*y.grad.element_size() for y in leaves if y.grad is not None)
    # Phase C: regenerate the exact cut with grad graph only after all branch
    # graphs are released. A single multi-output backward sums all adjoints.
    rh,rslots=prefix_graph(base,ids,backend,remat=True);replay=(rh,*[y for pair in rslots for y in pair])
    guard();outs=[];grads=[]
    for y,z in zip(replay,leaves,strict=True):
        if z.shape!=y.shape or z.dtype!=y.dtype or not torch.equal(z,y.detach()):raise RuntimeError('Prefix replay differs; refuse update')
        if z.grad is not None and y.requires_grad:
            if not torch.isfinite(z.grad).all():raise RuntimeError('Nonfinite cut adjoint')
            outs.append(y);grads.append(z.grad)
    if not outs:raise RuntimeError('No differentiable prefix outputs')
    torch.autograd.backward(tuple(outs),tuple(grads));guard()
    stats.differentiated_prefix_outputs=len(outs);stats.prefix_replay_count=1
    return total


def step(base,head,opt,rows,execution,stop=None):
    """Experimental full native AdamW step; exact native fallback by default."""
    from nexus import engine,production_engine
    expected,stochastic=_validate(base,head,opt,rows,execution)
    if any(getattr(obj,'_nexus_rc_unusable',False) for obj in (base,head,opt)):raise production_engine.UnusableTrainingState('Discard failed state')
    n=[len(ids)-1 for ids,_ in rows];p=_lc(rows);width=max(n)
    stats=Stats(rows=len(rows),logical_input_tokens=sum(n),prefix_tokens=p,suffix_tokens=sum(n)-p*len(rows))
    # Whole logical batch; can share across native microbatches, no reordering.
    reason='stochastic' if stochastic else ('too_few_rows' if len(rows)<2 else ('long' if width>2048 else ('short_or_nonshared' if p<MIN_PREFIX or p*2<width else ('tape_cap' if tape_bound(base,p)>MAX_TAPE_BYTES else ''))))
    if reason:
        stats.mode='native_fallback';stats.fallback_reason=reason
        stats.api_forward_positions=sum(max(len(ids)-1 for ids,_ in g)*len(g) for g in engine.groups(rows,execution));stats.api_backward_positions=stats.api_forward_positions
        return production_engine.optimize_step(base,head,opt,rows,'cpu',execution,stop),stats
    stats.api_forward_positions=2*p+stats.suffix_tokens
    stats.api_backward_positions=p+stats.suffix_tokens
    prior=getattr(opt,'_nexus_rc_active_slots',None);current={i for i,q in enumerate(expected) if q in opt.state}
    if prior is None:
        if opt.state:raise ValueError('Missing native slot history')
        prior=()
    if type(prior) is not tuple or tuple(sorted(set(prior)))!=prior or any(type(i) is not int or not 0<=i<len(expected) for i in prior) or current!=set(prior) or len(opt.state)!=len(current):raise ValueError('Bad native slot history')
    geometry=vars(execution).copy();rng=torch.get_rng_state();started=False;count=sum(len(ids)-start for ids,start in rows)
    try:
        opt.zero_grad(set_to_none=True);total=cut(base,head,opt,rows,p,execution,count,stop,stats)
        engine.check_stop(stop)
        if not torch.isfinite(total):raise RuntimeError('Nonfinite loss')
        torch.nn.utils.clip_grad_norm_(expected,1.,error_if_nonfinite=True);engine.check_stop(stop)
        _require_unhooked(base,head,opt)
        active={i for i,q in enumerate(expected) if q.grad is not None};started=True;opt.step()
        if not torch.stack([q.isfinite().all() for q in expected]).all():raise RuntimeError('Nonfinite state')
        slots=set(prior)|active;observed={i for i,q in enumerate(expected) if q in opt.state}
        if observed!=slots or len(opt.state)!=len(observed):raise RuntimeError('AdamW slot coverage mismatch')
        opt._nexus_rc_active_slots=tuple(sorted(slots))
        execution.last_nll_only_rows=execution.last_depth_positions=execution.last_counterfactual_rows=0
        execution.last_status_rows=execution.last_retrieval_groups=execution.last_teacher_positions=0;execution.last_status_classes=(0,0,0)
        return (float(total),count),stats
    except BaseException as exc:
        for q in expected:q.grad=None
        if started:
            for obj in (base,head,opt):obj._nexus_rc_unusable=True
            raise production_engine.UnusableTrainingState('Discard state after AdamW begins') from exc
        torch.set_rng_state(rng);vars(execution).update(geometry);raise

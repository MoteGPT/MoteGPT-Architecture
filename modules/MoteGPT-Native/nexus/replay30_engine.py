"""Opt-in N30 dense training. Three fixed N28 seams reproduced verbatim except
for explicit dispatch/span plumbing. See replay30_profile for exact pins.
No runtime patching or alteration of other backends."""
import torch, gc
from .engine import (Execution, StepCancelled, check_stop, chunk_hidden, amp,
    groups, teacher_hidden_group, accumulate_row, frozen, peft, tied_w8,
    depth_consistency, counterfactual, answerability, grounding, retention)
from . import engine, replay30_encoder as replay

def hidden_groups(base,rows,device,execution,stop=None,*,span):
    tied_w8.require_original(base)
    peft.require_training_source(base)
    peft.require_complete(base)
    peft.require_rank_profile(base)
    x=torch.tensor([ids[:-1]+[30001]*(max(len(r[0])-1 for r in rows)-len(ids)+1) for ids,_ in rows],
                   device=device,dtype=torch.long)
    if execution.backbone_mode=="grouped" or execution.peft_train:
        from .replay30_encoder import forward_replay as forward
        run=lambda ids,passes:forward(base,ids,passes,checkpoint_layers=execution.peft_train,
                                        use_grouped=True,span=span,poll=lambda:check_stop(stop))
    else:
        run=base
    with (torch.enable_grad() if execution.peft_train else torch.no_grad()),amp(device,"bf16"):
        check_stop(stop)
        frozen_hidden=chunk_hidden(run,x,stop=lambda:check_stop(stop)) if x.size(1)>2048 else run(x,2)[0]
    return (frozen_hidden.float() if execution.peft_train else frozen_hidden.float().detach()),x

def accumulate_step(base,head,rows,device,execution,target_count,stop=None,*,span,retrieval=None,teacher=None,status=None,nll_only=(),counterfactual_plan=None,depth_plan=None):
    tied_w8.require_original(base)
    peft.require_training_source(base)
    peft.require_complete(base)
    peft.require_rank_profile(base)
    total=head.match.new_zeros((),dtype=torch.float32)
    cache=execution.hidden_cache
    if execution.peft_train and cache is not None:
        raise ValueError("Trainable backbone activations cannot be cached")
    if depth_plan is not None and (len(depth_plan.per_row)!=len(rows) or
        depth_plan.total_positions!=sum(map(len,depth_plan.per_row)) or not 0<depth_plan.total_positions<=depth_consistency.POSITION_LIMIT or
        depth_plan.student_depth!=head.refine_steps or execution.depth_weight<=0 or head.refine_limit!=2 or head.refine_steps not in (0,1)):
        raise ValueError("Depth consistency plan differs from logical batch/runtime depth")
    logical_index=0
    for selected in groups(rows,execution):
        check_stop(stop)
        positions_here=teacher.per_row[logical_index:logical_index+len(selected)] if teacher is not None else ((),)*len(selected)
        prior=teacher_hidden_group(base,selected,positions_here,device,execution,stop) if teacher is not None and execution.peft_train and any(positions_here) else {}
        known=[cache.get(row) if cache else None for row in selected]
        misses=[row for i,row in enumerate(selected) if known[i] is None]
        if misses:
            hidden,x=hidden_groups(base,misses,device,execution,stop,span=span)
        if execution.peft_train:
            # One VJP through the checkpointed transformer per microbatch, not
            # one backbone backward for each supervised chunk.
            hidden_grad=torch.zeros_like(hidden)
        j=0
        for i,row in enumerate(selected):
            kwargs={"stop":stop}
            pure=bool(nll_only and nll_only[logical_index])
            if pure and ((retrieval is not None and retrieval.per_row[logical_index]) or (status is not None and status.per_row[logical_index] is not None) or positions_here[i] or (depth_plan is not None and depth_plan.per_row[logical_index])):
                raise ValueError("NLL-only state row cannot receive auxiliary labels")
            if execution.teacher_weight or pure:
                # Genuine teacher replaces local anchor. Computed state base
                # objective is response NLL even with teacher off; only the
                # separately opted-in counterfactual margin may be additive.
                kwargs["anchor"]=0.
            if retrieval is not None and retrieval.per_row[logical_index]:
                kwargs.update(retrieval_groups=retrieval.per_row[logical_index],retrieval_total=retrieval.total_groups)
            if status is not None and status.per_row[logical_index] is not None:
                kwargs.update(status_label=status.per_row[logical_index],status_total=status.total_rows)
            if counterfactual_plan is not None and counterfactual_plan.per_row[logical_index] is not None:
                if not pure:raise ValueError("Counterfactual label outside computed state objective scope")
                kwargs.update(cf_entry=counterfactual_plan.per_row[logical_index],cf_total=counterfactual_plan.total_rows)
            if depth_plan is not None and depth_plan.per_row[logical_index]:
                kwargs.update(depth_positions=depth_plan.per_row[logical_index],depth_total=depth_plan.total_positions)
            logical_index+=1
            ids,start=row
            n=len(ids)-1
            if known[i] is None:
                h=hidden[j,:n]
                tokens=x[j,:n]
                j+=1
                if cache:
                    cache.put(row,h)
            else:
                h=known[i].to(device)
                tokens=torch.tensor(ids[:-1],device=device,dtype=torch.long)
            positions=torch.arange(start-1,n,device=device)
            labels=torch.tensor(ids[start:],device=device,dtype=torch.long)
            if positions_here[i]:
                prior_hidden=prior[i] if execution.peft_train else h.detach().index_select(0,torch.tensor(positions_here[i],device=device,dtype=torch.long))
                kwargs.update(teacher_positions=positions_here[i],teacher_hidden=prior_hidden,teacher_total=teacher.total_positions)
            if execution.peft_train:
                # A detached row leaf accumulates gradients from every query
                # chunk and from both key/value projections independently.
                proxy=h.detach().requires_grad_()
                total=total+accumulate_row(head,proxy,tokens,positions,labels,
                            lambda z:frozen.project(base,z),target_count,execution,device,**kwargs)
                if proxy.grad is None:
                    raise RuntimeError("Missing LoRA input gradients")
                hidden_grad[j-1,:n].copy_(proxy.grad)
                del proxy
            else:
                total=total+accumulate_row(head,h,tokens,positions,labels,
                            lambda z:frozen.project(base,z),target_count,execution,device,**kwargs)
        if execution.peft_train:
            check_stop(stop)
            torch.autograd.backward(hidden,hidden_grad)
            del hidden_grad
        # Drop the activation group before the next backbone forward.
        del h,tokens,positions,labels,known,prior
        if misses:
            del hidden,x
    if logical_index!=len(rows):
        raise RuntimeError("Logical batch row cursor mismatch")
    return total

def _optimize(base,head,optimizer,rows,device,execution=None,stop=None,*,span,retrieval_metadata=None,status_metadata=None,nll_only=None,counterfactual_metadata=None):
    tied_w8.require_original(base)
    peft.require_training_source(base)
    peft.require_complete(base)
    peft.require_rank_profile(base)
    if execution is None:
        execution=Execution()
    count=sum(len(ids)-start for ids,start in rows)
    if count<=0:
        raise ValueError("Empty targets")
    if not 0<=execution.retrieval_weight<=.2 or not 0<=execution.teacher_weight<=.1 or not 0<=execution.status_weight<=.1 or not 0<=execution.counterfactual_weight<=.1 or type(execution.depth_weight) not in (int,float) or not 0<=execution.depth_weight<=.1:
        raise ValueError("Invalid auxiliary weight")
    if nll_only is not None and (type(nll_only) not in (tuple,list) or len(nll_only)!=len(rows) or any(type(x) is not bool for x in nll_only)):
        raise ValueError("Invalid logical NLL-only objective mask")
    pure=tuple(nll_only) if nll_only is not None else ()
    execution.last_nll_only_rows=sum(pure)
    if execution.last_nll_only_rows:
        for meta in (retrieval_metadata,status_metadata):
            if meta is not None and (type(meta) not in (tuple,list) or len(meta)!=len(rows) or any(flag and m is not None for flag,m in zip(pure,meta))):
                raise ValueError("NLL-only state row cannot receive auxiliary labels")
    depth_plan=None;execution.last_depth_positions=0
    if execution.depth_weight:
        prepared_depth=depth_consistency.prepare_batch(rows,head.refine_steps,head.refine_limit,exclude=pure if pure else None)
        execution.last_depth_positions=prepared_depth.total_positions
        if prepared_depth.total_positions:depth_plan=prepared_depth
    cf_plan=None;execution.last_counterfactual_rows=0
    if execution.counterfactual_weight:
        if head.copy_policy!="source":raise ValueError("Counterfactual objective requires explicit source copy policy")
        prepared_cf=counterfactual.prepare_batch(rows,counterfactual_metadata,pure)
        execution.last_counterfactual_rows=prepared_cf.total_rows
        if prepared_cf.total_rows:cf_plan=prepared_cf
    if bool(getattr(head,"answerability",None) is not None)!=bool(execution.status_weight):
        raise ValueError("Status diagnostic/learning profile differs")
    status=None;execution.last_status_rows=0;execution.last_status_classes=(0,0,0)
    if execution.status_weight:
        prepared_status=answerability.prepare_batch(rows,status_metadata,head.copy_policy)
        execution.last_status_rows=prepared_status.total_rows;execution.last_status_classes=prepared_status.class_counts
        if prepared_status.total_rows:status=prepared_status
    retrieval=None
    execution.last_retrieval_groups=0
    if execution.retrieval_weight:
        prepared=grounding.prepare_batch(rows,retrieval_metadata,head.refine_steps,head.copy_policy)
        execution.last_retrieval_groups=prepared.total_groups
        if prepared.total_groups:retrieval=prepared
    teacher=None
    params=[p for g in optimizer.param_groups for p in g["params"]]
    execution.last_teacher_positions=0
    if isinstance(base,torch.nn.Module):peft.validate_head_storage(base,head)
    attached=getattr(base,"_nexus_peft",None)
    static_rank=getattr(attached,"rank_profile",peft.rank_profiles.UNIFORM)!=peft.rank_profiles.UNIFORM
    if execution.teacher_weight or execution.status_weight or execution.retrieval_weight or execution.counterfactual_weight or execution.depth_weight or execution.last_nll_only_rows or static_rank or execution.peft_train or getattr(attached,"mode","head")!="head":
        # Freeze the source for every new auxiliary objective, even status-only
        # or retrieval-only direct API calls outside the regular CLI.
        if base is None:raise ValueError("Auxiliary execution requires the attached prior/PEFT profile")
        mode=peft.metadata(base)[0]["mode"]
        modules={name:m for name,m in base.named_modules() if isinstance(m,peft.LoRALinear)}
        has_adapters=bool(modules)
        if base.training or has_adapters!=execution.peft_train or (mode!="head")!=execution.peft_train:
            raise ValueError("Auxiliary execution does not match attached prior/PEFT profile")
        # An accidental requires_grad on the tied embedding, base_layer or
        # residual parameters would silently turn the target prior into a moving
        # teacher. Only exact A/B leaves and Nexus head parameters may update.
        adapter_ids=peft.validate_adapter_leaves(base,modules)
        permitted=adapter_ids|{id(p) for p in head.parameters()}
        if any(id(p) not in permitted for p in params):
            raise ValueError("Auxiliary/static-rank optimizer contains a non-adapter parameter")
        if static_rank:peft.rank_optimizer_order(base,head,optimizer)
        if mode=="qlora" and (peft.metadata(base)[1] is None or peft.residual_id(base) is None or not any(isinstance(m,peft.NF4Linear) for m in base.modules())):
            raise ValueError("QLoRA auxiliary lacks verified packed/residual lineage")
    elif isinstance(base,torch.nn.Module):
        # Even the legacy head-only lambda0 path must never update a
        # frozen tied embedding or accept an unrelated optimizer parameter.
        if any(p.requires_grad for p in base.parameters()):
            raise ValueError("Frozen source contains an unfrozen non-adapter backbone parameter")
        if any(id(p) not in {id(q) for q in head.parameters()} for p in params):
            raise ValueError("Head-only optimizer contains a non-head parameter")
    if execution.teacher_weight:
        prepared_teacher=retention.prepare_batch(rows,exclude=pure if pure else None)
        execution.last_teacher_positions=prepared_teacher.total_positions
        if prepared_teacher.total_positions:teacher=prepared_teacher
    # At zero weight metadata is never read, and legacy objective is exact.
    # Retrying is permitted ONLY before the optimizer update has begun.
    if not params or not all(p.requires_grad for p in params):
        raise ValueError("Optimizer must contain only trainable adapter parameters")
    cpu_rng=torch.get_rng_state() if execution.peft_train else None
    cuda_rng=torch.cuda.get_rng_state() if execution.peft_train and device=="cuda" else None
    while True:
        optimizer.zero_grad(set_to_none=True)
        if cpu_rng is not None:
            torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state(cuda_rng)
        try:
            check_stop(stop)
            extra={}
            if retrieval is not None:extra["retrieval"]=retrieval
            if teacher is not None:extra["teacher"]=teacher
            if status is not None:extra["status"]=status
            if execution.last_nll_only_rows:extra["nll_only"]=pure
            if cf_plan is not None:extra["counterfactual_plan"]=cf_plan
            if depth_plan is not None:extra["depth_plan"]=depth_plan
            total=accumulate_step(base,head,rows,device,execution,count,stop,span=span,**extra)
            check_stop(stop)
            if not torch.isfinite(total).item():
                raise RuntimeError("Non-finite training loss; no update")
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        except StepCancelled:
            optimizer.zero_grad(set_to_none=True)
            raise
        except torch.cuda.OutOfMemoryError:
            if device!="cuda" or not execution.shrink():
                raise
            optimizer.zero_grad(set_to_none=True)
            print("CUDA allocation retry, same logical batch: "+execution.summary(),flush=True)
        else:
            break
        # Outside the exception scope: traceback references no longer retain activations.
        gc.collect()
        torch.cuda.empty_cache()
    # Do not retry if optimizer.step or parameter validation itself fails.
    try:
        check_stop(stop)
    except StepCancelled:
        optimizer.zero_grad(set_to_none=True)
        raise
    optimizer.step()
    finite=torch.stack([p.isfinite().all() for p in params]).all()
    if not finite.item():
        raise RuntimeError("Non-finite parameters; last persisted snapshot unchanged")
    return float(total),count

def optimize_flat(base,head,optimizer,rows,device,execution=None,stop=None,*,profile,**kwargs):
    from . import replay30_profile as rp
    from .train import backend_model_contract
    rp.verify_runtime(profile)
    mode=peft.metadata(base)[0]["mode"]
    if (execution is None or device!="cpu" or execution.head_precision!="fp32" or
        execution.backbone_mode!="grouped" or execution.hidden_cache is not None or
        mode!=profile["mode"] or bool(execution.peft_train)!=(mode!="head") or
        not rp.same(execution.geometry(),profile["geometry"]) or
        any((execution.teacher_weight,execution.retrieval_weight,execution.status_weight,
             execution.depth_weight,execution.counterfactual_weight)) or
        any(v is not None for v in kwargs.values()) or len(rows)!=profile["batch"] and not profile["smoke"]):
        raise ValueError("N30 dense replay execution differs from pinned profile")
    backend_model_contract(base,head)
    if (base.training or any(t.device.type!="cpu" or t.is_meta or t.is_complex() or
        t.is_floating_point() and t.dtype!=torch.float32 for t in (*base.parameters(),*base.buffers()))):
        raise ValueError("N30 requires a frozen plain FP32 CPU source")
    if any(len(row[0])-1>profile["context"] for row in rows):
        raise ValueError("N30 row exceeds pinned context")
    rng=torch.get_rng_state()
    try:
        if mode=="head":
            return engine.optimize_step(base,head,optimizer,rows,device,execution,stop=stop,**kwargs)
        return _optimize(base,head,optimizer,rows,device,execution,stop=stop,span=profile["span"],**kwargs)
    except (StepCancelled,replay.ReplayMutationError):
        # Narrow exceptions raised only before optimizer.step; no pretending
        # post-commit errors can be rolled back. Retrying starts clean.
        optimizer.zero_grad(set_to_none=True)
        torch.set_rng_state(rng)
        raise

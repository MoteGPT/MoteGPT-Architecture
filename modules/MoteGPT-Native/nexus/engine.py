"""Bounded Nexus optimizer: logical batches, cached projected memory, exact VJP.
This module owns only the adapter optimizer, never the frozen backbone.
"""
from dataclasses import dataclass
from contextlib import nullcontext
from collections import OrderedDict
import gc
import torch
from torch.utils.checkpoint import checkpoint
from .head import Memory
from .chunks import hidden as chunk_hidden
from . import base as frozen
from . import grounding,retention,peft,answerability,counterfactual,tied_w8,depth_consistency


@dataclass
class Execution:
    microbatch: int=2
    token_budget: int=1536
    query_chunk: int=32
    activation_checkpoint: bool=False
    head_precision: str="fp32"
    backbone_mode: str="reference"
    hidden_cache: object|None=None
    peft_train: bool=False
    retrieval_weight: float=0.
    last_retrieval_groups: int=0
    teacher_weight: float=0.
    last_teacher_positions: int=0
    status_weight: float=0.
    last_status_rows: int=0
    last_status_classes: tuple=(0,0,0)
    last_nll_only_rows: int=0
    counterfactual_weight: float=0.
    last_counterfactual_rows: int=0
    depth_weight: float=0.
    last_depth_positions: int=0

    def geometry(self):
        return dict(microbatch=self.microbatch,token_budget=self.token_budget,
                    query_chunk=self.query_chunk,activation_checkpoint=self.activation_checkpoint)

    def restore_geometry(self,value):
        if type(value) is not dict or set(value)!=set(self.geometry()):
            raise ValueError("Invalid execution geometry in checkpoint")
        if type(value["microbatch"]) is not int or not 1<=value["microbatch"]<=16 or type(value["token_budget"]) is not int or not 128<=value["token_budget"]<=8192 or type(value["query_chunk"]) is not int or not 4<=value["query_chunk"]<=128 or type(value["activation_checkpoint"]) is not bool:
            raise ValueError("Unsupported effective execution geometry")
        for key,val in value.items():
            setattr(self,key,val)

    def shrink(self):
        # Execution settings do not resample the logical batch or change targets.
        if self.microbatch>1:
            self.microbatch=max(1,self.microbatch//2)
            return True
        if self.query_chunk>4:
            self.query_chunk=max(4,self.query_chunk//2)
            return True
        if not self.activation_checkpoint:
            self.activation_checkpoint=True
            return True
        return False

    def summary(self):
        return f"microbatch={self.microbatch}, token budget={self.token_budget}, query chunk={self.query_chunk}, remat={self.activation_checkpoint}, head={self.head_precision}, encoder={self.backbone_mode}, host cache={self.hidden_cache.limit//(1024**2) if self.hidden_cache else 0} MiB"


class StepCancelled(RuntimeError):
    """Stop requested before any optimizer update in the logical batch."""


def check_stop(stop):
    if stop is not None and stop():
        raise StepCancelled("Deadline or STOP reached before update")


class HiddenCache:
    """Bounded exact-FP32 host LRU for immutable natural training examples only.

    Procedurally generated rows are never admitted. The frozen backbone is fixed
    for the process; cached feature tensors never enter a checkpoint or disk.
    """
    def __init__(self,source,limit):
        self.admitted={id(row) for row in source}
        self.limit=limit
        self.bytes=0
        self.entries=OrderedDict()

    def key(self,row):
        if self.limit<=0 or id(row) not in self.admitted:
            return None
        return tuple(row[0][:-1])

    def get(self,row):
        key=self.key(row)
        value=self.entries.get(key)
        if value is not None:
            self.entries.move_to_end(key)
        return value

    def put(self,row,hidden):
        key=self.key(row)
        if key is None or key in self.entries:
            return
        size=hidden.numel()*4
        if size>self.limit:
            return
        while self.bytes+size>self.limit and self.entries:
            _,old=self.entries.popitem(last=False)
            self.bytes-=old.numel()*old.element_size()
        # Clone CPU views, so no reference retains the full parent batch.
        self.entries[key]=hidden.detach().to(device="cpu",dtype=torch.float32,copy=True).contiguous()
        self.bytes+=size


def groups(rows,execution):
    """Preserve the logical row order; pad only short rows in bounded batches."""
    group=[]
    longest=0
    for row in rows:
        L=len(row[0])-1
        if L>2048:
            if group:
                yield group
                group=[]
                longest=0
            yield [row]
        else:
            width=max(longest,L)
            if group and (len(group)>=execution.microbatch or width*(len(group)+1)>execution.token_budget):
                yield group
                group=[]
                longest=0
            group.append(row)
            longest=max(longest,L)
    if group:
        yield group


def amp(device,precision):
    return torch.autocast("cuda",dtype=torch.bfloat16) if device=="cuda" and precision=="bf16" else nullcontext()


def accumulate_row(head,h,tokens,positions,labels,project,total_targets,execution,device,anchor=.08,stop=None,*,retrieval_groups=(),retrieval_total=0,teacher_positions=(),teacher_hidden=None,teacher_total=0,status_label=None,status_total=0,cf_entry=None,cf_total=0,depth_positions=(),depth_total=0):
    """Compute each projected bank once, then accumulate its vector-Jacobian product.

    During each query chunk, key/value proxies are leaf FP32 tensors. Gradients
    of all chunks accumulate on those leaves. At the end a single backward through
    the original projection computes exactly the same weight-gradient sum.
    """
    with amp(device,execution.head_precision):
        original=head.transitions(h,tokens)
    k=original.keys.detach().requires_grad_()
    v=original.values.detach().requires_grad_()
    result=h.new_zeros((),dtype=torch.float32)
    def objective(h0,p,y,k0,v0):
        bank=Memory(k0,v0,original.key_ids,original.prev_ids,original.successors,original.valid,original.read_valid)
        return head.loss_projected(h0,tokens,p,y,bank,project,anchor)
    offset=0
    for p in positions.split(execution.query_chunk):
        check_stop(stop)
        y=labels[offset:offset+len(p)]
        offset+=len(p)
        with amp(device,execution.head_precision):
            part=checkpoint(objective,h,p,y,k,v,use_reentrant=False,preserve_rng_state=False) if execution.activation_checkpoint else objective(h,p,y,k,v)
            loss=part/total_targets
        # The forward autocast region is already closed.
        loss.backward()
        result=result+loss.detach()
    if retrieval_groups:
        # One separate observable query at the FINAL prompt position, using
        # the same h/key/value proxies as NLL. Gold never enters the trace.
        check_stop(stop)
        if retrieval_total<len(retrieval_groups) or execution.retrieval_weight<=0:
            raise ValueError("Invalid logical retrieval denominator")
        bank=Memory(k,v,original.key_ids,original.prev_ids,original.successors,original.valid,original.read_valid)
        with amp(device,execution.head_precision):
            traces,visible=head.retrieval_trace(h,tokens,positions[:1],bank)
        ret_sum,ret_count=grounding.marginal_loss(traces,visible,retrieval_groups)
        if ret_count!=len(retrieval_groups):
            raise RuntimeError("Retrieval visibility changed after logical preflight; no optimizer update")
        auxiliary=ret_sum*(execution.retrieval_weight/retrieval_total)
        auxiliary.backward()
        result=result+auxiliary.detach()
    if status_label is not None:
        check_stop(stop)
        if execution.status_weight<=0 or status_total<=0 or type(status_label) is not int or not 0<=status_label<len(answerability.CLASSES):
            raise ValueError("Invalid logical status denominator/label")
        bank=Memory(k,v,original.key_ids,original.prev_ids,original.successors,original.valid,original.read_valid)
        with amp(device,execution.head_precision):
            logits=head.status_from_bank(h,tokens,positions[:1],bank)
            target=torch.tensor([status_label],device=tokens.device,dtype=torch.long)
            auxiliary=torch.nn.functional.cross_entropy(logits.float(),target,reduction="sum")*(execution.status_weight/status_total)
        auxiliary.backward()
        result=result+auxiliary.detach()
    if cf_entry is not None:
        # Same observed prefix and row as normal CE. Opposite answer token is
        # a label used only AFTER full final-mixture probability computation.
        check_stop(stop)
        query,correct,other=cf_entry
        if (execution.counterfactual_weight<=0 or cf_total<=0 or type(query) is not int or not 0<=query<len(tokens)-1
            or not positions.eq(query).any().item() or int(tokens[query+1].item())!=correct):
            raise ValueError("Invalid counterfactual query/denominator")
        bank=Memory(k,v,original.key_ids,original.prev_ids,original.successors,original.valid,original.read_valid)
        p=torch.tensor([query],device=tokens.device,dtype=torch.long)
        with amp(device,execution.head_precision):
            modified,log_ptr,log_gate,log_generate=head.rows_from_bank(h,tokens,p,bank,log_pointer=True)
            vocab=project(modified).float().log_softmax(-1)
            logp=retention.log_mixture(vocab,log_ptr,log_gate,log_generate,bank.successors)
            auxiliary=counterfactual.margin_sum(logp,correct,other)*(execution.counterfactual_weight/cf_total)
        auxiliary.backward()
        result=result+auxiliary.detach()
    if teacher_positions:
        if teacher_hidden is None or teacher_hidden.requires_grad or teacher_hidden.shape!=(len(teacher_positions),head.cfg.width) or teacher_total<len(teacher_positions) or execution.teacher_weight<=0:
            raise ValueError("Invalid detached prior/teacher denominator")
        bank=Memory(k,v,original.key_ids,original.prev_ids,original.successors,original.valid,original.read_valid)
        tp=torch.tensor(teacher_positions,device=tokens.device,dtype=torch.long)
        offset=0
        for p in tp.split(retention.CHUNK):
            check_stop(stop)
            prior_h=teacher_hidden[offset:offset+len(p)]
            offset+=len(p)
            with amp(device,execution.head_precision):
                modified,log_ptr,log_gate,log_generate=head.rows_from_bank(h,tokens,p,bank,log_pointer=True)
                vocab=project(modified).float().log_softmax(-1)
                student=retention.log_mixture(vocab,log_ptr,log_gate,log_generate,bank.successors)
                with torch.no_grad():
                    teacher=project(prior_h).float().log_softmax(-1)
                kl=retention.kl_sum(teacher,student)
                auxiliary=kl*(execution.teacher_weight/teacher_total)
            auxiliary.backward()
            result=result+auxiliary.detach()
    if depth_positions:
        # Same already projected bank and observed LoRA/dropout hidden state.
        # Teacher uses explicit depth2 under no_grad, no second backbone.
        check_stop(stop)
        if (execution.depth_weight<=0 or head.refine_limit!=2 or head.refine_steps not in (0,1) or
            type(depth_total) is not int or not len(depth_positions)<=depth_total<=depth_consistency.POSITION_LIMIT or
            any(type(i) is not int or not 0<=i<len(tokens)-1 or not positions.eq(i).any().item()
                or int(tokens[i+1].item()) in (7374,7375,7376,30000,30001,30002) for i in depth_positions) or
            len(set(depth_positions))!=len(depth_positions)):
            raise ValueError("Invalid depth consistency query or logical denominator")
        bank=Memory(k,v,original.key_ids,original.prev_ids,original.successors,original.valid,original.read_valid)
        chosen=torch.tensor(depth_positions,device=tokens.device,dtype=torch.long)
        for p in chosen.split(depth_consistency.CHUNK):
            check_stop(stop)
            with amp(device,execution.head_precision):
                auxiliary=depth_consistency.loss_sum(head,h,tokens,p,bank,project)*(execution.depth_weight/depth_total)
            auxiliary.backward()
            result=result+auxiliary.detach()
    # Do not backpropagate through a GPU-projected bank separately for every
    # output token. All trainable query/refiner/gate grads already accumulated.
    torch.autograd.backward((original.keys,original.values),
        (k.grad if k.grad is not None else torch.zeros_like(k),
         v.grad if v.grad is not None else torch.zeros_like(v)))
    return result


def hidden_groups(base,rows,device,execution,stop=None):
    tied_w8.require_original(base)
    peft.require_training_source(base)
    peft.require_complete(base)
    peft.require_rank_profile(base)
    x=torch.tensor([ids[:-1]+[30001]*(max(len(r[0])-1 for r in rows)-len(ids)+1) for ids,_ in rows],
                   device=device,dtype=torch.long)
    if execution.backbone_mode=="grouped" or execution.peft_train:
        from .encoder import forward
        run=lambda ids,passes:forward(base,ids,passes,checkpoint_layers=execution.peft_train,
                                        use_grouped=execution.backbone_mode=="grouped")
    else:
        run=base
    with (torch.enable_grad() if execution.peft_train else torch.no_grad()),amp(device,"bf16"):
        check_stop(stop)
        frozen_hidden=chunk_hidden(run,x,stop=lambda:check_stop(stop)) if x.size(1)>2048 else run(x,2)[0]
    return (frozen_hidden.float() if execution.peft_train else frozen_hidden.float().detach()),x


def teacher_hidden_group(base,rows,position_sets,device,execution,stop=None):
    """Sequential detached prior forward before student activation group.

    Retain at most POSITION_LIMIT hidden rows across the logical batch, not full
    teacher logits or a duplicated dense backbone. Same exact frozen/packed
    source and recurrent passes; only LoRA contributions are disabled.
    """
    tied_w8.require_original(base)
    peft.require_training_source(base)
    peft.require_complete(base)
    peft.require_rank_profile(base)
    eligible=[i for i,p in enumerate(position_sets) if p]
    if not eligible:return {}
    if not any(isinstance(m,peft.LoRALinear) for m in base.modules()):
        raise ValueError("PEFT teacher requested without attached adapters")
    chosen=[rows[i] for i in eligible]
    width=max(len(r[0])-1 for r in chosen)
    x=torch.tensor([ids[:-1]+[30001]*(width-len(ids)+1) for ids,_ in chosen],device=device,dtype=torch.long)
    from .encoder import forward
    run=lambda ids,passes:forward(base,ids,passes,checkpoint_layers=False,use_grouped=execution.backbone_mode=="grouped")
    with torch.no_grad(),peft.frozen_teacher(),amp(device,"bf16"):
        check_stop(stop)
        hidden=chunk_hidden(run,x,stop=lambda:check_stop(stop)) if width>2048 else run(x,2)[0]
        selected={}
        for j,i in enumerate(eligible):
            pos=torch.tensor(position_sets[i],device=device,dtype=torch.long)
            selected[i]=hidden[j].index_select(0,pos).float().detach().clone()
    return selected


def accumulate_step(base,head,rows,device,execution,target_count,stop=None,*,retrieval=None,teacher=None,status=None,nll_only=(),counterfactual_plan=None,depth_plan=None):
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
            hidden,x=hidden_groups(base,misses,device,execution,stop)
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


def optimize_step(base,head,optimizer,rows,device,execution=None,stop=None,*,retrieval_metadata=None,status_metadata=None,nll_only=None,counterfactual_metadata=None):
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
            total=accumulate_step(base,head,rows,device,execution,count,stop,**extra)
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


def configure_cuda(request_mib):
    """Limit PyTorch's allocator, not the physical GPU power limit or fan."""
    if not 1024<=request_mib<=6144:
        raise ValueError("Nexus on 8GB accepts a PyTorch allocator cap of 1024..6144 MiB")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with native BF16 is required by this training path")
    free,total=torch.cuda.mem_get_info()
    mib=1024**2
    # Keep at least 768 MiB of current free capacity outside this budget.
    budget=min(request_mib*mib,free-768*mib,int(total*.88))
    if budget<1536*mib:
        raise RuntimeError("Not enough free GPU memory for an isolated Nexus run; no training started")
    torch.cuda.set_per_process_memory_fraction(budget/total)
    print(f"PyTorch allocator cap: {budget//mib} MiB; hardware settings unchanged.",flush=True)
    return int(budget//mib)

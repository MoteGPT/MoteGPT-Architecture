"""T2: exact bounded-block reverse VJP on a frozen N24 source.

No full-sequence autograd tape. Only one query chunk has vocabulary
activations and only one scan block has recurrence activations at a time.
"""
import math
import torch
from nexus import peft,base,tied_w8
from nexus.chunks import hidden as chunk_hidden,MAX_MEMORY
from nexus.engine import StepCancelled,check_stop
from nexus.train import validate_generated
from .tempo_trace import TempoTrace

OBJECTIVE="tempo-mixture-next-token-vjp-v1"

def _frozen(net,head):
    if getattr(head,"_nexus_banktiles_anchor",False):raise ValueError("BankTiles-trained/derived anchor cannot use Tempo side training")
    tied_w8.require_original(net)
    peft.ensure_inference(net)
    peft.require_training_source(net)
    if (getattr(net,"_nexus_merged",False) or any(m.training for m in net.modules()) or
        head.training or any(m.training for m in head.modules()) or
        any(p.requires_grad or p.grad is not None for p in list(head.parameters())+list(net.parameters()))):
        raise ValueError("T2 backbone, PEFT and Nexus head must all be frozen eval modules")

def _guard_storage(net,head,side,opt):
    from .tempo_train_state import _order
    names=_order(side,opt)
    peft.validate_head_storage(net,side)
    peft.validate_head_storage(head,side)
    stores={peft._storage_key(t) for m in (net,head,side) for t in (*m.parameters(),*m.buffers())}
    stores.update(peft._storage_key(p.grad) for p in side.parameters() if p.grad is not None)
    if opt.state and set(opt.state)!=set(names.values()):
        raise ValueError("T2 AdamW leaf state mismatch")
    steps=set()
    for p,state in opt.state.items():
        if type(state) is not dict or set(state)!={"step","exp_avg","exp_avg_sq"}:
            raise ValueError("T2 AdamW state keys mismatch")
        for k,t in state.items():
            shape=torch.Size([]) if k=="step" else p.shape
            device=torch.device("cpu") if k=="step" else p.device
            if (type(t) is not torch.Tensor or t.requires_grad or t.layout!=torch.strided or
                t.dtype!=torch.float32 or t.shape!=shape or t.device!=device or
                t.storage_offset()!=0 or not t.is_contiguous() or
                t.untyped_storage().nbytes()!=t.numel()*t.element_size() or not bool(t.isfinite().all())):
                raise ValueError("Unsafe T2 AdamW state tensor")
            key=peft._storage_key(t)
            if key in stores:raise ValueError("T2 optimizer storage aliases frozen/side/state storage")
            stores.add(key)
            if k=="step":steps.add(t.item())
            elif k=="exp_avg_sq" and bool(t.lt(0).any()):raise ValueError("Negative AdamW second moment")
    if steps and (len(steps)!=1 or not 1<=next(iter(steps))<=100000 or next(iter(steps))%1):
        raise ValueError("Inconsistent T2 AdamW step counters")

def target_nll(mod,ptr,gate,successors,labels,project):
    # Same FP32 target-only mixture as N24 NLL, no auxiliary/anchor term.
    gen=project(mod).float().log_softmax(-1).gather(1,labels[:,None])
    mass=(ptr*(successors[None]==labels[:,None])).sum(-1,keepdim=True)
    tiny=torch.finfo(torch.float32).tiny
    copy=(gate.clamp_min(tiny).log()+mass.clamp_min(tiny).log()).masked_fill((gate==0)|(mass==0),-torch.inf)
    return -torch.logaddexp(gen+torch.log1p(-gate),copy).sum()

def backward_row(side,head,h,ids,response_start,labels,project,query_chunk=16,stop=None):
    """Assistant positions are precisely [response_start-1,...,len(ids)-1].

    IDs contain the observed prefix and teacher-forced answer tokens, excluding
    final token. Labels contain exactly the subsequent assistant tokens. Public
    callers must prevalidate the original packed row (optimize_row does so).
    Frozen h/network/head/project are required. No optimizer step here.
    """
    if getattr(head,"_nexus_banktiles_anchor",False):raise ValueError("BankTiles-trained/derived anchor cannot use Tempo side VJP")
    t=len(ids);first=response_start-1;count=t-first
    device=h.device
    if (not torch.is_grad_enabled() or torch.is_inference_mode_enabled() or
        type(side) is not TempoTrace or type(response_start) is not int or
        type(query_chunk) is not int or not 1<=query_chunk<=128 or
        not 0<=first<t<=min(MAX_MEMORY,head.cfg.context) or
        ids.dtype!=torch.long or ids.ndim!=1 or h.shape!=(t,side.cfg.width) or
        h.shape[1]!=head.cfg.width or h.requires_grad or h.dtype!=torch.float32 or
        ids.device!=device or ids.min()<0 or ids.max()>=head.cfg.vocab or
        labels.shape!=(count,) or labels.dtype!=torch.long or labels.device!=device or
        labels.min()<0 or labels.max()>=head.cfg.vocab or
        not torch.equal(labels[:-1],ids[first+1:]) or head.training or
        any(p.requires_grad or p.grad is not None for p in head.parameters()) or
        any(not p.requires_grad or p.dtype!=torch.float32 or p.device!=device for p in side.parameters())):
        raise ValueError("Invalid frozen T2 row/geometry/labels")
    side.validate_constants()
    shape=side.zero().shape;block=side.cfg.block
    spans=list(range(0,t,block))
    boundaries=[];selected=h.new_empty((count,*shape))
    # Forward: one detached scan, storing only block starts and assistant states.
    with torch.no_grad(),torch.autocast(device.type,enabled=False):
        check_stop(stop)
        bank=head.transitions(h,ids)
        write=head.eligible(ids)
        carry=side.zero()
        for lo in spans:
            check_stop(stop)
            hi=min(lo+block,t);p=max(first,lo)
            boundaries.append(carry)
            rows=side._scan_block(h[lo:hi],write[lo:hi],carry)
            if p<hi:selected[p-first:hi-first].copy_(rows[p-lo:])
            carry=rows[-1].clone()
        del rows,carry
    deriv=torch.empty_like(selected);loss_total=h.new_zeros(())
    # Local read/project loss; collect state cotangents and read-parameter grads.
    for offset in range(0,count,query_chunk):
        check_stop(stop)
        end=min(offset+query_chunk,count)
        p=torch.arange(first+offset,first+end,device=device)
        y=labels[offset:end]
        with torch.no_grad(),torch.autocast(device.type,enabled=False):
            mod,ptr,gate=head.rows_from_bank(h,ids,p,bank)
        with torch.autocast(device.type,enabled=False):
            proxy=selected[offset:end].detach().requires_grad_()
            loss=target_nll(mod+side.delta(h[p],proxy),ptr,gate,bank.successors,y,project)/count
        if not bool(loss.isfinite()):raise FloatingPointError("Nonfinite T2 target loss")
        with torch.autocast(device.type,enabled=False):loss.backward()
        if proxy.grad is None or not bool(proxy.grad.isfinite().all()):raise FloatingPointError("Invalid T2 trace cotangent")
        deriv[offset:end].copy_(proxy.grad)
        loss_total+=loss.detach()
        del loss,proxy,mod,ptr,gate
    del selected,bank
    # Reverse exact block VJP. The incoming adjoint of each ending carry is
    # added to that block's last row. All earlier reads get their own adjoints.
    # This neither truncates nor detaches the mathematical gradient over time.
    carry_grad=side.zero()
    for lo,initial in reversed(list(zip(spans,boundaries))):
        check_stop(stop)
        hi=min(lo+block,t);p=max(first,lo)
        with torch.autocast(device.type,enabled=False):
            z=initial.detach().requires_grad_()
            rows=side._scan_block(h[lo:hi],write[lo:hi],z)
        grad=torch.zeros_like(rows)
        if p<hi:grad[p-lo:].copy_(deriv[p-first:hi-first])
        grad[-1].add_(carry_grad)
        with torch.autocast(device.type,enabled=False):rows.backward(grad)
        if z.grad is None:raise RuntimeError("Missing recurrent carry VJP")
        carry_grad=z.grad.detach()
        del rows,grad,z
    check_stop(stop)
    return float(loss_total.item()),count

def optimize_row(net,head,side,opt,row,query_chunk=16,stop=None):
    _frozen(net,head)
    _guard_storage(net,head,side,opt)
    ids,start=validate_generated(list(row[0]),row[1])
    if len(ids)-1>head.cfg.context:raise ValueError("Row exceeds head context")
    device=next(side.parameters()).device
    opt.zero_grad(set_to_none=True)
    try:
        check_stop(stop)
        tokens=torch.tensor(ids,device=device,dtype=torch.long)
        with torch.no_grad(),torch.autocast(device.type,enabled=(device.type=="cuda"),dtype=torch.bfloat16):
            h=chunk_hidden(net,tokens[None,:-1],stop=lambda:check_stop(stop))[0].float().detach()
        loss,count=backward_row(side,head,h,tokens[:-1],start,tokens[start:],
                                lambda m:base.project(net,m),query_chunk,stop)
        for p in side.parameters():
            if p.grad is None or not bool(p.grad.isfinite().all()):
                raise FloatingPointError("Missing/nonfinite T2 weight gradient")
        torch.nn.utils.clip_grad_norm_(list(side.parameters()),1.,error_if_nonfinite=True)
        _frozen(net,head)
        _guard_storage(net,head,side,opt)
        check_stop(stop)
        with torch.autocast(device.type,enabled=False):opt.step()
        if any(not bool(p.isfinite().all()) for p in side.parameters()):
            raise FloatingPointError("Invalid updated T2 weights; do not save")
        return loss,count
    finally:
        opt.zero_grad(set_to_none=True)

"""Experimental, exact-real-arithmetic CPU tied-vocabulary reductions; first-order VJP only.

No mutation of inputs or sealed Nexus code. Peak vocab tensors are [Q,min(V,T)],
not [Q,V] when T<V. The frozen [V,D] weight is borrowed, not copied.
"""
import math
import torch
from torch.autograd.function import once_differentiable
import torch.nn.functional as F

def _ranges(n, t):
    for lo in range(0,n,t):
        yield lo,min(n,lo+t)

def _merge(m, s, logits):
    hi=torch.maximum(m,logits.amax(1))
    return hi,s*(m-hi).exp()+(logits-hi[:,None]).exp().sum(1)

class _Stripe(torch.autograd.Function):
    @staticmethod
    def forward(ctx,h,w,labels,ref,t,poll):
        # FP32+64 only; finite inputs/products expected as for regular softmax.
        n=h.size(0)
        m=h.new_full((n,),-math.inf); s=h.new_zeros(n); target=h.new_zeros(n)
        old=ref is not None
        mr=m.clone() if old else h.new_empty(0); sr=s.clone() if old else h.new_empty(0)
        for lo,hi in _ranges(w.size(0),t):
            if poll is not None:poll()
            z=F.linear(h,w[lo:hi]); m,s=_merge(m,s,z)
            ix=(labels-lo).clamp(0,hi-lo-1)
            target=torch.where((labels>=lo)&(labels<hi),z.gather(1,ix[:,None])[:,0],target)
            if old:
                mr,sr=_merge(mr,sr,F.linear(ref,w[lo:hi]))
        log_s=s.log(); log_sr=sr.log(); kl=h.new_zeros(n)
        if old:
            for lo,hi in _ranges(w.size(0),t):
                if poll is not None:poll()
                wt=w[lo:hi]
                lp=(F.linear(h,wt)-m[:,None])-log_s[:,None]
                lq=(F.linear(ref,wt)-mr[:,None])-log_sr[:,None]
                kl+=(lq.exp()*(lq-lp)).sum(1)
        ctx.save_for_backward(h,w,labels,ref,m,log_s,mr,log_sr)
        ctx.t=t;ctx.poll=poll;ctx.set_materialize_grads(False)
        return (target-m)-log_s,kl

    @staticmethod
    @once_differentiable
    def backward(ctx,grad_target,grad_kl):
        # Backward may be invoked from a different ambient autocast context.
        with torch.autocast('cpu',enabled=False):
            return _Stripe._vjp(ctx,grad_target,grad_kl)

    @staticmethod
    def _vjp(ctx,grad_target,grad_kl):
        h,w,y,ref,m,ls,mr,lr=ctx.saved_tensors
        gh=torch.zeros_like(h)
        # d log p_y / dz = onehot_y - p; d KL(q||p)/dz = p - q, q detached.
        for lo,hi in _ranges(w.size(0),ctx.t):
            if ctx.poll is not None:ctx.poll()
            wt=w[lo:hi]
            p=((F.linear(h,wt)-m[:,None])-ls[:,None]).exp()
            dz=torch.zeros_like(p)
            if grad_target is not None:
                dz-=grad_target[:,None]*p
                idx=(y-lo).clamp(0,hi-lo-1)
                dz.scatter_add_(1,idx[:,None],(grad_target*((y>=lo)&(y<hi)))[:,None])
            if ref is not None and grad_kl is not None:
                q=((F.linear(ref,wt)-mr[:,None])-lr[:,None]).exp()
                dz+=grad_kl[:,None]*(p-q)
            gh.addmm_(dz,wt)
        return gh,None,None,None,None,None

def target_stats(h,w,labels,ref=None,tile=512,*,poll=None):
    """Return one exact-label log-probability and optional detached-reference KL per row."""
    if type(tile) is not int or not 1<=tile<=4096:raise ValueError("tile must be 1..4096")
    if h.device.type!="cpu" or torch.is_autocast_enabled("cpu"):
        raise ValueError("experimental backend requires CPU without autocast")
    if h.ndim!=2 or w.ndim!=2 or h.shape[1]!=w.shape[1] or min(*h.shape,w.shape[0])<1:
        raise ValueError("bad projection geometry")
    if not w.is_contiguous() or w.requires_grad or w.dtype!=h.dtype or h.dtype not in (torch.float32,torch.float64) or w.device!=h.device:
        raise ValueError("expected contiguous frozen floating tied weight")
    if labels.device!=h.device or labels.shape!=(len(h),) or labels.dtype!=torch.long or labels.min()<0 or labels.max()>=len(w):
        raise ValueError("bad target labels")
    if ref is not None and (ref.shape!=h.shape or ref.device!=h.device or ref.dtype!=h.dtype):
        raise ValueError("bad anchor rows")
    if poll is not None and not callable(poll):raise ValueError('poll must be callable')
    return _Stripe.apply(h,w,labels,None if ref is None else ref.detach(),tile,poll)

class _HeadView:
    """One-call view, does not mutate module, state_dict, parameters, or project."""
    def __init__(self,head,weight,tile,poll):
        self._head=head; self._weight=weight; self._tile=tile; self._poll=poll
    def __getattr__(self,key):
        return getattr(self._head,key)
    def loss_projected(self,all_hidden,ids,positions,labels,bank,project,anchor=.08):
        h,ptr,gate=self._head.rows_from_bank(all_hidden,ids,positions,bank)
        gen,kl=target_stats(h,self._weight,labels,all_hidden.index_select(0,positions) if anchor else None,self._tile,poll=self._poll)
        # Same clamp/zero handling, pointer and gate graph as N24.
        copied=(ptr*(bank.successors[None,:]==labels[:,None])).sum(-1,keepdim=True)
        tiny=torch.finfo(torch.float32).tiny
        log_copy=(gate.clamp_min(tiny).log()+copied.clamp_min(tiny).log()).masked_fill((gate==0)|(copied==0),-torch.inf)
        loss=-torch.logaddexp(gen[:,None]+torch.log1p(-gate),log_copy).sum()
        return loss+anchor*kl.sum() if anchor else loss

def optimize_step_stripe(base,head,optimizer,rows,device,execution=None,stop=None,*,tile=512,**kwargs):
    """Use actual N24 training engine with only per-target NLL/local anchor replaced.

    Default N24 path stays unchanged. Deliberately rejects unsupported profiles.
    This API is research-only; it does not invent a checkpoint/backend identity.
    """
    from nexus import engine
    from nexus.base import MoteGPT
    from nexus.head import NexusHead
    if device!="cpu" or type(head) is not NexusHead or getattr(base.head,"__func__",None) is not MoteGPT.head:
        raise ValueError("expected N24 CPU NexusHead and plain tied Pilot20 projection")
    w=base.base.embed.weight
    if w.dtype!=torch.float32 or w.device.type!="cpu" or w.requires_grad or w.shape!=(head.cfg.vocab,head.cfg.width):
        raise ValueError("expected frozen matching FP32 CPU vocabulary")
    if execution is not None and (execution.head_precision!="fp32" or any(getattr(execution,k,0) for k in ("teacher_weight","status_weight","counterfactual_weight","depth_weight","retrieval_weight"))):
        raise ValueError("v1 supports baseline NLL + local anchor only")
    if type(tile) is not int or not 1<=tile<=4096 or torch.is_autocast_enabled("cpu"):
        raise ValueError("bad stripe setup")
    poll=(lambda:engine.check_stop(stop)) if stop is not None else None
    return engine.optimize_step(base,_HeadView(head,w,tile,poll),optimizer,rows,device,execution,stop,**kwargs)

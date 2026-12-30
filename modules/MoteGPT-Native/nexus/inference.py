"""Opt-in compact autoregressive cache path for Nexus, not legacy V2.5.

Prefill uses the existing reviewed Request25. For the single observed query,
all valid cached keys are visible: paired physical K/V order is permutation
invariant. Avoid repeated KV heads and concatenated wrapped ring tensors.
"""
import math
import torch
from model import rms_norm,apply_rope
from v25.architecture import Request25
from . import peft,tied_w8,portable


class RequestGuard:
    """Detect mutable profile/tensor changes between request operations.

    CPU metadata/version checks only; no tensor copies, hashes or device
    synchronization. User-facing request must not be concurrently trained,
    merged or reconfigured; changes between yields fail closed.
    """
    def __init__(self,model,head):
        self.model=model;self.head=head
        self._verify_eval()
        tied_w8.validate_request(model,head)
        portable.validate_request(model,head)
        self.stamp=self._stamp()

    def _verify_eval(self):
        peft.ensure_inference(self.model)
        if self.head is not None and self.head.training:
            raise ValueError("Nexus head must remain eval during chat")

    @staticmethod
    def _tensor_stamp(module):
        if module is None:return ()
        items=[]
        for kind,named in (("parameter",module.named_parameters()),("buffer",module.named_buffers())):
            for name,tensor in named:
                try:version=tensor._version
                except RuntimeError:
                    # Inference-created tensors have no mutation counters.
                    # Identity/device still checked; callers must keep immutable.
                    version=None
                items.append((kind,name,id(tensor),tensor.data_ptr(),version,tensor.device,tensor.dtype,tuple(tensor.shape),tensor.requires_grad))
        return tuple(items)

    def _stamp(self):
        m=self.model;head=self.head
        cfg=getattr(m.base,"cfg",None)
        conf=tuple(sorted(vars(cfg).items())) if cfg is not None and hasattr(cfg,"__dict__") else None
        profile=tuple(getattr(m,key,None) for key in ("window","memory","moe","fp8","_nexus_peft","_nexus_quant_id","_nexus_residual_id","_nexus_revision","_nexus_merged"))
        head_profile=None if head is None else (head.cfg,head.copy_policy,head.refine_limit,head.refine_steps,head.reader_policy)
        return profile,tied_w8.request_profile(m),portable.request_profile(m),id(getattr(m,"extended",None)),conf,head_profile,self._tensor_stamp(m),self._tensor_stamp(head)

    def verify(self):
        self._verify_eval()
        if self._stamp()!=self.stamp:
            raise ValueError("Model, adapter or inference profile changed during request; restart chat generation")


def physical_span(slot,lo,hi):
    """Return original storage/view and optional mask in physical order.

    Wrapped span can be represented by a mask on the full preallocated ring
    (which is fully initialized by this point). No K/V concatenation.
    """
    if not max(0,slot.end-slot.capacity)<=lo<hi<=slot.end:
        raise ValueError("Cache span evicted or unmaterialized")
    if not slot.ring:
        return slot.k[:,:,lo:hi],slot.v[:,:,lo:hi],None
    p=lo%slot.capacity;n=hi-lo;s=min(n,slot.capacity-p)
    if n==s:
        return slot.k[:,:,p:p+s],slot.v[:,:,p:p+s],None
    if n==slot.capacity:
        return slot.k,slot.v,None
    where=torch.arange(slot.capacity,device=slot.k.device)
    valid=(where>=p)|(where<n-s)
    return slot.k,slot.v,valid


def grouped_single(q,k,v,mask=None):
    """FP32 score/reduction on a one-token query, without repeating K/V.

    Mathematically the same visible-position attention; different kernels and
    reduction order may round differently. Explicit opt-in only.
    """
    if q.ndim!=4 or k.ndim!=4 or k.shape!=v.shape or q.size(2)!=1 or q.size(0)!=k.size(0) or q.size(-1)!=k.size(-1) or not k.size(2) or not k.size(1) or q.size(1)%k.size(1)!=0:
        raise ValueError("Unsupported grouped one-token geometry")
    if q.device!=k.device or k.device!=v.device or (mask is not None and (mask.dtype!=torch.bool or mask.shape!=(k.size(2),) or mask.device!=q.device)):
        raise ValueError("Invalid grouped cache device/mask")
    b,h,_,d=q.shape;kv=k.size(1)
    dtype=torch.get_autocast_dtype(q.device.type) if torch.is_autocast_enabled(q.device.type) else q.dtype
    with torch.autocast(q.device.type,enabled=False):
        # SDPA under AMP rounds operands to its compute dtype before
        # attention; preserve that semantic boundary, accumulate FP32.
        qg=q.to(dtype).float().reshape(b,kv,h//kv,d)
        key=k.to(dtype).float()
        value=v.to(dtype).float()
        scores=torch.matmul(qg,key.transpose(-1,-2))/math.sqrt(d)
        if mask is not None:
            valid=mask[None,None,None,:]
            scores=scores.masked_fill(~valid,-torch.inf)
            scores=torch.where(mask.any(),scores,torch.zeros_like(scores))
            weights=scores.softmax(-1)*valid.float()
            # Zero invalid physical V positions, not just their weights:
            # even a stale NaN must never enter 0 * NaN in the reduction.
            value=value.masked_fill(~mask[None,None,:,None],0.)
        else:
            weights=scores.softmax(-1)
        return torch.matmul(weights,value).reshape(b,h,1,d).to(dtype)


class CompactRequest(Request25):
    """Nexus experimental low-allocation single-token continuation."""
    def layer(self,index,repeat,x,x0,c,s):
        if not self.position:
            return super().layer(index,repeat,x,x0,c,s)
        block=self.model.base.blocks[index]
        a=block.attn;cfg=a.cfg
        if x.size(1)!=1:raise ValueError("Compact cache continuation requires one token")
        x=x*block.lam_resid+x0*block.lam_x0
        z=rms_norm(x,self.model.base._eps)
        stop=self.position+1
        def proj(weight,heads):
            return weight(z).view(1,1,heads,cfg.head_dim).transpose(1,2)
        q=apply_rope(rms_norm(proj(a.q_proj,cfg.n_head),cfg.eps),c,s)
        k=apply_rope(rms_norm(proj(a.k_proj,cfg.n_kv_head),cfg.eps),c,s)
        v=proj(a.v_proj,cfg.n_kv_head)
        slot=self.slots[(repeat,index)]
        slot.write(self.position,k,v)
        w=self.model.window
        local=bool(w and stop>w and index%4!=3 and index!=13)
        lo=max(0,(self.position//w-1)*w) if local else 0
        kk,vv,mask=physical_span(slot,lo,stop)
        y=grouped_single(q,kk,vv,mask)
        x=x+a.o_proj(y.transpose(1,2).reshape(1,1,cfg.d_model))
        return x+block.mlp(rms_norm(x,self.model.base._eps))

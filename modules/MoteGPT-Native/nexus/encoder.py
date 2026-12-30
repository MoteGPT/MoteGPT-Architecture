"""Nexus-only frozen encoder with native grouped SDPA and paired causal windows.
Reference Pilot20 modules and weights remain untouched.
"""
import math
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.nn.attention.bias import causal_lower_right
from model import apply_rope,rms_norm


def grouped(q,k,v,*,causal=False,lower_right=False):
    # Let the installed PyTorch choose the supported SDPA backend. The explicit
    # fallback is only for missing GQA/lower-right support, never for CUDA OOM.
    assert not (causal and lower_right)
    # CausalBias validates arguments before the regular autocast dispatcher in
    # installed torch 2.11. Apply the same narrowing explicitly after FP32 RoPE.
    if q.is_cuda and torch.is_autocast_enabled("cuda"):
        dtype=torch.get_autocast_dtype("cuda")
        q,k,v=q.to(dtype),k.to(dtype),v.to(dtype)
    bias=causal_lower_right(q.size(-2),k.size(-2)) if lower_right else None
    try:
        return F.scaled_dot_product_attention(q,k,v,attn_mask=bias,is_causal=causal,enable_gqa=True)
    except torch.cuda.OutOfMemoryError:
        raise
    except (NotImplementedError,RuntimeError) as exc:
        msg=str(exc).lower()
        if not isinstance(exc,NotImplementedError) and not any(s in msg for s in (
                "no available kernel","no viable backend","not implemented","not supported","support for gqa","does not support")):
            raise
        rep=q.size(1)//k.size(1)
        if lower_right:
            l,s=q.size(-2),k.size(-2)
            bias=torch.arange(s,device=q.device)[None,:]<=torch.arange(s-l,s,device=q.device)[:,None]
        return F.scaled_dot_product_attention(q,k.repeat_interleave(rep,1),v.repeat_interleave(rep,1),
                                               attn_mask=bias,is_causal=causal)


def paired(q,k,v,window):
    """Previous window + causal current window, exactly matching Pilot20."""
    B,H,T,D=q.shape
    if T<=window:
        return grouped(q,k,v,causal=True)
    n=math.ceil(T/window)
    def blocks(x):
        return F.pad(x,(0,0,0,n*window-T)).reshape(B,x.size(1),n,window,D).transpose(1,2)
    qb,kb,vb=blocks(q),blocks(k),blocks(v)
    tail_q=qb[:,1:].reshape(B*(n-1),H,window,D)
    def join(x):
        return torch.cat((x[:,:-1],x[:,1:]),-2).reshape(B*(n-1),x.size(2),2*window,D)
    first=grouped(q[:,:,:window],k[:,:,:window],v[:,:,:window],causal=True)
    tail=grouped(tail_q,join(kb),join(vb),lower_right=True)
    tail=tail.reshape(B,n-1,H,window,D).transpose(1,2).reshape(B,H,(n-1)*window,D)
    return torch.cat((first,tail),2)[:,:,:T]


def attention(a,z,c,s,window):
    B,T,D=z.shape
    def proj(layer,heads):
        return layer(z).view(B,T,heads,a.head_dim).transpose(1,2)
    q=apply_rope(rms_norm(proj(a.q_proj,a.n_head),a.cfg.eps),c,s)
    k=apply_rope(rms_norm(proj(a.k_proj,a.n_kv_head),a.cfg.eps),c,s)
    v=proj(a.v_proj,a.n_kv_head)
    y=paired(q,k,v,window) if window and T>window else grouped(q,k,v,causal=True)
    return a.o_proj(y.transpose(1,2).reshape(B,T,D))


def dense_experts(model,x):
    if not model.moe:
        return x
    # Frozen, very small experts; fixed shapes eliminate dynamic torch.where
    # host synchronization and variable-size index_add kernels.
    f=rms_norm(x,model.base._eps).flatten(0,1)
    score,which=model.route(f).float().softmax(-1).topk(2,-1)
    weights=f.new_zeros((len(f),len(model.experts)),dtype=torch.float32)
    weights.scatter_(1,which,score/score.sum(-1,keepdim=True))
    delta=torch.zeros_like(f)
    for i,e in enumerate(model.experts):
        delta=delta+(e(f).float()*weights[:,i:i+1]).to(f.dtype)
    return x+delta.reshape_as(x)


def forward(model,ids,passes=2,*,checkpoint_layers=False,use_grouped=True):
    from . import tied_w8,peft
    tied_w8.require_original(model)
    if torch.is_grad_enabled() or checkpoint_layers:peft.require_training_source(model)
    peft.require_complete(model)
    peft.require_rank_profile(model)
    if model.training or model.fp8 or model.extended is not None or len(model.base.blocks)!=14:
        raise ValueError("Unsupported frozen grouped encoder")
    if ids.ndim!=2 or ids.dtype!=torch.long or not 1<=ids.size(1)<=2048:
        raise ValueError("Unsupported prefix geometry")
    # Callers validate tokens at the data boundary; no per-layer CPU/GPU sync.
    b=model.base
    T=ids.size(1)
    z=b.embed(ids)
    x0=rms_norm(z+F.pad(z[:,:-1],(0,0,1,0))*b.smear,b._eps)
    if model.memory:
        h=ids
        key=h*1000003+F.pad(h[:,:-1],(1,0))*9176+F.pad(h,(2,0))[:,:T]
        x0=x0+model.read(model.mem(key%model.mem.num_embeddings))
    c,s=b.cos[:T],b.sin[:T]
    def actual(i,x,root):
        block=b.blocks[i]
        win=model.window if i%4!=3 and i!=13 else 0
        if not use_grouped and not (win and T>win):
            return block(x,root,c,s)
        x=x*block.lam_resid+root*block.lam_x0
        if use_grouped:
            y=attention(block.attn,rms_norm(x,b._eps),c,s,win)
        else:
            from architecture import local_attention
            y=local_attention(block.attn,rms_norm(x,b._eps),c,s,win)
        x=x+y
        return x+block.mlp(rms_norm(x,b._eps))
    def layer(i,x):
        if checkpoint_layers:
            # Works even when x0 is frozen: non-reentrant checkpoint tracks
            # parameters inside the function and preserves adapter dropout RNG.
            return checkpoint(lambda z,root:actual(i,z,root),x,x0,use_reentrant=False,preserve_rng_state=True)
        return actual(i,x,x0)
    x=x0
    for i in range(11):
        x=layer(i,x)
    for _ in range(1,passes):
        gate=.25*torch.tanh(model.gate(rms_norm(x,b._eps)))
        before=x
        for i in range(3,11):
            x=layer(i,x)
        x=before+(x-before)*gate
    x=dense_experts(model,x) if use_grouped else model._experts(x,None)[0]
    for i in range(11,14):
        x=layer(i,x)
    return rms_norm(x,b._eps),None

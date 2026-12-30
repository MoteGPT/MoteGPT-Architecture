"""MoteV3 development decoder. Research weights are independent of V2.

The D and E controls use the archive reference. F adds trainable causal input
mixing and per-layer input residuals. Same initial decoder seed, no extra RNG.
"""
from dataclasses import dataclass
import torch
from torch import nn
import torch.nn.functional as F
from .research.candidate_v3 import Config, MoteV3Research

def desktop_config(period=4):
    return Config(vocab=30003,d=640,layers=16,q=10,kv=2,f=2304,
                  window=512,global_every=period,max_positions=65536)

@dataclass(frozen=True)
class Cache:
    seen:int
    layers:tuple
    previous:torch.Tensor

class MoteV3(MoteV3Research):
    def __init__(self,cfg=None):
        super().__init__(cfg or desktop_config())
        self.mix=nn.Parameter(torch.zeros(self.c.d))
        self.input_resid=nn.Parameter(torch.zeros(self.c.layers))

    def forward(self,ids,state=None,use_cache=False,*,last_only=False,targets=None,chunk=256):
        if ids.ndim!=2 or ids.shape[0]<1 or ids.shape[1]<1 or ids.dtype not in (torch.int64,torch.int32):
            raise ValueError('Expected nonempty [batch, length] integer tokens')
        if use_cache and (self.training or torch.is_grad_enabled()):
            raise ValueError('Cache only supports inference')
        if state is not None and (not use_cache or not isinstance(state,Cache)):
            raise ValueError('Wrong cache type or use_cache=False')
        c=self.c
        if targets is not None:
            if (use_cache or last_only or targets.shape!=ids.shape or targets.dtype!=torch.long
                    or targets.device!=ids.device or type(chunk)!=int or chunk<1):
                raise ValueError('Expected aligned next-token targets, masked with -100')
        seen=0 if state is None else state.seen
        b,t=ids.shape
        if seen<0 or seen+t>c.max_positions:raise ValueError('Context budget')
        # Bound attention and output memory. Each subblock has at most
        # 512 queries, even at the 64K position. Never feed an unbounded square mask.
        if t>2048 and not use_cache:raise ValueError('Use chunked inference beyond 2048')
        if t>512 and use_cache:
            if not last_only and t>2048:raise ValueError('Full logits too large. Request last_only or stream small blocks')
            outputs=[]
            for piece in ids.split(512,dim=1):
                y,state=self(piece,state,use_cache=True,last_only=last_only)
                if not last_only:outputs.append(y)
            return (y if last_only else torch.cat(outputs,1)),state
        if state is not None:
            if (state.previous.shape!=(b,1) or state.previous.device!=ids.device or
                len(state.layers)!=c.layers or seen<1):
                raise ValueError('Cache does not match request')
        z=self.embed(ids)
        prev=(self.embed(state.previous) if state is not None else torch.zeros_like(z[:,:1]))
        x0=z+self.mix*torch.cat((prev,z[:,:-1]),1)
        x=x0
        pos=torch.arange(seen,seen+t,device=ids.device)
        banks=[]
        for i,block in enumerate(self.layers):
            kv=None if state is None else state.layers[i]
            if state is not None:
                n=seen if c.is_global(i) else min(seen,c.window)
                if len(kv)!=2 or any(u.shape!=(b,c.kv,n,c.head) or u.device!=ids.device for u in kv):
                    raise ValueError('Bad cache geometry')
            x,updated=block(x+self.input_resid[i]*x0,pos,kv,use_cache)
            if use_cache:banks.append(updated)
        if targets is not None:
            # Only supervised positions need a vocabulary projection. Recompute
            # dense chunks during backward instead of retaining all logits.
            from torch.utils.checkpoint import checkpoint
            active=targets.ne(-100)
            labels=targets[active]
            if not labels.numel():raise ValueError('No supervised targets')
            h=self.n(x[active])
            def ce(features,y):
                return F.cross_entropy(F.linear(features,self.embed.weight).float(),y,reduction='sum')
            total=h.new_zeros((),dtype=torch.float32)
            for features,y in zip(h.split(chunk),labels.split(chunk)):
                if torch.is_grad_enabled() and len(labels)>chunk:
                    total=total+checkpoint(ce,features,y,use_reentrant=False,preserve_rng_state=False)
                else:total=total+ce(features,y)
            return total/labels.numel()
        logits=F.linear(self.n(x[:,-1:] if last_only else x),self.embed.weight)
        cache=Cache(seen+t,tuple(banks),ids[:,-1:].clone()) if use_cache else None
        return logits,cache

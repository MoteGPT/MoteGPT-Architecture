"""Bounded single-request inference for V3/F. No V2 weights or external index."""
import torch
import torch.nn.functional as F
from .research.candidate_v3 import rotate
from .stream import attention


class StaticDecoder:
    """Append global K/V in place. Local layers retain one sliding window."""
    def __init__(self,model,capacity):
        if model.training or type(capacity)!=int or not 1<=capacity<=model.c.max_positions:
            raise ValueError("Invalid decoder capacity or mode")
        self.m=model
        self.capacity=capacity
        self.cache={}
        self.seen=0
        self.previous=None

    @property
    def kv_bytes(self):
        return sum(t.numel()*t.element_size() for kv in self.cache.values() for t in kv)

    def _layer(self,i,block,x,pos):
        c=self.m.c
        n=x.size(1)
        y=block.n1(x)
        def heads(linear,h):
            return linear(y).view(1,n,h,c.head).transpose(1,2)
        q=rotate(heads(block.q,c.q),pos,c.rope_base)
        k=rotate(heads(block.k,c.kv),pos,c.rope_base)
        v=heads(block.v,c.kv)
        if i not in self.cache:
            limit=self.capacity if block.global_attn else min(c.window,self.capacity)
            self.cache[i]=tuple(u.new_empty((1,c.kv,limit,c.head)) for u in (k,v))
        keys,values=self.cache[i]
        if keys.dtype!=k.dtype or values.dtype!=v.dtype:
            raise ValueError('Precision changed inside request')
        end=self.seen+n
        if block.global_attn or end<=c.window:
            keys[:,:,self.seen:end].copy_(k)
            values[:,:,self.seen:end].copy_(v)
            a=attention(q,keys[:,:,:end],values[:,:,:end])
        else:
            keep=min(self.seen,c.window-1)
            offset=min(self.seen,c.window)-keep
            kk=torch.cat((keys[:,:,offset:offset+keep],k),2)
            vv=torch.cat((values[:,:,offset:offset+keep],v),2)
            # A query may see its own token and at most window-1 predecessors.
            delta=torch.arange(n,device=x.device)[:,None]+keep-torch.arange(keep+n,device=x.device)
            valid=(delta>=0)&(delta<c.window)
            groups=c.q//c.kv
            rows=q.reshape(c.kv,groups,n,c.head).transpose(0,1)
            a=F.scaled_dot_product_attention(rows,kk.expand(groups,-1,-1,-1),
                vv.expand(groups,-1,-1,-1),attn_mask=valid)
            a=a.transpose(0,1).reshape_as(q)
            keys.copy_(kk[:,:,-c.window:])
            values.copy_(vv[:,:,-c.window:])
        x=x+block.o(a.transpose(1,2).reshape_as(x))
        z,u=block.gate_up(block.n2(x)).chunk(2,-1)
        return x+block.down(F.silu(z)*u)

    @torch.inference_mode()
    def feed(self,ids):
        m=self.m
        if (m.training or ids.ndim!=2 or ids.size(0)!=1 or ids.dtype!=torch.long
                or ids.device!=m.embed.weight.device or not ids.numel()
                or self.seen+ids.size(1)>self.capacity):
            raise ValueError("Invalid request or exhausted context")
        if bool(((ids<0)|(ids>=m.c.vocab)).any()):raise ValueError('Invalid token')
        for part in ids.split(256,dim=1):
            z=m.embed(part)
            prev=m.embed(self.previous) if self.previous is not None else torch.zeros_like(z[:,:1])
            x=x0=z+m.mix*torch.cat((prev,z[:,:-1]),1)
            pos=torch.arange(self.seen,self.seen+part.size(1),device=ids.device)
            for i,block in enumerate(m.layers):
                x=self._layer(i,block,x+m.input_resid[i]*x0,pos)
            self.previous=part[:,-1:].clone()
            self.seen+=part.size(1)
        return F.linear(m.n(x[:,-1:]),m.embed.weight)

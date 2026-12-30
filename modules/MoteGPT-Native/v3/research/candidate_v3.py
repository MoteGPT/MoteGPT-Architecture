"""Research-only, untrained MoteV3 decoder reference. NOT a V2 checkpoint loader.
CPU reference repeats grouped keys for SDPA; it is a correctness specification, not a fast GPU kernel.
"""
from __future__ import annotations
import argparse
from dataclasses import dataclass
import json
import torch
import torch.nn as nn
import torch.nn.functional as F

@dataclass(frozen=True)
class Config:
    vocab:int=24000
    d:int=512
    layers:int=24
    q:int=8
    kv:int=2
    f:int=2048
    window:int=512
    global_every:int=4 # 1 = all global
    max_positions:int=8192
    rope_base:float=10000.0
    def __post_init__(self):
        if min(self.vocab,self.d,self.layers,self.q,self.kv,self.f,self.window,self.global_every,self.max_positions)<1:
            raise ValueError('sizes must be positive')
        if self.d%self.q or self.q%self.kv or (self.d//self.q)%2:
            raise ValueError('incompatible GQA or RoPE dimensions')
        if self.window>self.max_positions: raise ValueError('window exceeds budget')
    @property
    def head(self):return self.d//self.q
    def is_global(self,i):return (i+1)%self.global_every==0
    def parameters_formula(self):
        return self.vocab*self.d+self.layers*(2*self.d*self.d+2*self.d*self.kv*self.head+3*self.d*self.f+2*self.d)+self.d
    def kv_planned_bytes(self,t,batch=1,element_bytes=2):
        if not 0<=t<=self.max_positions:raise ValueError('position budget')
        cap=sum(t if self.is_global(i) else min(t,self.window) for i in range(self.layers))
        return 2*batch*self.kv*self.head*element_bytes*cap

def rotate(x, pos, base):
    q=x.shape[-1]//2
    theta=(base**(-torch.arange(q,device=x.device,dtype=torch.float32)/q))
    z=pos.to(torch.float32)[:,None]*theta[None,:]
    cos=z.cos().to(x.dtype)[None,None,:,:]; sin=z.sin().to(x.dtype)[None,None,:,:]
    a,b=x.chunk(2,-1)
    return torch.cat((a*cos-b*sin,a*sin+b*cos),dim=-1)

@dataclass(frozen=True)
class State:
    seen:int
    layers:tuple[tuple[torch.Tensor,torch.Tensor], ...]

class Block(nn.Module):
    def __init__(self,cfg,i):
        super().__init__(); self.c=cfg
        self.global_attn=cfg.is_global(i)
        self.n1=nn.RMSNorm(cfg.d,eps=1e-5);self.n2=nn.RMSNorm(cfg.d,eps=1e-5)
        self.q=nn.Linear(cfg.d,cfg.d,bias=False)
        self.k=nn.Linear(cfg.d,cfg.kv*cfg.head,bias=False)
        self.v=nn.Linear(cfg.d,cfg.kv*cfg.head,bias=False)
        self.o=nn.Linear(cfg.d,cfg.d,bias=False)
        self.gate_up=nn.Linear(cfg.d,2*cfg.f,bias=False);self.down=nn.Linear(cfg.f,cfg.d,bias=False)
    def forward(self,x,pos,cache,emit):
        c=self.c; b,t,d=x.shape; y=self.n1(x)
        def pack(u,h):return u.reshape(b,t,h,c.head).transpose(1,2)
        q=rotate(pack(self.q(y),c.q),pos,c.rope_base)
        k=rotate(pack(self.k(y),c.kv),pos,c.rope_base)
        v=pack(self.v(y),c.kv)
        if cache is not None:
            k=torch.cat((cache[0],k),dim=-2);v=torch.cat((cache[1],v),dim=-2)
        kpos=pos[-1]-(k.shape[-2]-1)+torch.arange(k.shape[-2],device=x.device)
        delta=pos[:,None]-kpos[None,:]
        allowed=delta>=0
        if not self.global_attn:allowed=allowed&(delta<c.window)
        g=c.q//c.kv
        a=F.scaled_dot_product_attention(q,k.repeat_interleave(g,1),v.repeat_interleave(g,1),attn_mask=allowed)
        x=x+self.o(a.transpose(1,2).reshape(b,t,d))
        z,u=self.gate_up(self.n2(x)).chunk(2,dim=-1);x=x+self.down(F.silu(z)*u)
        if not emit:return x,None
        if not self.global_attn and k.shape[-2]>c.window:
            # Own the compact backing storage; never retain a view into oversized prefill tensors.
            k=k[:,:,-c.window:,:].clone(memory_format=torch.contiguous_format)
            v=v[:,:,-c.window:,:].clone(memory_format=torch.contiguous_format)
        return x,(k,v)

class MoteV3Research(nn.Module):
    def __init__(self,cfg):
        super().__init__();self.c=cfg
        self.embed=nn.Embedding(cfg.vocab,cfg.d)
        self.layers=nn.ModuleList([Block(cfg,i) for i in range(cfg.layers)])
        self.n=nn.RMSNorm(cfg.d,eps=1e-5)
        for module in self.modules():
            if isinstance(module,(nn.Linear,nn.Embedding)): nn.init.normal_(module.weight,std=.02)
        for blk in self.layers:
            nn.init.normal_(blk.o.weight,std=.02/(2*cfg.layers)**.5)
            nn.init.normal_(blk.down.weight,std=.02/(2*cfg.layers)**.5)
    def forward(self,ids,state=None,use_cache=False):
        if ids.ndim!=2 or ids.shape[1]<1 or ids.shape[0]<1 or ids.dtype not in (torch.int64,torch.int32):
            raise ValueError('expected nonempty integer [batch,tokens]')
        if state is not None and not use_cache:raise ValueError('state requires use_cache')
        if use_cache and (self.training or torch.is_grad_enabled()):raise ValueError('cache requires inference mode')
        b,t=ids.shape; seen=0 if state is None else state.seen
        if seen<0 or seen+t>self.c.max_positions:raise ValueError('context budget exceeded')
        pos=torch.arange(seen,seen+t,device=ids.device)
        x=self.embed(ids); out=[]
        for i,blk in enumerate(self.layers):
            kv=None if state is None else state.layers[i]
            if kv is not None:
                expected=seen if self.c.is_global(i) else min(seen,self.c.window)
                if any(tuple(z.shape)!=(b,self.c.kv,expected,self.c.head) or z.device!=ids.device for z in kv):
                    raise ValueError('state geometry/device does not match')
            x,updated=blk(x,pos,kv,use_cache)
            if use_cache:out.append(updated)
        logits=F.linear(self.n(x),self.embed.weight)
        return logits,State(seen+t,tuple(out)) if use_cache else None
def verify():
    torch.set_num_threads(2);torch.manual_seed(731)
    c=Config(vocab=96,d=64,layers=6,q=4,kv=2,f=136,window=17,global_every=3,max_positions=128)
    m=MoteV3Research(c).eval()
    t=torch.randint(0,c.vocab,(2,105))
    with torch.inference_mode():
        direct,_=m(t); cache=None; chunks=[]
        for lo,hi in zip([0,9,28,30,64,95],[9,28,30,64,95,105]):
            p,cache=m(t[:,lo:hi],state=cache,use_cache=True);chunks.append(p)
        z=torch.cat(chunks,dim=1)
        torch.testing.assert_close(direct,z,atol=3e-6,rtol=3e-5)
        t2=t.clone();t2[:,50:]=(t2[:,50:]+1)%c.vocab
        changed,_=m(t2)
        torch.testing.assert_close(direct[:,:50],changed[:,:50],atol=3e-6,rtol=3e-5)
        alternate,_=m(t2[:,:20],use_cache=True)
        reset,_=m(t[:,:20],use_cache=True)
        torch.testing.assert_close(direct[:,:20],reset,atol=3e-6,rtol=3e-5)
        try:
            m(t,state=cache,use_cache=True)
        except ValueError as e: assert 'budget' in str(e)
        else: raise AssertionError('context limit ignored')
        owned=sum(x.untyped_storage().nbytes() for pair in cache.layers for x in pair)
        assert owned==c.kv_planned_bytes(t.shape[1],batch=2,element_bytes=4),(owned,c.kv_planned_bytes(105,2,4))
    big=Config()
    short=Config(d=640,layers=16,q=10,kv=2,f=2368,global_every=1)
    with torch.device('meta'):
        p=sum(x.numel() for x in MoteV3Research(big).parameters())
        q=sum(x.numel() for x in MoteV3Research(short).parameters())
    assert p==big.parameters_formula() and q==short.parameters_formula()
    return {'mini_max_abs_chunk_error':float((direct-z).abs().max()),'causal_prefix':True,'reset_isolation':True,'bounded':True,
      'mini_live_storage_bytes':owned,'candidate_params':p,'candidate_shallow_params':q,
      'kv_model_mib_bf16':{str(n):{'hybrid':big.kv_planned_bytes(n)/2**20,'all_global':Config(global_every=1).kv_planned_bytes(n)/2**20}
        for n in [512,2048,4096,8192]},'note':'Untrained reference; numerical checks used the small config, full-size parameter counts checked on meta device.'}
if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--out',required=True)
    a=cli.parse_args();r=verify()
    with open(a.out,'w',encoding='utf8') as f:json.dump(r,f,indent=2)
    print(r)

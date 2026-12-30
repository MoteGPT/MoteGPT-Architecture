"""MoteGPT V2.5: bounded request-local inference over reviewed V2 weights."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Sequence
import torch
import torch.nn.functional as F

from checkpoint_contract import DELTA_PATH, DELTA_SHA, checked_load, validate_tensors
from model import apply_rope, rms_norm
from v2.architecture import D, MoteGPT, TOKEN, load_base
from v2.incremental import RequestKV as V2KV

MAX_CONTEXT=2048
STOP=frozenset({7376,30001})
FRAME=frozenset({7374,7375,7376,30000,30001,30002})


def prompt(question: str, context: str="") -> list[int]:
    if (type(question) is not str or type(context) is not str or not 1<=len(question.strip())<=16000
            or len(context)>24000):
        raise ValueError("Некорректная длина вопроса или контекста")
    def text_ids(value):
        ids=TOKEN.encode(value).ids
        if any(i in FRAME for i in ids):
            raise ValueError("Недопустимый служебный токен во входном тексте")
        return ids
    ctx=text_ids(context) if context else []
    return [30000]+([30002]+ctx+[7376] if ctx else [])+[7375]+text_ids(question)+[7376,7374]


def load_reviewed(device=None) -> MoteGPT:
    base=load_base(device)
    m=MoteGPT(base)
    delta=checked_load(DELTA_PATH,root=D,sha256=DELTA_SHA,max_bytes=64*1024**2)
    expected={k:v for k,v in m.state_dict().items() if not k.startswith("base.")}
    validate_tensors(delta,expected,validate_values=False)
    diff=m.load_state_dict(delta,strict=False)
    if diff.unexpected_keys or set(diff.missing_keys)!={k for k in m.state_dict() if k.startswith("base.")}:
        raise RuntimeError("Delta load is not exact")
    m.eval()
    if base.embed.weight.is_cuda:m.mem.to(base.embed.weight.device)
    return m


@dataclass(frozen=True)
class Profile:
    native_gqa: bool=True
    banked_moe: bool=True

    @classmethod
    def portable(cls):
        return cls(native_gqa=False,banked_moe=False)


class Slot:
    """Absolute-position writes, with a two-window ring on local layers."""
    def __init__(self,key_proto,value_proto,capacity,ring,key_dtype=None):
        shape=(*key_proto.shape[:2],capacity,key_proto.shape[-1])
        self.k=key_proto.new_empty(shape,dtype=key_dtype or key_proto.dtype)
        self.v=value_proto.new_empty(shape)
        self.capacity=capacity;self.ring=ring;self.end=0

    def write(self,offset,k,v):
        if offset!=self.end or k.shape!=v.shape:
            raise ValueError("Non-consecutive cache write")
        n=k.size(2);self.end=offset+n
        if not self.ring:
            if self.end>self.capacity:raise ValueError("Global cache capacity exceeded")
            self.k[:,:,offset:self.end].copy_(k)
            self.v[:,:,offset:self.end].copy_(v)
            return
        if n>self.capacity:
            k=k[:,:,-self.capacity:];v=v[:,:,-self.capacity:]
            offset=self.end-self.capacity;n=self.capacity
        p=offset%self.capacity;s=min(n,self.capacity-p)
        self.k[:,:,p:p+s].copy_(k[:,:,:s]);self.v[:,:,p:p+s].copy_(v[:,:,:s])
        if n>s:
            self.k[:,:,:n-s].copy_(k[:,:,s:]);self.v[:,:,:n-s].copy_(v[:,:,s:])

    def range(self,lo,hi):
        if not max(0,self.end-self.capacity)<=lo<hi<=self.end:
            raise ValueError("Cache span already evicted or not materialized")
        if not self.ring:return self.k[:,:,lo:hi],self.v[:,:,lo:hi]
        p=lo%self.capacity;n=hi-lo;s=min(n,self.capacity-p)
        if n==s:return self.k[:,:,p:p+s],self.v[:,:,p:p+s]
        return (torch.cat((self.k[:,:,p:],self.k[:,:,:n-s]),2),
                torch.cat((self.v[:,:,p:],self.v[:,:,:n-s]),2))

    @property
    def nbytes(self):
        return self.k.numel()*self.k.element_size()+self.v.numel()*self.v.element_size()


class ExpertBank:
    """Read-only packing of existing experts for the single-token top-2 path."""
    def __init__(self,m,dtype):
        self.up=torch.stack([e[0].weight.detach() for e in m.experts]).to(dtype=dtype)
        self.down=torch.stack([e[2].weight.detach() for e in m.experts]).to(dtype=dtype)

    @property
    def nbytes(self):
        return self.up.numel()*self.up.element_size()+self.down.numel()*self.down.element_size()

    def apply(self,m,x):
        f=rms_norm(x,m.base._eps).flatten(0,1)
        score,which=m.route(f).float().softmax(-1).topk(2,dim=-1)
        score=score/(score.sum(-1,keepdim=True))
        ids=which.reshape(-1)
        up=self.up.index_select(0,ids).transpose(-2,-1)
        down=self.down.index_select(0,ids).transpose(-2,-1)
        xx=f.to(self.up.dtype).expand(2,-1).unsqueeze(1)
        proj=torch.bmm(F.silu(torch.bmm(xx,up)),down).squeeze(1)
        delta=(proj.float()*score.reshape(-1,1)).sum(0).to(x.dtype)
        return x+delta.view_as(x)


class Request25(V2KV):
    """V2 equations; local slots retain only the current and preceding block."""
    def __init__(self,model,passes,capacity,profile,bank):
        super().__init__(model,passes,capacity)
        self.native=profile.native_gqa and model.base.embed.weight.is_cuda
        self.bank=bank if profile.banked_moe and model.base.embed.weight.is_cuda else None
        self.native_steps=0
        self.gqa_fallbacks=0

    def attend(self,q,k,v,*,mask=None,causal=False,use_native=False):
        if use_native and self.native:
            try:
                y=F.scaled_dot_product_attention(q,k,v,attn_mask=mask,is_causal=causal,enable_gqa=True)
                self.native_steps+=1
                return y
            except RuntimeError as e:
                msg=str(e).lower()
                if isinstance(e,torch.OutOfMemoryError) or not any(s in msg for s in ("kernel","not support","contiguous")):
                    raise
                # An unsupported device/backend is a portability condition, not a retry on OOM.
                self.native=False
                self.gqa_fallbacks+=1
        rep=q.size(1)//k.size(1)
        return F.scaled_dot_product_attention(q,k.repeat_interleave(rep,1),v.repeat_interleave(rep,1),attn_mask=mask,is_causal=causal)

    def layer(self,index,repeat,x,x0,c,s):
        block=self.model.base.blocks[index]
        a=block.attn;cfg=a.cfg
        x=x*block.lam_resid+x0*block.lam_x0
        z=rms_norm(x,self.model.base._eps)
        length=x.size(1); stop=self.position+length
        def proj(weight,heads):
            return weight(z).view(1,length,heads,cfg.head_dim).transpose(1,2)
        q=apply_rope(rms_norm(proj(a.q_proj,cfg.n_head),cfg.eps),c,s)
        k=apply_rope(rms_norm(proj(a.k_proj,cfg.n_kv_head),cfg.eps),c,s)
        v=proj(a.v_proj,cfg.n_kv_head)
        w=self.model.window
        local_capable=bool(w and index%4!=3 and index!=13)
        cap=min(2*w,self.capacity) if local_capable else self.capacity
        key=(repeat,index)
        if key not in self.slots:
            # CUDA SDPA under autocast narrows q/k/v on entry; store k in
            # that same compute dtype so it is not recast at every decode.
            dtype=v.dtype if k.is_cuda and torch.is_autocast_enabled('cuda') and torch.get_autocast_dtype('cuda')==v.dtype else k.dtype
            self.slots[key]=Slot(k,v,cap,ring=local_capable and cap<self.capacity,key_dtype=dtype)
        slot=self.slots[key]
        slot.write(self.position,k,v)
        local=local_capable and stop>w
        if self.position:
            lo=max(0,(self.position//w-1)*w) if local else 0
            kk,vv=slot.range(lo,stop)
            y=self.attend(q,kk,vv,use_native=True)
        elif local:
            # For prefill use the exact V2 window geometry over the live projections;
            # earlier blocks can be evicted from the persistent ring immediately.
            pieces=[]
            for i in range(0,stop,w):
                j=min(stop,i+w);lo=max(0,i-w)
                mask=torch.arange(lo,j,device=z.device)[None,:]<=torch.arange(i,j,device=z.device)[:,None]
                pieces.append(self.attend(q[:,:,i:j],k[:,:,lo:j],v[:,:,lo:j],mask=mask))
            y=torch.cat(pieces,2)
        else:
            y=self.attend(q,k,v,causal=True)
        x=x+a.o_proj(y.transpose(1,2).reshape(1,length,cfg.d_model))
        return x+block.mlp(rms_norm(x,self.model.base._eps))

    def step(self,ids):
        # Public code validates the prompt once; subsequent IDs are obtained
        # only from argmax over the pinned vocabulary, not from untrusted callers.
        if ids.ndim!=2 or ids.size(0)!=1 or ids.dtype!=torch.long or ids.size(1)<1 or (self.position and ids.size(1)!=1):
            raise ValueError("One sequence and one continuation token expected")
        end=self.position+ids.size(1)
        m=self.model;b=m.base
        if end>self.capacity or ids.device!=b.embed.weight.device:
            raise ValueError("Invalid cache device or position")
        history=F.pad(ids,(2,0)) if self.previous is None else torch.cat((self.previous,ids),1)
        z=b.embed(ids)
        smear=F.pad(z[:,:-1],(0,0,1,0)) if self.previous is None else b.embed(self.previous[:,-1:])
        x0=rms_norm(z+smear*b.smear,b._eps)
        if m.memory:
            h=history.to(m.mem.weight.device)
            keys=h[:,2:]*1000003+h[:,1:-1]*9176+h[:,:-2]
            x0=x0+m.read(m.mem(keys%m.mem.num_embeddings).to(x0.device))
        c,s=b.cos[self.position:end],b.sin[self.position:end]
        x=x0
        for i in range(11):x=self.layer(i,0,x,x0,c,s)
        for repeat in range(1,self.passes):
            gate=.25*torch.tanh(m.gate(rms_norm(x,b._eps)))
            prev=x
            for i in range(3,11):x=self.layer(i,repeat,x,x0,c,s)
            x=prev+(x-prev)*gate
        if self.position and self.bank is not None and m.moe:
            x=self.bank.apply(m,x)
        else:
            x,_=m._experts(x,None)
        for i in range(11,14):x=self.layer(i,0,x,x0,c,s)
        self.previous=history[:,-2:].clone()
        self.position=end
        return rms_norm(x,b._eps)

    @property
    def permanent_cache_bytes(self):
        return sum(s.nbytes for s in self.slots.values())


class Engine25:
    def __init__(self,model:MoteGPT,profile=None):
        profile=Profile.portable() if profile is None else profile
        if model.training or model.fp8 or model.extended is not None:
            raise ValueError("V2.5 only supports the verified fixed-pass eval model")
        self.model=model;self.device=model.base.embed.weight.device;self.profile=profile
        with torch.inference_mode():
            self.bank=ExpertBank(model,torch.bfloat16) if self.device.type=="cuda" and profile.banked_moe else None

    def autocast(self):
        return torch.autocast("cuda",dtype=torch.bfloat16) if self.device.type=="cuda" else nullcontext()

    def begin(self,seq: Sequence[int],limit:int,passes:int):
        if (type(limit) is not int or not 1<=limit<=256 or not 1<=len(seq) or len(seq)+limit>MAX_CONTEXT
                or any(type(i) is not int or not 0<=i<self.model.base.cfg.vocab_size for i in seq)):
            raise ValueError("Вопрос и ответ должны помещаться в 2048 токенов")
        return Request25(self.model,passes,len(seq)+limit,self.profile,self.bank),torch.tensor([seq],device=self.device,dtype=torch.long)

    @torch.inference_mode()
    def generate_ids(self,seq,passes=2,limit=48):
        request,ids=self.begin(seq,limit,passes)
        emitted=[]
        with self.autocast():
            for _ in range(limit):
                h=request.step(ids)[:,-1]
                ids=self.model.head(h).argmax(-1)[:,None]
                token=int(ids.item())
                if token in STOP:break
                emitted.append(token)
        return emitted

    def generate(self,question,context="",passes=2,limit=48):
        return TOKEN.decode(self.generate_ids(prompt(question,context),passes,limit)).strip()

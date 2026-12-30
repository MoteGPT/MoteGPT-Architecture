"""MoteV3-compatible long inference for the existing MoteGPT base and V2 delta.

Sequence state belongs to this request. All global heads see every previous
position. Local heads follow the V2 previous-block + causal-current-block rule.
"""
import math
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend,sdpa_kernel
from torch.nn.attention.bias import causal_lower_right
from v25.architecture import Slot, ExpertBank, Engine25, Profile, STOP, FRAME, TOKEN
from model import rms_norm, apply_rope

MAX_POSITIONS=65536
ORIGINAL=2048

def position_table(m,capacity,method):
    if method not in ('native','linear','mixed'):
        raise ValueError('Unknown positional rule')
    b=m.base
    if capacity<=ORIGINAL:
        return b.cos[:capacity],b.sin[:capacity]
    d=b.cfg.head_dim
    device=b.embed.weight.device
    freq=1./(b.cfg.rope_theta**(torch.arange(0,d,2,device=device,dtype=torch.float32)/d))
    factor=capacity/ORIGINAL
    if method=='linear':
        freq=freq/factor
    elif method=='mixed':
        # Interpolate low frequencies. Keep frequencies completing >= 8 full
        # rotations inside the trained window. No parameter or config mutation.
        turns=freq*(ORIGINAL/(2*math.pi))
        high=((turns-1.)/7.).clamp(0,1)
        freq=freq*(high+(1-high)/factor)
    phase=torch.outer(torch.arange(capacity,dtype=torch.float32,device=device),freq)
    return phase.cos(),phase.sin()

def format_prompt(question,context=''):
    if not isinstance(question,str) or not question.strip() or len(question)>16000:
        raise ValueError('Нужен непустой вопрос до 16000 символов.')
    if not isinstance(context,str) or len(context)>1_000_000:
        raise ValueError('Слишком большой контекст.')
    def encode(text):
        ids=TOKEN.encode(text).ids
        if not FRAME.isdisjoint(ids):raise ValueError('Служебные токены зарезервированы.')
        return ids
    ids=[30000]+([30002]+encode(context)+[7376] if context else [])+[7375]+encode(question)+[7376,7374]
    if len(ids)>=MAX_POSITIONS:raise ValueError('Нужно оставить место для ответа в пределах 65536 позиций.')
    return ids

def attention(q,k,v):
    """Right-aligned causal attention, including cached prefixes."""
    n,total=q.size(2),k.size(2)
    if n>total:raise ValueError('No matching keys')
    causal=n==total and n>1
    bias=None
    if n>1 and not causal:
        if q.is_cuda:
            bias=causal_lower_right(n,total)
        else:
            bias=torch.arange(total)[None,:]<=torch.arange(total-n,total)[:,None]
    # Broadcast KV heads as batches. On Windows, native GQA can fall back to
    # materialising a separate [heads, queries, full history] score tensor.
    groups=q.size(1)//k.size(1)
    q2=q.reshape(1,k.size(1),groups,n,-1).transpose(1,2).squeeze(0)
    def apply():
        return F.scaled_dot_product_attention(q2,k.expand(groups,-1,-1,-1),v.expand(groups,-1,-1,-1),
                                              attn_mask=bias,is_causal=causal)
    if q.is_cuda and n*total>=1024*1024:
        # Refuse the large math fallback on platforms with no fused kernel.
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION,SDPBackend.FLASH_ATTENTION]):
            out=apply()
    else:
        out=apply()
    return out.transpose(0,1).reshape_as(q)

class StreamingRequest:
    def __init__(self,m,capacity,passes=2,method='mixed',bank=None):
        if type(capacity)!=int or not 1<=capacity<=MAX_POSITIONS:raise ValueError('Context budget')
        if type(passes)!=int or not 1<=passes<=4:raise ValueError('Pass count')
        if m.training or m.fp8 or m.extended is not None or not m.window:raise ValueError('Unsupported eval model')
        self.m=m
        self.capacity=capacity
        self.passes=passes
        self.bank=bank
        self.position=0
        self.previous=None
        self.slots={}
        self.cos,self.sin=position_table(m,capacity,'mixed' if method=='hybrid' else method)
        # Local heads never attend farther than two native windows.
        self.local_tables=position_table(m,capacity,'native') if method=='hybrid' else None

    def layer(self,i,repeat,x,x0,c,s):
        b=self.m.base
        block=b.blocks[i]
        a=block.attn
        x=x*block.lam_resid+x0*block.lam_x0
        y=rms_norm(x,b._eps)
        n=y.size(1)
        cfg=a.cfg
        local=i%4!=3 and i!=13
        if local and self.local_tables is not None:
            c,s=(t[self.position:self.position+n] for t in self.local_tables)
        def proj(linear,h):
            return linear(y).view(1,n,h,cfg.head_dim).transpose(1,2)
        q=apply_rope(rms_norm(proj(a.q_proj,cfg.n_head),cfg.eps),c,s)
        k=apply_rope(rms_norm(proj(a.k_proj,cfg.n_kv_head),cfg.eps),c,s)
        v=proj(a.v_proj,cfg.n_kv_head)
        w=self.m.window
        key=repeat,i
        if key not in self.slots:
            cap=min(2*w,self.capacity) if local else self.capacity
            self.slots[key]=Slot(k,v,cap,cap<self.capacity,key_dtype=v.dtype)
        cache=self.slots[key]
        cache.write(self.position,k,v)
        lo=max(0,(self.position//w-1)*w) if local else 0
        kk,vv=cache.range(lo,self.position+n)
        value=attention(q.to(v.dtype),kk,vv)
        x=x+a.o_proj(value.transpose(1,2).reshape_as(x))
        return x+block.mlp(rms_norm(x,b._eps))

    def _block(self,ids):
        m=self.m
        b=m.base
        if self.previous is None:
            history=F.pad(ids,(2,0))
            z=b.embed(ids)
            prev=F.pad(z[:,:-1],(0,0,1,0))
        else:
            history=torch.cat((self.previous,ids),dim=1)
            z=b.embed(ids)
            prev=b.embed(history[:,1:-1])
        x0=rms_norm(z+prev*b.smear,b._eps)
        if m.memory:
            h=history.to(m.mem.weight.device)
            keys=h[:,2:]*1000003+h[:,1:-1]*9176+h[:,:-2]
            x0=x0+m.read(m.mem(keys%m.mem.num_embeddings).to(x0.device))
        hi=self.position+ids.size(1)
        c,s=self.cos[self.position:hi],self.sin[self.position:hi]
        x=x0
        for i in range(11):x=self.layer(i,0,x,x0,c,s)
        for repeat in range(1,self.passes):
            gate=.25*torch.tanh(m.gate(rms_norm(x,b._eps)))
            prev=x
            for i in range(3,11):x=self.layer(i,repeat,x,x0,c,s)
            x=prev+(x-prev)*gate
        if self.bank is not None and ids.size(1)==1 and self.position and m.moe:
            x=self.bank.apply(m,x)
        else:
            x,_=m._experts(x,None)
        for i in range(11,14):x=self.layer(i,0,x,x0,c,s)
        self.position=hi
        self.previous=history[:,-2:].clone()
        return rms_norm(x,b._eps)

    def feed(self,ids,*,last_only=True,progress=None):
        if torch.is_grad_enabled() or self.m.training:raise RuntimeError('Inference only')
        if ids.ndim!=2 or ids.size(0)!=1 or ids.dtype!=torch.long or not ids.size(1):
            raise ValueError('One nonempty [1,t] sequence required')
        if ids.device!=self.m.base.embed.weight.device or self.position+ids.size(1)>self.capacity:
            raise ValueError('Device or capacity mismatch')
        if bool(((ids<0)|(ids>=self.m.base.cfg.vocab_size)).any()):raise ValueError('Bad token')
        out=[]
        start=0
        while start<ids.size(1):
            # Never cross a local block boundary in one write.
            end=min(start+self.m.window-self.position%self.m.window,ids.size(1))
            hidden=self._block(ids[:,start:end])
            if not last_only:out.append(hidden)
            if progress is not None:progress(self.position)
            start=end
        return hidden[:,-1:] if last_only else torch.cat(out,dim=1)

    @property
    def kv_bytes(self):
        return sum(slot.nbytes for slot in self.slots.values())

class StreamEngine(Engine25):
    def __init__(self,m,method='mixed'):
        super().__init__(m,Profile())
        self.method=method

    @torch.inference_mode()
    def generate_ids(self,seq,passes=2,limit=48,*,progress=None,copy_memory=False):
        if type(limit)!=int or not 1<=limit<=256 or not len(seq) or len(seq)+limit>MAX_POSITIONS:
            raise ValueError('Вопрос и ответ должны помещаться в 65536 токенов.')
        if any(type(t)!=int or not 0<=t<self.model.base.cfg.vocab_size for t in seq):
            raise ValueError('Invalid input IDs')
        request=StreamingRequest(self.model,len(seq)+limit,passes,self.method,self.bank)
        ids=torch.tensor([seq],device=self.device,dtype=torch.long)
        if copy_memory:
            from .phrase_memory import PhraseMemory
            memory=PhraseMemory()
            for token in seq:memory.push(token)
        tokens=[]
        with self.autocast():
            for i in range(limit):
                last=request.feed(ids,progress=progress if i==0 else None)
                scores=self.model.head(last[:,0])
                if copy_memory:scores=memory.predict(scores)
                ids=scores.argmax(-1)[:,None]
                t=int(ids.item())
                if t in STOP:break
                tokens.append(t)
                if copy_memory:memory.push(t)
        return tokens

    def generate(self,question,context='',passes=2,limit=48):
        return TOKEN.decode(self.generate_ids(format_prompt(question,context),passes,limit)).strip()

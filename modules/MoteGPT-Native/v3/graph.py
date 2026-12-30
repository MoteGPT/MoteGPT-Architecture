"""Single-token replay on a static graph for the exact MoteGPT topology.

The prefix uses V2.5. Mutable KV and trigram history are private to a serialized
request and erased on release. Recreate this engine after changing any weights.
"""
from threading import Lock
from contextlib import contextmanager
import torch
import torch.nn.functional as F
from model import apply_rope, rms_norm
from v25.architecture import Engine25, ExpertBank, Profile, STOP

class DecodeGraph:
    """Static buffers with a CPU eager counterpart for correctness tests."""
    @torch.inference_mode()
    def __init__(self,m,capacity=2048,passes=2,capture=True):
        if type(capacity)!=int or not 1<=capacity<=2048 or type(passes)!=int or not 1<=passes<=4:
            raise ValueError('Invalid capacity or pass count')
        if m.training or not m.moe or not m.memory or m.fp8 or m.extended is not None or not m.window:
            raise ValueError('Expected a fixed-pass V2 in evaluation mode')
        self.device=m.base.embed.weight.device
        if self.device!=m.mem.weight.device:raise ValueError('Move the sparse memory to the model device')
        self.cuda=self.device.type=='cuda'
        self.dtype=torch.bfloat16 if self.cuda else torch.float32
        self.passes=passes
        self.capacity=capacity
        self.m=m
        self.prefix=Engine25(m,Profile())
        self.bank=self.prefix.bank if self.cuda else ExpertBank(m,self.dtype)
        self.lock=Lock()
        self.graph=None
        self.head=m.base.embed.weight.to(self.dtype)
        self.layers=[]
        self.slots={}
        self.spans={}
        self.window_slots=[]
        self.live=None
        self.position=torch.zeros(1,device=self.device,dtype=torch.long)
        self.token=torch.zeros(1,1,device=self.device,dtype=torch.long)
        self.tail=torch.zeros(1,2,device=self.device,dtype=torch.long)
        self.schedule=[(0,i) for i in range(11)]
        self.schedule.extend((r,i) for r in range(1,passes) for i in range(3,11))
        self.schedule.extend((0,i) for i in range(11,14))
        for block in m.base.blocks:
            a=block.attn
            packed=torch.cat([p.weight for p in (a.q_proj,a.k_proj,a.v_proj)],dim=0)
            self.layers.append(tuple(v.to(self.dtype) for v in
                            (packed,a.o_proj.weight,block.mlp.up.weight,block.mlp.down.weight)))
        for key in self.schedule:
            i=key[1]
            local=i%4!=3 and i!=13
            cap=min(capacity,2*m.window) if local else capacity
            if local not in self.spans:
                self.spans[local]=torch.arange(cap,device=self.device)
            cfg=m.base.cfg
            shape=(1,cfg.n_kv_head,cap,cfg.head_dim)
            self.slots[key]=tuple(torch.zeros(shape,dtype=self.dtype,device=self.device) for _ in range(2))
            if local:self.window_slots.extend(self.slots[key])
        if self.cuda and capture:
            with self.prefix.autocast():self._capture()

    def _capture(self):
        stream=torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(3):self._step()
            self.reset()
        stream.synchronize()
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,stream=stream):
            self._step()
        torch.cuda.current_stream(self.device).wait_stream(stream)
        self.reset()

    def reset(self):
        self.live=None
        self.tail.zero_()
        self.token.zero_()
        self.position.zero_()
        for k,v in self.slots.values():
            k.zero_()
            v.zero_()

    def _experts(self,x):
        # A two-element batched matmul takes a different rounding path from
        # the reference. These four small projections use the original shapes
        # and a static gate, so no CPU round trip is needed to dispatch top-2.
        m=self.m
        f=rms_norm(x,m.base._eps).flatten(0,1)
        p=m.route(f).float().softmax(-1)
        values,ids=p.topk(2,dim=-1)
        weights=torch.zeros_like(p).scatter_(1,ids,values/values.sum(-1,keepdim=True))
        delta=torch.zeros_like(f)
        for i in range(len(m.experts)):
            z=F.linear(f,self.bank.up[i])
            y=F.linear(F.silu(z),self.bank.down[i])
            delta=delta+(y.float()*weights[:,i:i+1]).to(f.dtype)
        return x+delta.view_as(x)

    def _step(self):
        m=self.m
        b=m.base
        cfg=b.cfg
        pos=self.position
        win=m.window
        masks={}
        indices={}
        for local,keys in self.spans.items():
            at=(pos-pos.sub(win).clamp(min=0).div(win,rounding_mode='floor')*win) if local else pos
            indices[local]=at
            masks[local]=(keys<=at).view(1,1,1,keys.numel())
        c,s=b.cos.index_select(0,pos),b.sin.index_select(0,pos)
        ids=self.token
        prev=self.tail[:,1:]
        x0=rms_norm(b.embed(ids)+b.embed(prev)*b.smear,b._eps)
        keys=ids*1000003+prev*9176+self.tail[:,:1]
        x0=x0+m.read(m.mem(keys.remainder(m.mem.num_embeddings)))
        x=x0
        gate=original=None
        for key in self.schedule:
            repeat,i=key
            if repeat and i==3:
                original=x
                gate=.25*torch.tanh(m.gate(rms_norm(x,b._eps)))
            if i==11:x=self._experts(x)
            block=b.blocks[i]
            qkv,wo,up,down=self.layers[i]
            x=x*block.lam_resid+x0*block.lam_x0
            packed=F.linear(rms_norm(x,b._eps),qkv)
            dim=cfg.head_dim
            kv=cfg.n_kv_head*dim
            qk,v=packed.split(((cfg.n_head+cfg.n_kv_head)*dim,kv),dim=-1)
            # RMSNorm is independent over heads. One rotation for all Q and K.
            qk=apply_rope(rms_norm(qk.view(1,-1,1,dim),cfg.eps),c,s).to(self.dtype)
            q,k=qk.split((cfg.n_head,cfg.n_kv_head),dim=1)
            local=i%4!=3 and i!=13
            kc,vc=self.slots[key]
            kc.index_copy_(2,indices[local],k)
            vc.index_copy_(2,indices[local],v.view(1,cfg.n_kv_head,1,dim))
            # Single query position. Heads sharing one KV pair are independent
            # rows, with the same mask. No tiling or GQA fallback needed.
            rows=q.view(1,cfg.n_kv_head,cfg.n_head//cfg.n_kv_head,dim)
            y=F.scaled_dot_product_attention(rows,kc,vc,attn_mask=masks[local])
            x=x+F.linear(y.reshape_as(x),wo)
            z=F.relu(F.linear(rms_norm(x,b._eps),up))
            x=x+F.linear(z*z,down)
            if repeat and i==10:x=original+(x-original)*gate
        next_id=F.linear(rms_norm(x,b._eps),self.head).argmax(-1)
        self.tail.copy_(torch.cat((prev,ids),dim=1))
        self.token.copy_(next_id)
        pos.add_(1)

    def _load(self,seq,limit):
        if len(seq)+limit>self.capacity:raise ValueError('Prompt + answer exceed graph budget')
        req,x=self.prefix.begin(seq,limit,self.passes)
        h=req.step(x)[:,-1]
        self.token.copy_(self.m.head(h).argmax(-1)[:,None])
        self.tail.copy_(req.previous)
        self.position.fill_(req.position)
        self.live=req.position
        self.stop=req.position+limit-1
        # Keep physical order equal to the causal order. A circular permutation
        # of the same keys changes BF16 attention reductions at wrap boundaries.
        win=self.m.window
        for key,slot in req.slots.items():
            k,v=self.slots[key]
            local=key[1]%4!=3 and key[1]!=13
            lo=max(0,((self.live-1)//win-1)*win) if local else 0
            kk,vv=slot.range(lo,self.live)
            k[:,:,:self.live-lo].copy_(kk)
            v[:,:,:self.live-lo].copy_(vv)

    @contextmanager
    def request(self,seq,limit):
        with self.lock,torch.inference_mode(),self.prefix.autocast():
            if self.m.training:raise RuntimeError('Model switched to training mode')
            try:
                self._load(seq,limit)
                yield
            finally:
                self.reset()
                if self.cuda:torch.cuda.current_stream(self.device).synchronize()

    def advance(self):
        """One private decode step, called within the checked request budget."""
        if self.live is None or self.live>=self.stop:raise ValueError('Decode budget exhausted')
        w=self.m.window
        if self.live>=2*w and self.live%w==0:
            for slot in self.window_slots:
                slot[:,:,:w].copy_(slot[:,:,w:2*w])
        if self.graph is not None:self.graph.replay()
        else:self._step()
        self.live+=1

    def generate_ids(self,seq,limit=48,*,passes=None):
        if passes is not None and passes!=self.passes:raise ValueError('Pass count differs from the captured graph')
        tokens=[]
        with self.request(seq,limit):
            for i in range(limit):
                if i:self.advance()
                tok=int(self.token.item())
                if tok in STOP:break
                tokens.append(tok)
        return tokens

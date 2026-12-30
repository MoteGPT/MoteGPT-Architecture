"""MoteGPT, formerly Nano V2. Adds a delta to the frozen base checkpoint."""
import sys
from pathlib import Path
from contextlib import nullcontext
import torch
from torch import nn
import torch.nn.functional as F
D=Path(__file__).resolve().parent
ROOT=D.parent
sys.path.insert(0,str(ROOT))
from model import Nano1M,ModelConfig,rms_norm,apply_rope
from v2.tokenizer_v2 import load_tokenizer
TOKEN=load_tokenizer()
from checkpoint_contract import BASE_PATH,BASE_SHA,BASE_PROFILE,PROFILE_KEYS,checked_load,check_config,validate_tensors

def load_base(device=None):
    device=device or ("cuda" if torch.cuda.is_available() else "cpu")
    ck=checked_load(BASE_PATH,root=ROOT/"runs",sha256=BASE_SHA)
    cfg=check_config(ck.get("config"),{BASE_PROFILE})
    net=Nano1M(ModelConfig(**dict(cfg,max_seq_len=2048)))
    validate_tensors(ck.get("model"),net.state_dict(),validate_values=False)
    net.load_state_dict(ck["model"],strict=True)
    return net.to(device).eval().requires_grad_(False)

def prompt(q,c=''):
    if type(q) is not str or type(c) is not str or not 1<=len(q.strip())<=16000 or len(c)>24000:
        raise ValueError("Некорректная длина или формат контекста")
    def encode(text):
        ids=TOKEN.encode(text).ids
        if any(i in (7374,7375,7376,30000,30001,30002) for i in ids):
            raise ValueError("Недопустимый служебный токен")
        return ids
    return [30000]+([30002]+encode(c)+[7376] if c else [])+[7375]+encode(q)+[7376,7374]

def fast_local(attn,z,c,s,w):
    from kernels100 import Rotate
    from torch.nn.attention import sdpa_kernel,SDPBackend
    bs,t,d=z.shape
    def proj(layer,h,rot):
        y=layer(z).view(bs,t,h,attn.head_dim)
        if rot:y=Rotate.apply(y,c,s,attn.cfg.eps)
        y=y.view(bs,t//w,w,h,attn.head_dim)
        # Full causal attention over adjacent pairs, retain the right block.
        joined=torch.cat([y[:,:-1],y[:,1:]],2).flatten(0,1).transpose(1,2)
        return y[:,0].transpose(1,2),joined
    q,k,v=proj(attn.q_proj,attn.n_head,True),proj(attn.k_proj,attn.n_kv_head,True),proj(attn.v_proj,attn.n_kv_head,False)
    def attend(i):
        return F.scaled_dot_product_attention(q[i],k[i],v[i],is_causal=True,enable_gqa=True).transpose(1,2)
    with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
        first=attend(0).reshape(bs,w,d)
        rest=attend(1)[:,w:].reshape(bs,t-w,d)
    return attn.o_proj(torch.cat((first,rest),1))

def local_attention(attn,z,c,s,window):
    # Each block sees its causal prefix and the previous window.
    bs,t,d=z.shape
    def project(layer,h):
        return layer(z).view(bs,t,h,attn.head_dim).transpose(1,2)
    q=apply_rope(rms_norm(project(attn.q_proj,attn.n_head),attn.cfg.eps),c,s)
    k=apply_rope(rms_norm(project(attn.k_proj,attn.n_kv_head),attn.cfg.eps),c,s)
    v=project(attn.v_proj,attn.n_kv_head)
    rep=attn.n_head//attn.n_kv_head
    pieces=[]
    for i in range(0,t,window):
        j=min(t,i+window)
        lo=max(0,i-window)
        mask=torch.arange(lo,j,device=z.device)[None,:]<=torch.arange(i,j,device=z.device)[:,None]
        pieces.append(F.scaled_dot_product_attention(q[:,:,i:j],k[:,:,lo:j].repeat_interleave(rep,1),
                        v[:,:,lo:j].repeat_interleave(rep,1),attn_mask=mask))
    return attn.o_proj(torch.cat(pieces,2).transpose(1,2).reshape(bs,t,d))

class MoteGPT(nn.Module):
    def __init__(self,base,buckets=65536):
        super().__init__()
        if tuple(getattr(base.cfg,k) for k in PROFILE_KEYS) != BASE_PROFILE:
            raise ValueError("Unsupported MoteGPT base profile")
        if type(buckets) is not int or not 1<=buckets<=65536:
            raise ValueError("Bad memory capacity")
        self.base=base
        device=base.embed.weight.device
        self.mem=nn.Embedding(buckets,64,sparse=True,device='cpu')
        nn.init.normal_(self.mem.weight,std=.1)
        self.read=nn.Linear(64,768,bias=False,device=device)
        self.route=nn.Linear(768,4,device=device)
        self.experts=nn.ModuleList([nn.Sequential(nn.Linear(768,128,bias=False),nn.SiLU(),
                        nn.Linear(128,768,bias=False)) for _ in range(4)]).to(device)
        self.gate=nn.Linear(768,1,device=device)
        self.mtp=nn.Sequential(nn.Linear(768,256),nn.SiLU(),nn.Linear(256,768)).to(device)
        for layer in [self.gate,self.read,*[e[-1] for e in self.experts]]:
            nn.init.zeros_(layer.weight)
        nn.init.zeros_(self.gate.bias)
        self.fp8=False
        self.window=256
        self.memory=True
        self.extended=None
        self.moe=True
        self.last_passes=0

    def delta(self):
        return {k:v.detach().cpu() for k,v in self.state_dict().items() if not k.startswith('base.')}

    def forward(self,ids,passes=2,adaptive=False,valid=None):
        if self.fp8 or adaptive:
            raise ValueError("FP8/adaptive are disabled until validated")
        if (type(passes) is not int or not 1<=passes<=4 or ids.ndim!=2 or ids.dtype!=torch.long
                or not 1<=ids.size(0)<=128 or not 1<=ids.size(1)<=2048 or ids.device!=self.base.embed.weight.device):
            raise ValueError("Unsupported MoteGPT input shape, dtype, device or pass count")
        if bool(((ids<0)|(ids>=self.base.cfg.vocab_size)).any()):
            raise ValueError("Token outside vocabulary")
        if valid is not None and (valid.shape!=ids.shape or valid.dtype!=torch.bool or valid.device!=ids.device):
            raise ValueError("Invalid padding mask")
        b=self.base
        t=ids.size(1)
        z=b.embed(ids)
        x0=rms_norm(z+F.pad(z[:,:-1],(0,0,1,0))*b.smear,b._eps)
        if self.memory:
            h=ids.to(self.mem.weight.device)
            keys=h*1000003+F.pad(h[:,:-1],(1,0))*9176+F.pad(h,(2,0))[:,:t]
            mem=self.mem(keys%self.mem.num_embeddings)
            if self.extended is not None:mem=mem+self.extended(keys)
            x0=x0+self.read(mem.to(x0.device))
        c,s=b.cos[:t],b.sin[:t]
        def layer(i,x):
            block=b.blocks[i]
            local=self.window and t>self.window and i%4!=3 and i!=13
            if not local:return block(x,x0,c,s)
            if local and x.is_cuda and self.training and getattr(block.attn,'fast_train',False) and t%self.window==0:
                from kernels100 import Mix,Norm,ReluSquare
                x=Mix.apply(x,x0,block.lam_resid,block.lam_x0)
                x=x+fast_local(block.attn,Norm.apply(x,b._eps),c,s,self.window)
                return x+block.mlp.down(ReluSquare.apply(block.mlp.up(Norm.apply(x,b._eps))))
            x=x*block.lam_resid+x0*block.lam_x0
            z=rms_norm(x,b._eps)
            x=x+(local_attention(block.attn,z,c,s,self.window) if local else block.attn(z,c,s))
            z=rms_norm(x,b._eps)
            return x+block.mlp(z)
        x=x0
        for i in range(11):x=layer(i,x)
        self.last_passes=1
        for _ in range(1,passes):
            gate=.25*torch.tanh(self.gate(rms_norm(x,b._eps)))
            prev=x
            for i in range(3,11):x=layer(i,x)
            x=prev+(x-prev)*gate
            self.last_passes+=1
        x,aux=self._experts(x,valid)
        for i in range(11,14):x=layer(i,x)
        return rms_norm(x,b._eps),aux

    def _experts(self,x,valid):
        b=self.base
        aux=x.new_zeros(())
        if self.moe:
            f=rms_norm(x,b._eps).reshape(-1,b.cfg.d_model)
            rows=None if valid is None else valid.reshape(-1).nonzero().flatten()
            active=f if rows is None else f.index_select(0,rows)
            if active.size(0):
                prob=self.route(active).float().softmax(-1)
                score,which=prob.topk(2,dim=-1)
                score=score/score.sum(-1,keepdim=True)
                delta=torch.zeros_like(active)
                for i,e in enumerate(self.experts):
                    row,col=torch.where(which==i)
                    values=(e(active[row]).float()*score[row,col,None]).to(delta.dtype)
                    delta.index_add_(0,row,values)
                if rows is None:
                    x=x+delta.view_as(x)
                else:
                    padded=torch.zeros_like(f).index_copy_(0,rows,delta)
                    x=x+padded.view_as(x)
                counted=torch.zeros_like(prob).scatter_(1,which,.5)
                aux=4*(prob.mean(0)*counted.mean(0)).sum()
        return x,aux

    def head(self,x,future=False):
        if future:x=rms_norm(self.mtp(x),1e-6)
        return F.linear(x,self.base.embed.weight)

    @torch.inference_mode()
    def decode(self,seq,passes=2,limit=24,spec=False,adaptive=False,use_cache=False):
        if spec or adaptive:
            raise ValueError("Speculative/adaptive decoding disabled")
        if type(limit) is not int or not 1<=limit<=256 or not 1<=len(seq) or len(seq)+limit>2048:
            raise ValueError("Context or response exceeds supported budget")
        device=self.base.embed.weight.device
        ids=torch.tensor([seq],device=device,dtype=torch.long)
        emitted=[]
        if use_cache:
            from v2.incremental import RequestKV
            cache=RequestKV(self,passes,len(seq)+limit)
        else:cache=None
        with (torch.autocast('cuda',dtype=torch.bfloat16) if device.type=='cuda' else nullcontext()):
            while len(emitted)<limit:
                h=(self(ids,passes)[0] if cache is None else cache.step(ids))[:,-1]
                y=self.head(h).argmax(-1)[:,None]
                token=int(y.item())
                if token in (7376,30001):break
                ids=torch.cat([ids,y],1) if cache is None else y
                emitted.append(token)
        accepted=attempts=0
        return TOKEN.decode(emitted).strip(),accepted,attempts


# Compatibility for existing imports; checkpoint state keys are unchanged.
V2 = MoteGPT

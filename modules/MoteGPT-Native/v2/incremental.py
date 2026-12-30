"""Request-local KV for fixed-pass MoteGPT inference.

Each reuse of a recurrent block has a separate K/V slot. No cache survives the
caller or is shared between requests. The full-prefix path remains available
for numerical regression and for configurations outside this prototype.
"""
import torch
import torch.nn.functional as F
from model import apply_rope,rms_norm


class RequestKV:
    graph_pos = None
    def __init__(self,model,passes,capacity):
        if type(passes) is not int or not 1<=passes<=4 or type(capacity) is not int or not 1<=capacity<=2048:
            raise ValueError("Unsupported incremental geometry")
        if model.training or model.fp8 or model.extended is not None:
            raise ValueError("Incremental path only supports reviewed fixed-pass inference")
        self.model=model;self.passes=passes;self.capacity=capacity
        self.position=0;self.previous=None;self.slots={}

    def layer(self,index,repeat,x,x0,c,s):
        block=self.model.base.blocks[index]
        a=block.attn;cfg=a.cfg
        x=x*block.lam_resid+x0*block.lam_x0
        z=rms_norm(x,self.model.base._eps)
        length=z.size(1); stop=self.position+length
        def proj(weight,heads):
            return weight(z).view(1,length,heads,cfg.head_dim).transpose(1,2)
        q=apply_rope(rms_norm(proj(a.q_proj,cfg.n_head),cfg.eps),c,s)
        k=apply_rope(rms_norm(proj(a.k_proj,cfg.n_kv_head),cfg.eps),c,s)
        v=proj(a.v_proj,cfg.n_kv_head)
        key=(repeat,index)
        if key not in self.slots:
            shape=(1,cfg.n_kv_head,self.capacity,cfg.head_dim)
            self.slots[key]=(k.new_empty(shape),v.new_empty(shape))
        kc,vc=self.slots[key]
        if self.graph_pos is None:
            kc[:,:,self.position:stop].copy_(k)
            vc[:,:,self.position:stop].copy_(v)
        else:
            kc.index_copy_(2,self.graph_pos,k)
            vc.index_copy_(2,self.graph_pos,v)
        w=self.model.window
        local=w and stop>w and index%4!=3 and index!=13
        rep=cfg.n_head//cfg.n_kv_head
        def attended(qq,lo,hi, *, mask=None,causal=False):
            kk=kc[:,:,lo:hi].repeat_interleave(rep,1)
            vv=vc[:,:,lo:hi].repeat_interleave(rep,1)
            return F.scaled_dot_product_attention(qq,kk,vv,attn_mask=mask,is_causal=causal)
        if self.graph_pos is not None:
            mask=self.local_mask if w and index%4!=3 and index!=13 else self.full_mask
            if getattr(self.model,'grouped_decode',False):
                # Each KV head handles its group of query heads as a batch of queries.
                grouped=q.reshape(1,cfg.n_kv_head,rep,cfg.head_dim)
                y=F.scaled_dot_product_attention(grouped,kc,vc,attn_mask=mask).reshape_as(q)
            else:
                y=attended(q,0,self.capacity,mask=mask)
        elif self.position:
            lo=max(0,(self.position//w-1)*w) if local else 0
            y=attended(q,lo,stop)
        elif local:
            result=[]
            for i in range(0,stop,w):
                j=min(stop,i+w);lo=max(0,i-w)
                mask=torch.arange(lo,j,device=z.device)[None,:]<=torch.arange(i,j,device=z.device)[:,None]
                result.append(attended(q[:,:,i:j],lo,j,mask=mask))
            y=torch.cat(result,2)
        else:
            # At prefill use the actual projected tensors to match the reference.
            y=F.scaled_dot_product_attention(q,k.repeat_interleave(rep,1),v.repeat_interleave(rep,1),is_causal=True)
        dx=a.o_proj(y.transpose(1,2).reshape(1,length,cfg.d_model))
        x=x+dx
        return x+block.mlp(rms_norm(x,self.model.base._eps))

    def step(self,ids):
        if ids.ndim!=2 or ids.size(0)!=1 or ids.dtype!=torch.long or ids.size(1)<1 or (self.position and ids.size(1)!=1):
            raise ValueError("Cache requires one sequence and one token after prefill")
        end=self.position+ids.size(1)
        b=self.model.base
        if end>self.capacity or ids.device!=b.embed.weight.device or self.graph_pos is None and bool(((ids<0)|(ids>=b.cfg.vocab_size)).any()):
            raise ValueError("Invalid cache token or position")
        history=F.pad(ids,(2,0)) if self.previous is None else torch.cat((self.previous,ids),1)
        z=b.embed(ids)
        smear=(F.pad(z[:,:-1],(0,0,1,0)) if self.previous is None else b.embed(self.previous[:,-1:]))
        x0=rms_norm(z+smear*b.smear,b._eps)
        if self.model.memory:
            keys=history.to(self.model.mem.weight.device)
            keys=keys[:,2:]*1000003+keys[:,1:-1]*9176+keys[:,:-2]
            x0=x0+self.model.read(self.model.mem(keys%self.model.mem.num_embeddings).to(x0.device))
        c,s=b.cos[self.position:end],b.sin[self.position:end]
        if self.graph_pos is not None:
            c,s=b.cos.index_select(0,self.graph_pos),b.sin.index_select(0,self.graph_pos)
        x=x0
        for i in range(11):x=self.layer(i,0,x,x0,c,s)
        for repeat in range(1,self.passes):
            gate=.25*torch.tanh(self.model.gate(rms_norm(x,b._eps)))
            prev=x
            for i in range(3,11):x=self.layer(i,repeat,x,x0,c,s)
            x=prev+(x-prev)*gate
        if self.graph_pos is not None and self.model.moe:
            f=rms_norm(x,b._eps).flatten(0,1)
            score,which=self.model.route(f).float().softmax(-1).topk(2,dim=-1)
            weights=f.new_zeros((1,len(self.model.experts)),dtype=torch.float32)
            weights.scatter_(1,which,score/score.sum(-1,keepdim=True))
            for i,expert in enumerate(self.model.experts):
                change=(expert(f).float()*weights[:,i:i+1]).to(f.dtype)
                if i==0:
                    delta=torch.zeros_like(f)
                delta.add_(change)
            x=x+delta.view_as(x)
        else:
            x,_=self.model._experts(x,None)
        for i in range(11,14):x=self.layer(i,0,x,x0,c,s)
        self.previous=history[:,-2:].contiguous()
        self.position=end
        return rms_norm(x,b._eps)

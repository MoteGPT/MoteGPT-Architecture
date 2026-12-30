"""Incremental KD-packed T1 decoder, correctness-first CPU reference.
KV caches store FP32 full history up to 128; beyond that exact reference resets
the cropped sequence's positions (re-prefill necessary). No native Pilot20 claim.
"""
import argparse,json,statistics,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from full_qad import packed_model,T,unpack_signed
from model_t1 import WIDTH,HEADS
def embedding_rows(m,ids):
    """Unpack only queried rows of the single tied embedding table."""
    r=m.embed
    if isinstance(r,torch.nn.Embedding):
        if ids.dtype!=torch.long or ids.ndim!=2 or ids.shape[0]!=1 or torch.any(ids<0) or torch.any(ids>=r.num_embeddings):raise ValueError('invalid IDs')
        return r(ids)
    v,d=r.shape
    if ids.dtype!=torch.long or ids.ndim!=2 or ids.shape[0]!=1 or torch.any(ids<0) or torch.any(ids>=v):raise ValueError("invalid IDs")
    codes=r.codes.reshape(v,d//2)[ids]
    scales=r.scales[ids]
    vals=unpack_signed(codes).reshape(*ids.shape,d//16,16)
    return (vals*scales[...,None]).reshape(*ids.shape,d)
class Session:
    def __init__(self,m):
        self.m=m;self.clear()
    def clear(self):self.seen=0;self.kv=[None]*len(self.m.blocks)
    def cache_bytes(self):return sum(x.numel()*x.element_size() for kv in self.kv if kv is not None for x in kv)
    def _head_logits(self,h):
        return F.linear(h,self.m.embed.weight)
    @torch.inference_mode()
    def step(self,ids,all_logits=False):
        if self.m.training or torch.is_autocast_enabled('cpu') or ids.device.type!='cpu' or ids.dtype!=torch.long or ids.ndim!=2 or ids.shape[0]!=1 or ids.shape[1]<1 or self.seen+ids.shape[1]>T:raise ValueError("CPU FP32 eval B1, context max128")
        # Compute cache update privately; commit all layers only on success.
        past=self.seen;n=ids.shape[1];stop=past+n
        mask=(torch.arange(stop)[None,:]<=torch.arange(past,stop)[:,None]) if past and n>1 else None
        x=embedding_rows(self.m,ids)+.1*self.m.pos[past:stop]
        fresh=[]
        for i,b in enumerate(self.m.blocks):
            q,k,v=b.mixer.qkv(b.norm(x)).view(1,n,3,HEADS,WIDTH//HEADS).unbind(2)
            q=q.transpose(1,2);k=k.transpose(1,2);v=v.transpose(1,2)
            if past:
                old=self.kv[i]
                if old is None or old[0].shape[-2]!=past or old[1].shape[-2]!=past:raise RuntimeError('invalid cache state')
                k=torch.cat((old[0],k),dim=-2);v=torch.cat((old[1],v),dim=-2)
                y=F.scaled_dot_product_attention(q,k,v,attn_mask=mask)
            else:
                y=F.scaled_dot_product_attention(q,k,v,is_causal=True)
                # The initial K and V are strided views of a full QKV buffer.
                # Retain exactly K/V, not the otherwise dead query storage.
                k,v=torch.stack((k,v),dim=0).unbind(0)
            x=x+b.mixer.out(y.transpose(1,2).reshape(1,n,WIDTH))
            a,z=b.up(b.norm2(x)).chunk(2,dim=-1);x=x+b.down(F.silu(a)*z)
            fresh.append((k,v))
        h=self.m.norm(x);logits=self._head_logits(h if all_logits else h[:,-1])
        if not torch.isfinite(logits).all():raise ValueError('nonfinite logits')
        self.kv=fresh;self.seen=stop
        return logits
@torch.inference_mode()
def generate_ids(m,ids,steps,cached):
    if not ids or not 1<=steps<=128:raise ValueError('bad generation request')
    all_ids=list(ids);generated=[];s=Session(m) if cached else None
    start=time.perf_counter();prefill=None
    for i in range(steps):
        if not cached:logits=m(torch.tensor([all_ids[-T:]],dtype=torch.long))
        elif s.seen==0 or s.seen==T:
            s.clear();logits=s.step(torch.tensor([all_ids[-T:]],dtype=torch.long))
        else:logits=s.step(torch.tensor([[all_ids[-1]]],dtype=torch.long))
        if i==0:prefill=time.perf_counter()-start
        nxt=int(logits.argmax(-1)[0]);all_ids.append(nxt);generated.append(nxt)
    end=time.perf_counter()
    return dict(ids=generated,seconds=end-start,ttft_seconds=prefill,kv_bytes=s.cache_bytes() if s else 0)
@torch.inference_mode()
def audit(m):
    rng=np.random.default_rng(20261226);errors=[];cases=[]
    for n in (1,7,32,63,128):
        ids=torch.from_numpy(rng.integers(0,256,(1,n),dtype=np.int64))
        full=m(ids,True)
        for span in (1,7,16,n):
            s=Session(m);parts=[]
            for i in range(0,n,span):parts.append(s.step(ids[:,i:i+span],True))
            actual=torch.cat(parts,dim=1);delta=float((full-actual).abs().max())
            if delta>3e-5 or not torch.equal(actual.argmax(-1),full.argmax(-1)):raise RuntimeError('cached parity gate failed')
            expected=n*2*len(m.blocks)*WIDTH*4
            if s.cache_bytes()!=expected:raise RuntimeError('incorrect KV bytes')
            errors.append(delta);cases.append(dict(n=n,span=span,delta=delta,kv_bytes=expected))
    # Cross context rollover: same cropped-context positional semantics.
    for n in (2,47,112,128,140):
        ids=rng.integers(0,256,n).tolist()
        a=generate_ids(m,ids,24,False);b=generate_ids(m,ids,24,True)
        if a['ids']!=b['ids']:raise RuntimeError('rollover greedy differs')
    return dict(cases=cases,max_logit_delta=max(errors),rollover_cases=5)
def benchmark(m,prompts):
    rows=[]
    for n in (32,64,96):
        pairs=[]
        for i,text in enumerate(prompts):
            prompt=list(text[:n])
            if len(prompt)!=n:raise ValueError('short prompt')
            # warm both implementations then alternate pair order.
            wa=generate_ids(m,prompt,4,False);wb=generate_ids(m,prompt,4,True)
            if wa['ids']!=wb['ids']:raise RuntimeError('warm parity')
            x={}
            for cached in ((False,True) if i%2==0 else (True,False)):
                x[str(cached)]=generate_ids(m,prompt,16,cached)
            if x['False']['ids']!=x['True']['ids']:raise RuntimeError('greedy mismatch')
            pairs.append({'baseline':x['False'],'cache':x['True'],'ratio':x['False']['seconds']/x['True']['seconds']})
        rows.append(dict(prompt_bytes=n,decode=16,pairs=pairs,median_ratio=statistics.median(p['ratio'] for p in pairs),baseline_median_bytes_s=16/statistics.median(p['baseline']['seconds'] for p in pairs),cache_median_bytes_s=16/statistics.median(p['cache']['seconds'] for p in pairs),max_kv_bytes=max(p['cache']['kv_bytes'] for p in pairs)))
    return rows
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--weights',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--book',type=Path,required=True);a=parser.parse_args()
    torch.set_num_threads(1);m,n=packed_model(a.weights)
    # Benchmark public Dickens body, fixed prompts, not tuned to predictions.
    raw=a.book.read_bytes().decode('utf-8-sig').replace('\r\n','\n')
    body=raw[raw.index('MARLEY was dead: to begin with.'):].encode()
    texts=[body[i*512:i*512+128] for i in range(8)]
    receipt=dict(state_bytes=n,audit=audit(m),bench=benchmark(m,texts),scope='actual CPU packed reference; no full native or GPU speed; compare same packed weights full-context regeneration')
    with a.out.open('x') as f:json.dump(receipt,f,indent=2,allow_nan=False)
    print(json.dumps({k:v if k!='bench' else [{key:r[key] for key in ('prompt_bytes','median_ratio','baseline_median_bytes_s','cache_median_bytes_s','max_kv_bytes')} for r in v] for k,v in receipt.items() if k!='audit'},indent=2))
if __name__=='__main__':main()

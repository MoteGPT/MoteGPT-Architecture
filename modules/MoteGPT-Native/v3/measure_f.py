"""Compare V3/F paths with identical init. No optimizer, persistent weights or V2 data changes."""
import json, time, statistics, gc
from pathlib import Path
import torch
import torch.nn.functional as F
from .network import MoteV3
from .static_decode import StaticDecoder
from .long_loss import sequence

def timed(fn):
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    score=fn()
    torch.cuda.synchronize()
    return dict(seconds=time.perf_counter()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20,value=score)

def main():
    torch.manual_seed(3437)
    m=MoteV3().cuda()
    x,stamp=sequence(2319001,65536,'cuda')
    result=dict(gpu=torch.cuda.get_device_name(),sha=stamp,seed=3437,weights='random',scores={})
    def add(key,record):
        result['scores'].setdefault(key,[]).append(record)
    for count in (32,2048):
        y=x[:,1:2049].clone()
        y[:,:2048-count]=-100
        def step(sparse):
            with torch.autocast('cuda',dtype=torch.bfloat16):
                if sparse:loss=m(x[:,:2048],targets=y)
                else:loss=F.cross_entropy(m(x[:,:2048])[0].flatten(0,1),y.flatten())
            loss.backward()
            return loss.item()
        for idx in range(4):
            for sparse in (idx%2==1,idx%2==0):
                m.zero_grad(set_to_none=True)
                row=timed(lambda:step(sparse))
                if idx:add(f'labels{count}_'+('new' if sparse else 'base'),row)
        print('checked gradients',count,flush=True)
    m.zero_grad(set_to_none=True)
    m.eval()
    torch.cuda.empty_cache()
    @torch.inference_mode()
    def infer(n,fast):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            if fast:
                decoder=StaticDecoder(m,n)
                out=decoder.feed(x[:,:n])
                assert decoder.kv_bytes==m.c.kv_planned_bytes(n)
            else:
                state=None
                for piece in x[:,:n].split(256,dim=1):
                    out,state=m(piece,state,use_cache=True,last_only=True)
            assert torch.isfinite(out).all()
            return out.float().cpu()
    for n in (2048,8192,65536):
        for j in range(4 if n!=65536 else 1):
            values={}
            for fast in ((True,) if n==65536 else (bool(j%2),not bool(j%2))):
                row=timed(lambda:infer(n,fast))
                values[fast]=row.pop('value')
                if j or n==65536:add(f'prefill{n}_'+('new' if fast else 'base'),row)
            if len(values)==2:
                result[f'check{n}']=dict(max_error=(values[True]-values[False]).abs().max().item(),
                   top1=bool(values[True].argmax()==values[False].argmax()))
        print('prefill',n,flush=True)
    for key,rows in result['scores'].items():
        print(key,round(statistics.median(r['seconds'] for r in rows),4),round(max(r['peak_mib'] for r in rows),1),rows[0].get('value'))
    print(result['check2048'],result['check8192'])
    Path(__file__).with_name('results').joinpath('f_gpu.json').write_text(json.dumps(result,indent=2),encoding='utf8')
if __name__=='__main__':main()

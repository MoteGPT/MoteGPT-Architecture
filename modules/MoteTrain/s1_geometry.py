"""Actual isolated NF4 frozen VJP timings, strong LUT and resident dense controls."""
import argparse,hashlib,json,statistics,time
from pathlib import Path
import torch
import torch.nn.functional as F
from nexus import nf4
from stream_nf4 import StreamNF4,full_lut
def med(x):return statistics.median(x)
def make(r,w,seed):
    g=torch.Generator().manual_seed(seed);n=nf4.sizes(r,w)
    return nf4.NF4Linear(r,w,torch.randint(0,256,(n*32,),generator=g,dtype=torch.uint8),torch.rand(n,generator=g)*.01+.001).eval()
def measure(fn,x,g):
    a=x.detach().requires_grad_();t=time.perf_counter();cpu=time.process_time()
    y=fn(a);dx=torch.autograd.grad(y,a,g)[0]
    return y.detach(),dx.detach(),time.perf_counter()-t,time.process_time()-cpu
def error(a,b):
    d=(a-b).double()
    return dict(max_abs=float(d.abs().max()),rms=float(d.square().mean().sqrt()),rel_l2=float(d.norm()/a.double().norm().clamp_min(1e-30)))
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_float32_matmul_precision('highest')
    results=[]
    for r,w in ((3072,3072),(10752,3072),(3072,10752)):
        layer=make(r,w,921+r+w);dense=layer.dense();s128=StreamNF4(layer,128);s512=StreamNF4(layer,512)
        arms={'native':layer,'full_lut':lambda x:full_lut(x,layer),'dense':lambda x:F.linear(x,dense),'stream128':s128,'stream512':s512}
        for b in (1,64):
            rng=torch.Generator().manual_seed(r+w+b)
            x=torch.randn(b,w,generator=rng)*.05;g=torch.randn(b,r,generator=rng)*.05
            ref=measure(layer,x,g);errors={}
            for name,fn in arms.items():
                act=measure(fn,x,g);errors[name]=dict(output=error(ref[0],act[0]),vjp=error(ref[1],act[1]))
                if not all(v['max_abs']<=3e-4 and v['rel_l2']<=3e-5 for v in errors[name].values()):raise RuntimeError('numeric gate failed '+name)
            pairs=[]
            for j in range(5):
                names=list(arms);names=names[j%5:]+names[:j%5]
                if j%2:names.reverse()
                times={}
                for name in names:
                    _,_,wall,cpu=measure(arms[name],x,g);times[name]={'seconds':wall,'cpu':cpu}
                pairs.append(times)
            row=dict(r=r,w=w,b=b,packed_bytes=layer.packed_bytes,full_dense_bytes=dense.nbytes,tile128_weight_bytes=min(r,128)*w*4,tile512_weight_bytes=min(r,512)*w*4,errors=errors,pairs=pairs,ms={k:1000*med([z[k]['seconds'] for z in pairs]) for k in arms},stream128_vs={k:med([z[k]['seconds']/z['stream128']['seconds'] for z in pairs]) for k in arms},stream512_vs={k:med([z[k]['seconds']/z['stream512']['seconds'] for z in pairs]) for k in arms})
            results.append(row);print(json.dumps({k:v for k,v in row.items() if k not in ('pairs','errors')}),flush=True)
        del layer,dense,s128,s512,arms
    with a.out.open('x') as f:json.dump(dict(source_hash=hashlib.sha256(Path(__file__).with_name('stream_nf4.py').read_bytes()).hexdigest(),scope='single random NF4 linear / frozen input VJP; not complete model',results=results),f,indent=2,allow_nan=False)
if __name__=='__main__':main()

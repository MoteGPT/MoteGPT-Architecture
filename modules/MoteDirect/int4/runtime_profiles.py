"""One INT4 artifact, two exact-value CPU runtime profiles.
resident: unpack each layer on demand. speed: dequantize once to FP32.
Both use identical quantized weight values and incremental KV; same quality.
"""
import argparse,json,time,statistics
from pathlib import Path
import numpy as np
import torch
from model_t1 import MicroDecoder
from full_qad import read_artifact,decode,packed_model
from packed_cache import generate_ids,Session
def dense_from_packed(source):
    m=MicroDecoder('transformer').eval().requires_grad_(False)
    p=read_artifact(source,m);d={}
    for k,v in p.items():d[k]=decode(*v) if isinstance(v,tuple) else v
    m.load_state_dict(d,strict=True)
    return m, sum(x.numel()*x.element_size() for x in m.state_dict().values())
def load_profile(source,profile):
    if profile=='resident':return packed_model(source)
    if profile=='speed':return dense_from_packed(source)
    raise ValueError('profile resident/speed')
@torch.inference_mode()
def run(path,book,out):
    torch.set_num_threads(1);m,n=load_profile(path,'resident');d,nd=load_profile(path,'speed')
    rng=np.random.default_rng(2026122607);trials=[]
    for length in (7,31,96,128):
        ids=torch.from_numpy(rng.integers(0,256,(1,length),dtype=np.int64))
        a=m(ids,True);b=d(ids,True)
        if not torch.equal(a,b):raise RuntimeError('dense and packed full logits differ')
        s1,s2=Session(m),Session(d)
        for i in range(0,length,8):
            x=s1.step(ids[:,i:i+8],True);y=s2.step(ids[:,i:i+8],True)
            if not torch.equal(x,y):raise RuntimeError('profile cache logits mismatch')
    text=book.read_bytes().decode('utf-8-sig').replace('\r\n','\n')
    body=text[text.index('MARLEY was dead: to begin with.'):].encode()
    for length in (32,64,96):
        pairs=[]
        for i in range(8):
            prompt=list(body[512*i:512*i+length])
            a=generate_ids(m,prompt,4,True);b=generate_ids(d,prompt,4,True)
            if a['ids']!=b['ids']:raise RuntimeError('warm parity')
            r={}
            for name in ('resident','speed') if i%2==0 else ('speed','resident'):
                r[name]=generate_ids(m if name=='resident' else d,prompt,16,True)
            if r['resident']['ids']!=r['speed']['ids']:raise RuntimeError('cached profile greedy mismatch')
            pairs.append({'resident':r['resident'],'speed':r['speed'],'speed_over_resident':r['resident']['seconds']/r['speed']['seconds']})
        trials.append(dict(prompt_bytes=length,pairs=pairs,median_speed_over_resident=statistics.median(x['speed_over_resident'] for x in pairs),resident_bytes_s=16/statistics.median(x['resident']['seconds'] for x in pairs),speed_bytes_s=16/statistics.median(x['speed']['seconds'] for x in pairs)))
    result=dict(resident_state_bytes=n,speed_state_bytes=nd,raw_memory_ratio=nd/n,logits_bit_exact_full_and_incremental=True,bench=trials,scope='same compressed weights after dequant: only runtime storage vs speed; not stock FP32 quality or full native')
    with out.open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps({k:v if k!='bench' else [{key:r[key] for key in ('prompt_bytes','median_speed_over_resident','resident_bytes_s','speed_bytes_s')} for r in v] for k,v in result.items()},indent=2))
def main():
    p=argparse.ArgumentParser();p.add_argument('--weights',type=Path,required=True);p.add_argument('--book',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    run(a.weights,a.book,a.out)
if __name__=='__main__':main()

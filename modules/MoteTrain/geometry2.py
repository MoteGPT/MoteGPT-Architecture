import argparse,json,statistics,time
from pathlib import Path
import torch
import torch.nn.functional as F
from nexus import nf4
from stream_nf4 import StreamNF4
from fast_tile import CStream,Decoder
from s1_geometry import make,measure,error
def med(x):return statistics.median(x)
def bit(a,b):return torch.equal(a.view(torch.int32),b.view(torch.int32))
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_float32_matmul_precision('highest');d=Decoder()
    rows=[]
    for r,w in ((3072,3072),(10752,3072),(3072,10752)):
        l=make(r,w,921+r+w);dense=l.dense()
        arms={'native':l,'dense':lambda x:F.linear(x,dense),'s128':StreamNF4(l,128),'s512':StreamNF4(l,512),'c128':CStream(l,128,d),'c512':CStream(l,512,d)}
        # Same exact tile bytes, decoder-only timing as secondary measure.
        lut=nf4.pair_lut(l.table);dec=[]
        for tile in (128,512):
            pairs=[]
            for j in range(5):
                out={}
                for name in ('torch','C') if j%2==0 else ('C','torch'):
                    t=time.perf_counter();cpu=time.process_time()
                    for lo in range(0,r,tile):
                        hi=min(r,lo+tile)
                        if name=='torch':v=nf4.dequantize_rows(l,lo,hi,torch.float32,lut)
                        else:v=d.tile(l,lo,hi,validated=True)
                    out[name]={'seconds':time.perf_counter()-t,'cpu':time.process_time()-cpu}
                pairs.append(out)
            for lo in range(0,r,tile):
                hi=min(r,lo+tile);assert bit(d.tile(l,lo,hi,validated=True),nf4.dequantize_rows(l,lo,hi,torch.float32,lut))
            dec.append(dict(tile=tile,median_speed=med([z['torch']['seconds']/z['C']['seconds'] for z in pairs]),pairs=pairs))
        for b in (1,64):
            rng=torch.Generator().manual_seed(r+w+b);x=torch.randn(b,w,generator=rng)*.05;g=torch.randn(b,r,generator=rng)*.05
            ref={name:measure(f,x,g) for name,f in arms.items()}
            for t in (128,512):
                assert bit(ref[f's{t}'][0],ref[f'c{t}'][0]) and bit(ref[f's{t}'][1],ref[f'c{t}'][1]),'exact arithmetic mismatch'
            times=[]
            for j in range(5):
                names=list(arms);names=names[j%len(names):]+names[:j%len(names)]
                if j%2:names.reverse()
                out={}
                for name in names:
                    _,_,wall,cpu=measure(arms[name],x,g);out[name]=dict(seconds=wall,cpu=cpu)
                times.append(out)
            row=dict(r=r,w=w,b=b,mode=d.mode,bit_exact=True,output_error=error(ref['native'][0],ref['c128'][0]),vjp_error=error(ref['native'][1],ref['c128'][1]),ms={name:1000*med([z[name]['seconds'] for z in times]) for name in arms},c128_vs_s128=med([z['s128']['seconds']/z['c128']['seconds'] for z in times]),c512_vs_s512=med([z['s512']['seconds']/z['c512']['seconds'] for z in times]),c128_vs_native=med([z['native']['seconds']/z['c128']['seconds'] for z in times]),c128_vs_dense=med([z['dense']['seconds']/z['c128']['seconds'] for z in times]),pairs=times,decode=dec)
            rows.append(row);print(json.dumps({k:v for k,v in row.items() if k not in ('pairs','decode')},allow_nan=False),flush=True)
        del l,dense,arms,ref
    r=dict(scope='isolated random NF4 projection forward+input VJP; no actual large model',rows=rows,go=all(z['c128_vs_s128']>=1.10 for z in rows if z['b']==64))
    with a.out.open('x') as f:json.dump(r,f,indent=2,allow_nan=False)
    print('GO',r['go'],flush=True)
if __name__=='__main__':main()

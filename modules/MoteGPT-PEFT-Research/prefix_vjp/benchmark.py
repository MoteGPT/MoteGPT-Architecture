"""Preregistered paired CPU study, native Tiny full training step, not Pilot20."""
from run_utils import *
import argparse,csv,dataclasses,statistics,platform,resource

GEOMETRIES=[
 dict(name='lora_shared512_4_m1',peft='lora',p=512,b=4,micro=1,unique=False),
 dict(name='lora_shared768_8_m1',peft='lora',p=768,b=8,micro=1,unique=False),
 dict(name='qlora_shared512_4_m1',peft='qlora',p=512,b=4,micro=1,unique=False),
 dict(name='qlora_shared768_8_m1',peft='qlora',p=768,b=8,micro=1,unique=False),
 dict(name='lora_unique512_4_m1',peft='lora',p=512,b=4,micro=1,unique=True),
 dict(name='qlora_unique512_4_m1',peft='qlora',p=512,b=4,micro=1,unique=True),
 dict(name='lora_shared768_8_m8',peft='lora',p=768,b=8,micro=8,unique=False),
]
SEEDS=(841,849)
STEPS=5

def percentile(data,p):
    ordered=sorted(data);r=(len(ordered)-1)*p;lo=int(r);hi=min(lo+1,len(ordered)-1)
    return ordered[lo]+(r-lo)*(ordered[hi]-ordered[lo])

def summary(steps):
    selected=[r for r in steps if not r['warmup']];out={}
    for g in GEOMETRIES:
        name=g['name'];rr=[r for r in selected if r['case']==name]
        if not rr:continue
        med=statistics.median(r['wall_ratio'] for r in rr);cp=statistics.median(r['cpu_ratio'] for r in rr)
        seeds={str(seed):dict(wall_ratio=statistics.median(r['wall_ratio'] for r in rr if r['seed']==seed),cpu_ratio=statistics.median(r['cpu_ratio'] for r in rr if r['seed']==seed),n=sum(r['seed']==seed for r in rr)) for seed in SEEDS if any(r['seed']==seed for r in rr)}
        out[name]=dict(**g,n=len(rr),median_wall_ratio=med,median_cpu_ratio=cp,wall_p25_p75=[percentile([r['wall_ratio'] for r in rr],q) for q in (.25,.75)],wall_sum_ratio=sum(r['base_wall'] for r in rr)/sum(r['candidate_wall'] for r in rr),seed_medians=seeds,base_median_s=statistics.median(r['base_wall'] for r in rr),candidate_median_s=statistics.median(r['candidate_wall'] for r in rr),input_ids_per_arm=sum(r['input_ids'] for r in rr),targets_per_arm=sum(r['targets'] for r in rr),max_loss_abs=max(r['correctness']['loss_abs'] for r in rr),max_grad=max(r['correctness']['max_grad'] for r in rr),max_relative_grad=max(r['correctness']['rel_grad'] for r in rr),max_weight=max(r['correctness']['max_weight'] for r in rr),max_adam=max(r['correctness']['max_adam'] for r in rr),peak_cut_bytes=max(r['stats']['tape_bytes'] for r in rr),peak_adjoint_bytes=max(r['stats']['adjoint_bytes'] for r in rr),speed_gate=(not g['unique'] and len(seeds)==2 and all(s['wall_ratio']>=1.10 and s['cpu_ratio']>=1.10 for s in seeds.values())))
    return out

def main():
    a=argparse.ArgumentParser();a.add_argument('--out',required=True,type=Path);a.add_argument('--quick',action='store_true');a.add_argument('--cases',nargs='+',choices=[g['name'] for g in GEOMETRIES]);args=a.parse_args()
    args.out.mkdir(parents=False,exist_ok=False)
    rows_out=[]
    code_sha256=hashlib.sha256(Path(p.__file__).read_bytes()).hexdigest()
    # Fix geometry/seed/budget before collecting any measured steps.
    configs=GEOMETRIES[:2] if args.quick else GEOMETRIES
    if args.cases:configs=[g for g in configs if g['name'] in set(args.cases)]
    if not configs:raise ValueError('No cases selected')
    n=2 if args.quick else STEPS
    with (args.out/'raw.jsonl').open('x') as raw:
        for g in configs:
            for sd in SEEDS:
                left=state(seed=sd,mode=g['peft'],micro=g['micro']);right=state(seed=sd,mode=g['peft'],micro=g['micro'])
                sha0=frozen_digest(left[0]);assert sha0==frozen_digest(right[0])
                for i in range(n+1):
                    batch=rows(g['p'],g['b'],seed=sd*100+i,unique=g['unique'])
                    rng=torch.get_rng_state()
                    if (i+sd)%2==0:
                        torch.set_rng_state(rng);x=step(left,batch,'baseline');xrng=torch.get_rng_state()
                        torch.set_rng_state(rng);y=step(right,batch,'candidate');yrng=torch.get_rng_state();order='AB'
                    else:
                        torch.set_rng_state(rng);y=step(right,batch,'candidate');yrng=torch.get_rng_state()
                        torch.set_rng_state(rng);x=step(left,batch,'baseline');xrng=torch.get_rng_state();order='BA'
                    assert torch.equal(xrng,yrng)
                    eq=gates(left,right,x,y,exact=g['unique']);assert x[0][1]==sum(len(ids)-s for ids,s in batch)
                    assert frozen_digest(left[0])==frozen_digest(right[0])==sha0
                    assert y[1].mode==('native_fallback' if g['unique'] else 'shared')
                    r=dict(profile=p.PROFILE,code_sha256=code_sha256,case=g['name'],seed=sd,step=i,warmup=(i==0),order=order,input_ids=sum(len(ids)-1 for ids,_ in batch),targets=x[0][1],base_loss=x[0][0],candidate_loss=y[0][0],base_wall=x[2],candidate_wall=y[2],base_cpu=x[3],candidate_cpu=y[3],wall_ratio=x[2]/y[2],cpu_ratio=x[3]/y[3],rng_exact=True,frozen_exact=True,correctness=eq,stats=dataclasses.asdict(y[1]))
                    raw.write(json.dumps(r,allow_nan=False)+'\n');raw.flush();rows_out.append(r)
                    print(g['name'],sd,i,round(r['wall_ratio'],3),round(r['cpu_ratio'],3),'Δ',eq['max_weight'],flush=True)
                del left,right
    meta=dict(profile=p.PROFILE,code_sha256=code_sha256,scope='native Tiny RC5 since no trained Pilot20 assets; random initialized LoRA A/B and Nexus head; synthetic lexical rows; no broad quality claim',protocol='one warmup and five alternating adjacent paired steps per seed; full native AdamW+head NLL+anchor; compare same rows and seed, 1 CPU thread, CPU FP32; candidate default OFF',source=SOURCE,torch=torch.__version__,python=platform.python_version(),platform=platform.platform(),cpu_threads=torch.get_num_threads(),thresholds=dict(loss_abs=2e-5,max_grad=2e-5,rel_grad=1e-4,max_weight=2e-5,max_adam=2e-6,minimum_speed_ratio=1.10),geometries=configs,seeds=SEEDS,steps_measured_per_seed=n,results=summary(rows_out))
    (args.out/'summary.json').write_text(json.dumps(meta,indent=2,allow_nan=False))
    with (args.out/'summary.csv').open('x',newline='') as f:
        result=list(meta['results'].values());fields=['name','peft','p','b','micro','unique','n','median_wall_ratio','median_cpu_ratio','wall_sum_ratio','base_median_s','candidate_median_s','input_ids_per_arm','targets_per_arm','max_loss_abs','max_grad','max_relative_grad','max_weight','max_adam','peak_cut_bytes','peak_adjoint_bytes','speed_gate']
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(result)
    print(json.dumps(meta['results'],indent=2),flush=True)
if __name__=='__main__':main()

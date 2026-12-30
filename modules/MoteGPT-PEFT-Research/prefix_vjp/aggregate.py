"""Summarize only complete preregistered case/seed blocks (stdlib)."""
import argparse,json,statistics,csv,pathlib
CASES=['lora_shared512_4_m1','lora_shared768_8_m1','qlora_shared512_4_m1','qlora_shared768_8_m1','lora_unique512_4_m1','qlora_unique512_4_m1','lora_shared768_8_m8']
SEEDS=(841,849);STEPS=5

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=pathlib.Path);args=p.parse_args();assert not args.out.exists()
    root=pathlib.Path('.');rawfiles=sorted(root.glob('study_*/raw.jsonl'));chosen={};partial=[]
    for f in rawfiles:
        data=[json.loads(line) for line in f.read_text().splitlines() if line.strip()]
        for name in CASES:
            entries=[x for x in data if x['case']==name]
            if not entries:continue
            keys={(x['seed'],x['step']) for x in entries}
            if len(entries)!=12 or keys!={(sd,i) for sd in SEEDS for i in range(STEPS+1)}:
                partial.append(dict(path=str(f),case=name,records=len(entries),reason='Incomplete, not counted'));continue
            if name in chosen:raise ValueError('Two complete case blocks, explicit choice required')
            chosen[name]=(str(f),[x for x in entries if not x['warmup']])
    output={};total_input=total_targets=0;total_steps=0;code_hashes=set();profiles=set()
    for name in CASES:
        if name not in chosen:continue
        file,r=chosen[name];med=statistics.median;assert len(r)==10
        this_profile={x['stats']['profile'] for x in r}; this_hash={x.get('code_sha256') for x in r};assert len(this_profile)==len(this_hash)==1;profiles.update(this_profile);code_hashes.update(this_hash)
        seeds={str(sd):dict(wall_ratio=med(x['wall_ratio'] for x in r if x['seed']==sd),cpu_ratio=med(x['cpu_ratio'] for x in r if x['seed']==sd)) for sd in SEEDS}
        d=dict(case=name,source=file,profile=next(iter(this_profile)),code_sha256=next(iter(this_hash)),n_pairs=len(r),median_wall_ratio=med(x['wall_ratio'] for x in r),median_cpu_ratio=med(x['cpu_ratio'] for x in r),wall_sum_ratio=sum(x['base_wall'] for x in r)/sum(x['candidate_wall'] for x in r),base_median_s=med(x['base_wall'] for x in r),candidate_median_s=med(x['candidate_wall'] for x in r),seed_medians=seeds,input_ids_per_arm=sum(x['input_ids'] for x in r),targets_per_arm=sum(x['targets'] for x in r),max_loss_abs=max(x['correctness']['loss_abs'] for x in r),max_grad=max(x['correctness']['max_grad'] for x in r),max_relative_grad=max(x['correctness']['rel_grad'] for x in r),max_weight=max(x['correctness']['max_weight'] for x in r),max_adam=max(x['correctness']['max_adam'] for x in r),peak_cut_bytes=max(x['stats']['tape_bytes'] for x in r),peak_adjoint_bytes=max(x['stats']['adjoint_bytes'] for x in r),mode=r[0]['stats']['mode'],forward_api_positions=r[0]['stats']['api_forward_positions'],backward_api_positions=r[0]['stats']['api_backward_positions'],speed_gate=('unique' not in name and all(s['wall_ratio']>=1.10 and s['cpu_ratio']>=1.10 for s in seeds.values())),all_rng_exact=all(x['rng_exact'] for x in r),all_frozen_exact=all(x['frozen_exact'] for x in r))
        output[name]=d;total_input+=d['input_ids_per_arm'];total_targets+=d['targets_per_arm'];total_steps+=len(r)
    if None not in code_hashes and (len(code_hashes)>1 or len(profiles)>1):raise ValueError('Refusing to aggregate mixed implementation fingerprints')
    payload=dict(profiles=sorted(profiles),code_sha256=sorted(x for x in code_hashes if x is not None),status='complete' if len(output)==len(CASES) else 'partial',expected_cases=CASES,completed_cases=list(output),excluded_incomplete=partial,measured_pairs=total_steps,measured_optimizer_steps=total_steps*2,measured_input_ids_per_arm=total_input,measured_targets_per_arm=total_targets,results=output)
    args.out.mkdir(exist_ok=False);(args.out/'summary.json').write_text(json.dumps(payload,indent=2,allow_nan=False))
    fields=['case','profile','code_sha256','n_pairs','median_wall_ratio','median_cpu_ratio','wall_sum_ratio','base_median_s','candidate_median_s','input_ids_per_arm','targets_per_arm','max_loss_abs','max_grad','max_relative_grad','max_weight','max_adam','peak_cut_bytes','peak_adjoint_bytes','mode','forward_api_positions','backward_api_positions','speed_gate','all_rng_exact','all_frozen_exact','source']
    with (args.out/'summary.csv').open('x',newline='') as f:w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(output.values())
    print(json.dumps(payload,indent=2),flush=True)
if __name__=='__main__':main()

"""Stronger native uncheckpointed-encoder comparison; test-only override."""
from run_utils import *
import argparse,unittest.mock as mock,resource,statistics,dataclasses
from nexus import encoder

def direct_step(st,batch):
    orig=encoder.forward;calls=[]
    def forward(net,ids,passes=2,*,checkpoint_layers=False,use_grouped=False):
        assert checkpoint_layers is True, 'Expected ordinary native PEFT checkpoint'
        calls.append(tuple(ids.shape));return orig(net,ids,passes,checkpoint_layers=False,use_grouped=use_grouped)
    with mock.patch.object(encoder,'forward',forward):r=step(st,batch,'baseline')
    assert len(calls)==1 and calls[0][0]==len(batch)
    return r,calls

def main():
    a=argparse.ArgumentParser();a.add_argument('--out',required=True,type=Path);a.add_argument('--rss-only',action='store_true');args=a.parse_args();assert not args.out.exists()
    if args.rss_only:
        left=state(seed=841,mode='lora',micro=8);batch=rows(768,8,seed=979);before=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024;x,calls=direct_step(left,batch);after=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
        args.out.write_text(json.dumps(dict(profile='native_test_only_no_encoder_remat',before_peak_mib=before,after_peak_mib=after,peak_increase_mib=after-before,loss=x[0][0],targets=x[0][1],calls=calls),indent=2));return
    args.out.mkdir(exist_ok=False);data=[]
    with (args.out/'raw.jsonl').open('x') as raw:
      for sd in (841,849):
        left=state(seed=sd,mode='lora',micro=8);right=state(seed=sd,mode='lora',micro=8);frozen=frozen_digest(left[0]);assert frozen==frozen_digest(right[0])
        for i in range(4):
            batch=rows(768,8,seed=sd*100+i);rng=torch.get_rng_state()
            if i%2==0:
                x,calls=direct_step(left,batch);arng=torch.get_rng_state();torch.set_rng_state(rng);y=step(right,batch,'candidate');brng=torch.get_rng_state();order='AB'
            else:
                y=step(right,batch,'candidate');brng=torch.get_rng_state();torch.set_rng_state(rng);x,calls=direct_step(left,batch);arng=torch.get_rng_state();order='BA'
            assert torch.equal(arng,brng) and frozen_digest(left[0])==frozen_digest(right[0])==frozen
            eq=gates(left,right,x,y);r=dict(seed=sd,step=i,warmup=i==0,order=order,input_ids=sum(len(ids)-1 for ids,_ in batch),targets=x[0][1],base_wall=x[2],candidate_wall=y[2],wall_ratio=x[2]/y[2],cpu_ratio=x[3]/y[3],base_no_remat_calls=calls,correctness=eq,stats=dataclasses.asdict(y[1]));data.append(r);raw.write(json.dumps(r,allow_nan=False)+'\n');raw.flush();print(sd,i,r['wall_ratio'],eq['max_weight'],flush=True)
    rr=[z for z in data if not z['warmup']];med=statistics.median
    args.out.joinpath('summary.json').write_text(json.dumps(dict(profile=p.PROFILE,code_sha256=hashlib.sha256(Path(p.__file__).read_bytes()).hexdigest(),scope='Test-only override of native encoder.forward checkpoint_layers=False, otherwise ordinary PEFT AdamW. LoRA p768 B8 micro8; 2 seeds x 3 measured pairs. Not production.',n_pairs=len(rr),input_ids_per_arm=sum(z['input_ids'] for z in rr),assistant_targets_per_arm=sum(z['targets'] for z in rr),base_median_s=med(z['base_wall'] for z in rr),candidate_median_s=med(z['candidate_wall'] for z in rr),median_wall_ratio=med(z['wall_ratio'] for z in rr),median_cpu_ratio=med(z['cpu_ratio'] for z in rr),seeds={str(sd):med(z['wall_ratio'] for z in rr if z['seed']==sd) for sd in (841,849)},max_loss_abs=max(z['correctness']['loss_abs'] for z in rr),max_grad=max(z['correctness']['max_grad'] for z in rr),max_weight=max(z['correctness']['max_weight'] for z in rr)),indent=2,allow_nan=False))
if __name__=='__main__':main()

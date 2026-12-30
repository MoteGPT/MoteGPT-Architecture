"""Verify the full V3/F geometry without saving or deploying random weights."""
import argparse
import json
import time
import torch

from .ablation import OUT,low_priority
from .network import MoteV3,desktop_config
from .long_loss import sequence

@torch.inference_mode()
def run(rest):
    low_priority()
    torch.manual_seed(715004)
    cfg=desktop_config()
    m=MoteV3(cfg).eval()
    total=sum(p.numel() for p in m.parameters())
    assert total==cfg.parameters_formula()+cfg.d+cfg.layers
    x,digest=sequence(12311463,65536,'cpu')
    ids=x[:,:-1]
    direct,_=m(ids[:,:720],last_only=True)
    state=None
    for part in ids[:,:720].split(128,1):
        output,state=m(part,state,use_cache=True,last_only=True)
    torch.testing.assert_close(direct,output,atol=.00002,rtol=.0001)
    error=float((direct-output).abs().max())
    state=None
    start=time.monotonic()
    work=0.
    log=[]
    for part in ids.split(256,1):
        if (OUT/'PAUSE_FULL').exists():raise SystemExit('Paused by marker')
        begin=time.monotonic()
        tail,state=m(part,state,use_cache=True,last_only=True)
        if not torch.isfinite(tail).all():raise FloatingPointError('Nonfinite result')
        if state.seen%8192==0:
            allocated=sum(t.untyped_storage().nbytes() for pair in state.layers for t in pair)
            assert allocated==cfg.kv_planned_bytes(state.seen,element_bytes=4)
            log.append(dict(seen=state.seen,kv_mib=allocated/2**20,seconds=time.monotonic()-start))
            print(log[-1],flush=True)
        step=time.monotonic()-begin
        work+=step
        time.sleep(step*rest)
    assert state.seen==65536
    try:m(x[:,-1:],state,use_cache=True)
    except ValueError as exc:
        if 'budget' not in str(exc):raise
    else:raise AssertionError('Capacity not enforced')
    summary=dict(config=vars(cfg),parameters=total,training='none',weight_seed=715004,input_sha256=digest,step_error=error,
                 elapsed=time.monotonic()-start,active=work,expected_bf16_kv_mib=cfg.kv_planned_bytes(65536)/2**20,log=log)
    (OUT/'full_f_cpu.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    print(total,'parameters, passed',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--rest',type=float,default=.95)
    args=p.parse_args()
    run(args.rest)

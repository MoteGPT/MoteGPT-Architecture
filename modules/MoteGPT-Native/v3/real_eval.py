"""Natural-length, one-at-a-time CUDA replay checks on development prompts."""
import time
import json
import statistics
import argparse
import torch

from v25.architecture import load_reviewed,Engine25,Profile,TOKEN
from v2.eval_integrity import load_split
from .graph import DecodeGraph
from .stream import format_prompt
from .ablation import OUT

def norm(s):
    return s.strip().casefold().rstrip(' .!')

def run(a):
    rows=load_split('dev')
    m=load_reviewed('cuda')
    if a.weights=='day-best':
        from .selected import apply_best
        apply_best(m)
    engines=dict(portable=Engine25(m,Profile.portable()),native=Engine25(m,Profile()),graph=DecodeGraph(m))
    keys=list(engines)
    data=[]
    for e in engines.values():e.generate_ids(format_prompt('Добрый день!'),limit=12)
    for i,example in enumerate(rows):
        seq=format_prompt(example['q'],example.get('context',''))
        item={'index':i,'group':example['group'],'length':len(seq)}
        for name in keys[i%3:]+keys[:i%3]:
            torch.cuda.synchronize()
            start=time.perf_counter()
            ids=engines[name].generate_ids(seq,limit=12)
            torch.cuda.synchronize()
            sec=time.perf_counter()-start
            item[name]=dict(msec=1000*sec,ids=ids,correct=norm(TOKEN.decode(ids))==norm(example['a']))
            if a.rest:time.sleep(a.rest*sec)
        data.append(item)
    metrics={}
    for name in keys:
        metrics[name]=dict(exact=sum(r[name]['correct'] for r in data),
            agreements_with_graph=sum(r[name]['ids']==r['graph']['ids'] for r in data),
            fixed=sum((not r[name]['correct']) and r['graph']['correct'] for r in data),
            lost=sum(r[name]['correct'] and not r['graph']['correct'] for r in data),
            median_ms=statistics.median(r[name]['msec'] for r in data),
            seconds=sum(r[name]['msec'] for r in data)*.001)
    result=dict(n=len(data),metrics=metrics,rows=data,weights=a.weights)
    path=OUT/f'real_{a.weights}_{a.tag}.json'
    path.write_text(json.dumps(result,indent=2),encoding='utf8')
    print(metrics,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--weights',choices=('reviewed','day-best'),default='reviewed')
    p.add_argument('--rest',type=float,default=1.5)
    p.add_argument('--tag',default='cuda')
    run(p.parse_args())

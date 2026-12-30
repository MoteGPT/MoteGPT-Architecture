"""Compare identical fixed-size requests on the same weights and device."""
from __future__ import annotations
import argparse, gc, json, statistics, time
from pathlib import Path
import torch
from v25.architecture import load_reviewed, Engine25, Profile, STOP
from .graph import DecodeGraph
from .ablation import low_priority, OUT
from .long_probe import make

def answer(tokens):
    return tokens[:next((i for i,t in enumerate(tokens) if t in STOP),len(tokens))]

@torch.inference_mode()
def measure(engine,ids,budget,is_graph):
    if engine.device.type=='cuda':
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    tokens=[]
    start=time.perf_counter()
    if is_graph:
        with engine.request(ids,budget):
            for j in range(budget):
                if j:engine.advance()
                tokens.append(int(engine.token.item()))
                if j==0:first=time.perf_counter()
            stop=time.perf_counter()
    else:
        with engine.autocast():
            req,x=engine.begin(ids,budget,2)
            for j in range(budget):
                x=engine.model.head(req.step(x)[:,-1]).argmax(-1)[:,None]
                tokens.append(int(x.item()))
                if j==0:first=time.perf_counter()
            stop=time.perf_counter()
    return dict(first_ms=(first-start)*1000,decode_tps=(budget-1)/(stop-first),
                seconds=stop-start,end_to_end=time.perf_counter()-start,tokens=tokens,
                peak_mib=torch.cuda.max_memory_allocated()/2**20 if engine.device.type=='cuda' else None)

def benchmark(device,lengths,trials,output,tag,rest):
    if device=='cpu':low_priority()
    torch.manual_seed(571)
    model=load_reviewed(device)
    engines={'V25':Engine25(model,Profile.portable()),'V25_native':Engine25(model,Profile())}
    t0=time.perf_counter()
    graph=DecodeGraph(model,capacity=max(lengths)+output)
    engines['V3_replay' if graph.graph is not None else 'V3_cpu']=graph
    build_sec=time.perf_counter()-t0
    data={'device':device,'graph':graph.graph is not None,'build_seconds':build_sec,'output':output,
          'trials':trials,'rows':[],'gpu':torch.cuda.get_device_name() if device=='cuda' else None}
    path=OUT/f'graph_{tag}.json'
    names=list(engines)
    for n in lengths:
        records={k:[] for k in names}
        # Verify exact prefixes, including the first token following ring wraps.
        for r in range(trials+1):
            ids,_=make(n,.52,57291+r)
            for name in names[r%3:]+names[:r%3]:
                engine=engines[name]
                sample=measure(engine,ids,output,engine is graph)
                if r:records[name].append(sample)
                if rest:time.sleep(sample['end_to_end']*rest)
        summary={}
        for name,rows in records.items():
            complete=sum(x['tokens']==y['tokens'] for x,y in zip(rows,records['V25']))
            first_equal=sum(x['tokens'][0]==y['tokens'][0] for x,y in zip(rows,records['V25']))
            summary[name]=dict(median_tps=statistics.median(x['decode_tps'] for x in rows),
                native_equal=sum(x['tokens']==y['tokens'] for x,y in zip(rows,records['V25_native'])),
                answer_equal=sum(answer(x['tokens'])==answer(y['tokens']) for x,y in zip(rows,records['V25'])),
                native_answer_equal=sum(answer(x['tokens'])==answer(y['tokens']) for x,y in zip(rows,records['V25_native'])),
                median_first_ms=statistics.median(x['first_ms'] for x in rows),
                median_e2e=statistics.median(x['end_to_end'] for x in rows),
                complete=complete,first_equal=first_equal)
        ratio=summary[names[-1]]['median_tps']/max(summary[k]['median_tps'] for k in names[:2])
        data['rows'].append(dict(n=n,speedup_vs_faster=ratio,summary=summary,raw=records))
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(data,indent=2),encoding='utf8')
        tmp.replace(path)
        print(n,[(k,round(v['median_tps'],1),v['complete'],v['answer_equal']) for k,v in summary.items()],round(ratio,2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--lengths',type=int,nargs='+',default=[128,255,511,1024,1984])
    p.add_argument('--trials',type=int,default=5)
    p.add_argument('--output',type=int,default=48)
    p.add_argument('--tag',default='run')
    p.add_argument('--rest',type=float,default=0.)
    a=p.parse_args()
    benchmark(a.device,a.lengths,a.trials,a.output,a.tag,a.rest)

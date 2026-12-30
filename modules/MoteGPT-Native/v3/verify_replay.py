"""Independent fixed-token agreement test. No timings reused for speed claims."""
import argparse
import json
import random
import time
import torch

from .ablation import OUT
from .benchmark import answer,measure
from .graph import DecodeGraph
from .long_probe import make
from v25.architecture import load_reviewed,Engine25,Profile

def verify(args):
    m=load_reviewed('cuda')
    if args.weights=='day-best':
        from .selected import apply_best
        apply_best(m)
    rng=random.Random(920819)
    lengths=[32,41,63,64,127,129,231,247,254,256,257,479,499,510,512,513,604,767,
             768,769,929,1023,1024,1201,1440,1536,1781,1791,1881,1985,2000]
    lengths.extend(rng.sample(range(48,2000),25))
    rng.shuffle(lengths)
    result=[]
    reference=Engine25(m,Profile.portable())
    graph=DecodeGraph(m)
    for i,n in enumerate(lengths):
        ids,_=make(max(n,64),rng.uniform(.09,.91),rng.randrange(10000,999999999))
        ids=ids[:1]+ids[1-n:]
        left=measure(reference,ids,48,False)
        time.sleep(left['end_to_end']*args.rest)
        right=measure(graph,ids,48,True)
        time.sleep(right['end_to_end']*args.rest)
        ref,trial=left['tokens'],right['tokens']
        first=next((j for j in range(48) if ref[j]!=trial[j]),48)
        result.append(dict(index=i,n=n,reference=ref,replay=trial,prefix=first,answer=answer(ref)==answer(trial)))
    data=dict(weights=args.weights,total=len(result),full=sum(r['prefix']==48 for r in result),
              natural=sum(r['answer'] for r in result),seed=920819,items=result)
    path=OUT/f'verify_{args.weights}_{args.tag}.json'
    path.write_text(json.dumps(data,indent=2),encoding='utf8')
    print({k:v for k,v in data.items() if k!='items'})
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--weights',choices=('reviewed','day-best'),default='reviewed')
    p.add_argument('--rest',type=float,default=1.5)
    p.add_argument('--tag',default='cuda4')
    verify(p.parse_args())

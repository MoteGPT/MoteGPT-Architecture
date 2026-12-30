"""Blind runs for the separate pointer expert, including unfamiliar record layouts."""
from collections import Counter
import ctypes
import os
import json
from pathlib import Path
import random
import time
import torch
from v2.tokenizer_v2 import load_tokenizer
from .pointer import extract,load,SOURCE
from .retrieval_trial import cases

def varied(seed,style):
    r=random.Random(731222+seed)
    names=['индекс','остаток','этаж','балл'] if seed%2 else ['zip','balance','floor','score']
    field=r.choice(names)
    wanted=r.randint(0,39)
    rows=[]
    for j in range(40):
        key='ALPHA-'+str(30100+j)
        fields=r.sample(names,4)
        if style=='absent' and j==wanted:fields.remove(field)
        vals={name:str(r.randint(1,9999)).zfill(4) for name in fields}
        if j==wanted:
            q=f'Уточни {field} для {key}.' if seed%2 else f'For {key}, can you give the {field}?'
            truth=vals.get(field)
        parts=[k+r.choice([' = ',': ',' '])+v for k,v in vals.items()]
        if style=='duplicate' and j==wanted:
            parts.append(field+' = '+str(int(truth)+1))
            truth=None
        body=', '.join(parts)
        rows.append(f'{body} for ticket {key}.' if style=='reverse' else f'Точка {key} — {body}.')
    return '\n'.join(rows),q,truth

def main():
    if os.name=='nt':ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1),0x4000)
    torch.set_num_threads(1)
    reader=load()
    tok=load_tokenizer()
    stats={}
    errors=[]
    def measure(text,q,truth,tag,idx):
        t=time.perf_counter()
        hit=extract(reader,text,q)
        d=stats.setdefault(tag,Counter())
        d['n']+=1
        d['elapsed_ms']+=round(1000*(time.perf_counter()-t),2)
        if truth is not None:
            d['expected']+=1
            if hit.answer==truth and truth in hit.quote and hit.quote in text.splitlines()[hit.line-1]:
                d['correct']+=1
                return
            if hit.answer:d['wrong']+=1
            else:d['missed']+=1
        else:
            d['negative']+=1
            if not hit.answer:
                d['abstained']+=1
                return
            d['false_positive']+=1
        if len(errors)<50:errors.append(dict(tag=tag,idx=idx,q=q,expected=truth,predicted=hit.answer,quote=hit.quote,status=hit.status))
    for size in (1024,4096,16384,64000):
        for i in range(200):
            t=time.perf_counter()
            mode=('found','found','distract','missing','conflict')[i%5]
            text,q,row,truth=cases(tok,size,171991+i+size*10,mode)
            measure(text,q,truth if mode in ('found','distract') else None,str(size),i)
            time.sleep(.8*(time.perf_counter()-t))
        print(size,stats[str(size)],flush=True)
    for tag in ('forward','reverse','absent','duplicate'):
        for i in range(250):
            text,q,truth=varied(i,tag)
            measure(text,q,truth,tag,i)
        print(tag,stats[tag],flush=True)
    result={'hash':json.loads(SOURCE.with_suffix('.json').read_text())['sha256'],'stats':stats,'sample_errors':errors}
    (Path(__file__).parent/'results'/'pointer_trial.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
if __name__=='__main__':main()

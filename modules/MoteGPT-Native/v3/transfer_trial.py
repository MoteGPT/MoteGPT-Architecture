"""Same-document evaluation for the decoder, a neural pointer and rule-based lookup.

All modes receive the same UTF-8 document and question. The decoder uses no tool.
Only the direct mode processes all token positions inside self-attention.
"""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import torch

from .ablation import low_priority,OUT
from .evidence import Document
from .pointer import extract,load
from .stream import TOKEN,format_prompt,StreamEngine
from v25.architecture import load_reviewed

def document(length,where,seed):
    r=random.Random(seed)
    qkey=f'FP-{r.randrange(10000,30000)}'
    expected=str(r.randrange(14000,98000))
    question=f'Укажи код поставки {qkey}. Только число.'
    def record(key,value):
        return f'Поставка {key}. Код: {value}. Индекс: {r.randrange(100000,999999)}.\n'
    gold=record(qkey,expected)
    target=length-16
    limit=target-len(format_prompt(question))-2
    tokens=len(TOKEN.encode(gold).ids)
    rows=[]
    for key in r.sample(range(30000,99000),length//10+50):
        value=str(r.randrange(14000,98000))
        if value==expected:continue
        row=record('FP-'+str(key),value)
        size=len(TOKEN.encode(row).ids)
        if tokens+size>limit:break
        rows.append(row)
        tokens+=size
    index=int(len(rows)*where)
    rows.insert(index,gold)
    text=''.join(rows)
    ids=format_prompt(question,text)
    if not target-96<=len(ids)<=target:raise ValueError((len(ids),target))
    return text,question,index+1,expected,ids

def run(a):
    if a.device=='cpu':low_priority()
    torch.set_num_threads(1)
    m=load_reviewed(a.device)
    if a.weights=='day-best':
        from .selected import apply_best
        apply_best(m)
    decoder=StreamEngine(m,method='mixed')
    pointer=load()
    path=OUT/f'position_{a.device}_{a.weights}_{a.tag}.jsonl'
    with path.open('x',encoding='utf8',buffering=1) as out:
        for length in a.lengths:
            for pos in (.1,.5,.9):
                text,q,line,want,ids=document(length,pos,a.seed)
                doc=Document(text)
                answer=doc.lookup(q)
                z=extract(pointer,text,q)
                if a.device=='cuda':
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                start=last=time.perf_counter()
                def pacing(n):
                    nonlocal last
                    if a.rest and a.device=='cpu':
                        time.sleep((time.perf_counter()-last)*a.rest)
                        last=time.perf_counter()
                    if (OUT/'PAUSE_POSITION').exists():raise SystemExit('Paused by marker')
                output=TOKEN.decode(decoder.generate_ids(ids,limit=16,progress=pacing)).strip()
                item=dict(seed=a.seed,capacity=length,prompt_tokens=len(ids),position=pos,
                   input_sha=hashlib.sha256((text+q).encode()).hexdigest(),expected=want,line=line,
                   raw=output,raw_ok=output==want,pointer=z.answer,pointer_ok=z.answer==want and z.line==line,
                   lookup=answer.value,lookup_ok=answer.value==want and answer.sources[0].line==line,
                   seconds=time.perf_counter()-start,device=a.device,weights=a.weights,
                   peak_mib=torch.cuda.max_memory_allocated()/2**20 if a.device=='cuda' else None)
                print(json.dumps(item,ensure_ascii=False),file=out)
                print(length,pos,len(ids),repr(output),item['raw_ok'],item['pointer_ok'],item['lookup_ok'],
                      round(item['seconds'],1),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--lengths',type=int,nargs='+',default=[2048,8192,32768,65536])
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    p.add_argument('--weights',choices=('reviewed','day-best'),default='reviewed')
    p.add_argument('--seed',type=int,default=7201191)
    p.add_argument('--rest',type=float,default=.70)
    p.add_argument('--tag',default='matched')
    run(p.parse_args())

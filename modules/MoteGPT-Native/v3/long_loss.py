"""Paired validation on identical targets, 2K reset control vs complete causal history."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from .ablation import DATA,OUT,low_priority
from .stream import StreamingRequest,Engine25,Profile,MAX_POSITIONS,ORIGINAL
from v25.architecture import load_reviewed
from v2.tokenizer_v2 import TOKENIZER_SHA256

def sequence(offset,length,device):
    if hashlib.sha256((DATA/'tokenizer.json').read_bytes()).hexdigest()!=TOKENIZER_SHA256:
        raise ValueError('Tokenizer fingerprint')
    corpus=np.memmap(DATA/'val.bin',mode='r',dtype='<u2')
    if not 0<=offset<len(corpus)-length:raise ValueError('Invalid validation range')
    raw=corpus[offset:offset+length+1]
    h=hashlib.sha256(raw.tobytes()).hexdigest()
    return torch.as_tensor(raw.astype(np.int64),device=device)[None],h

@torch.inference_mode()
def measure(m,t,method,rest,progress):
    engine=Engine25(m,Profile())
    cuda=t.is_cuda
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    length=t.size(1)-1
    short=method=='reset'
    req=None
    start=time.perf_counter()
    last=start
    blocks=[]
    def pacing(pos):
        nonlocal last
        if not cuda and rest:
            dt=time.perf_counter()-last
            time.sleep(rest*dt)
            last=time.perf_counter()
        if (OUT/'PAUSE_LONG_LOSS').exists():raise SystemExit('Paused by marker')
    with engine.autocast():
        for end in range(ORIGINAL,length+1,ORIGINAL):
            if short or req is None:
                req=StreamingRequest(m,ORIGINAL if short else length,2,'native' if short else method,engine.bank)
            h=req.feed(t[:,end-ORIGINAL:end],last_only=False,progress=pacing)
            # Last 512 targets in each block. Every target has >=1536 previous
            # input tokens even in the control. No document filtering.
            losses=[]
            hits=0
            for i in range(-512,0,128):
                logits=m.head(h[:,ORIGINAL+i:ORIGINAL+i+128]).float().squeeze(0)
                y=t[0,end+i+1:end+i+129]
                losses.append(F.cross_entropy(logits,y,reduction='none'))
                hits+=int((logits.argmax(-1)==y).sum().item())
            loss=torch.cat(losses)
            if loss.numel()!=512 or not torch.isfinite(loss).all():raise FloatingPointError('Bad loss')
            blocks.append(dict(end=end,n=512,loss=loss.mean().item(),correct=hits))
            if end%16384==0:progress(method,end,blocks[-1])
    return dict(method=method,loss=sum(b['loss'] for b in blocks)/len(blocks),
                correct=sum(b['correct'] for b in blocks),targets=len(blocks)*512,
                cache_mib=req.kv_bytes/2**20,seconds=time.perf_counter()-start,blocks=blocks,
                peak_mib=torch.cuda.max_memory_allocated()/2**20 if cuda else None)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--offsets',nargs='+',type=int,default=[9709313,21238731])
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    p.add_argument('--weights',choices=('reviewed','day-best'),default='reviewed')
    p.add_argument('--length',type=int,default=MAX_POSITIONS)
    p.add_argument('--rest',type=float,default=.85)
    p.add_argument('--tag',default='paired')
    p.add_argument('--methods',nargs='+',choices=('reset','mixed','hybrid','native','linear'),
                   default=['reset','mixed','hybrid','native','linear'])
    a=p.parse_args()
    if not 0<a.length<=MAX_POSITIONS or a.length%ORIGINAL:raise ValueError('Need whole blocks of 2048')
    if a.device=='cpu':low_priority()
    m=load_reviewed(a.device)
    if a.weights=='day-best':
        from .selected import apply_best
        apply_best(m)
    path=OUT/f'loss_{a.device}_{a.weights}_{a.tag}.jsonl'
    with path.open('x',encoding='utf8',buffering=1) as f:
        for index in a.offsets:
            x,stamp=sequence(index,a.length,a.device)
            for method in a.methods:
                record=measure(m,x,method,a.rest,lambda *log:print(*log,flush=True))
                record.update(offset=index,sha256=stamp,length=a.length,device=a.device,weights=a.weights)
                print(json.dumps(record,allow_nan=False),file=f)
                print(index,method,record['loss'],record['correct'],round(record['seconds'],1),flush=True)

if __name__=='__main__':main()

"""MoteV3 numerical pointer expert. A local neural extractor, not text generation.

Numbers are copied from the supplied source. The encoder sees symbolic lexical
features and equality with the question's key, never the numerical answer itself.
No arbitrary Python, command or document instruction is executed.
"""
from pathlib import Path
import re
from dataclasses import dataclass
import torch
from torch import nn
import torch.nn.functional as F
from .evidence import ID, clean, CONTROL, MAX_BYTES

WORDS=re.compile(r'[^\W_]+(?:[-_][^\W_]+)*|[.?!:;=|,\n]',re.UNICODE)
FIELDS={'код':'code','code':'code','индекс':'zip','zip':'zip','pin':'pin','значение':'value','value':'value',
        'этаж':'floor','floor':'floor','балл':'score','score':'score','остаток':'balance','balance':'balance'}
SOURCE=Path(__file__).parent/'results'/'pointer.pt'
FEATURES=9
# 0 padding, 1 copy candidate, 2 requested entity key, 3 requested attribute,
# 4 other attribute, 5 field delimiter, 6 line or record delimiter, 7 intervening word, 8 period.
CANDIDATE=1
KEY=2
QUERY=3
OTHER=4
RECORD=6

class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp=nn.Embedding(FEATURES,24,padding_idx=0)
        self.stack=nn.ModuleList(nn.Conv1d(24,24,3,dilation=d,padding=d) for d in (1,1,2,4,8,2))
        self.output=nn.Conv1d(24,1,1)

    def forward(self,x):
        z=self.inp(x).transpose(1,2)
        for conv in self.stack:z=z+F.silu(conv(z))
        scores=self.output(z).squeeze(1).masked_fill(x!=CANDIDATE,-100.)
        # Column zero means abstain. A variable number of candidates may compete.
        return torch.cat((scores.new_zeros((x.size(0),1)),scores),dim=1)

def features(text,key,field):
    ids=[]
    spans=[]
    for match in WORDS.finditer(text):
        word=clean(match.group())
        if word==key:code=KEY
        elif ID.fullmatch(word):code=CANDIDATE
        elif word in FIELDS:code=QUERY if FIELDS[word]==field else OTHER
        elif word in ':=,':code=5
        elif word in '\n;|':code=RECORD
        elif word in '.!?':code=8
        else:code=7
        ids.append(code)
        spans.append(match.span())
        if len(ids)>220000:raise ValueError('Too many lexical tokens')
    return ids,spans

@dataclass(frozen=True)
class Result:
    answer:str
    status:str
    confidence:float
    quote:str=''
    line:int=0

@torch.inference_mode()
def extract(reader,text,question,threshold=.90):
    if not text or len(text.encode('utf-8'))>MAX_BYTES or CONTROL.search(text):raise ValueError('Invalid input text')
    if not question or len(question)>16000:raise ValueError('Invalid question')
    query=clean(question)
    fields={FIELDS[t] for t in WORDS.findall(query) if t in FIELDS}
    keys=set(ID.findall(query))
    if len(fields)!=1 or len(keys)!=1:return Result('','unsupported',0.)
    field,key=fields.pop(),keys.pop()
    ids,spans=features(text,key,field)
    if ids.count(KEY)==0 or QUERY not in ids:return Result('','missing',0.)
    if ids.count(KEY)!=1:return Result('','ambiguous',0.)
    pos=ids.index(KEY)
    # Finite receptive field. Outside this region a logit has no dependency
    # on the only query key, so it cannot certify a match for the entity.
    lo=max(0,pos-40)
    hi=min(len(ids),pos+41)
    local=ids[lo:hi]
    if QUERY not in local:return Result('','missing',0.)
    logits=reader(torch.tensor([local],dtype=torch.long))[0]
    for j in range(len(local)):
        if abs(lo+j-pos)>18:logits[j+1]=-100.
    probs=logits.softmax(0)
    conf,index=probs.max(0)
    if not index or float(conf)<threshold:return Result('','uncertain',float(conf))
    answer_idx=int(index)-1+lo
    if ids[answer_idx]!=CANDIDATE:raise RuntimeError('Invalid pointer')
    a,b=spans[answer_idx]
    key_start,key_end=spans[pos]
    # The source line itself must contain a supported target field and key.
    start=text.rfind('\n',0,a)+1
    end=text.find('\n',b)
    if end<0:end=len(text)
    if not start<=key_start<key_end<=end:return Result('','uncertain',float(conf))
    left=max(start,min(a,key_start)-55)
    right=min(end,max(b,key_end)+55)
    if not text[a:b].isdecimal():
        return Result('','uncertain',float(conf))
    if sum(FIELDS.get(clean(w))==field for w in WORDS.findall(text[start:end]))!=1:
        return Result('','ambiguous',float(conf))
    if not any(FIELDS.get(clean(w))==field for w in WORDS.findall(text[left:right])):
        return Result('','uncertain',float(conf))
    return Result(text[a:b],'found',float(conf),text[left:right],text.count('\n',0,a)+1)

def load():
    import hashlib,json
    receipt=json.loads(SOURCE.with_suffix('.json').read_text(encoding='utf8'))
    if SOURCE.resolve()!=SOURCE or not SOURCE.is_file() or SOURCE.stat().st_size>500000:raise ValueError('Bad reader path')
    with SOURCE.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=receipt['sha256']:raise ValueError('Reader hash changed')
        f.seek(0)
        state=torch.load(f,map_location='cpu',weights_only=True)
    model=Reader()
    model.load_state_dict(state,strict=True)
    return model.eval()

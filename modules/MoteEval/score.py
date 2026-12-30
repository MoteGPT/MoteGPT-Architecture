"""Offline scorer: exact strict JSON and explicitly bounded lenient content."""
import argparse,hashlib,json,math,re,statistics,unicodedata,random
from pathlib import Path
def norm(x):return unicodedata.normalize('NFC',x).casefold().replace('ё','е').strip()
def unique_object(pairs):
    out={}
    for k,v in pairs:
        if k in out:raise ValueError('duplicate key')
        out[k]=v
    return out
def parse_json(s):return json.loads(s,object_pairs_hook=unique_object,parse_constant=lambda x:(_ for _ in ()).throw(ValueError('nonfinite')))
def answer_equal(a,b):
    if type(a)!=type(b):return False
    if isinstance(b,str):return norm(a)==norm(b)
    if isinstance(b,list):return len(a)==len(b) and all(answer_equal(x,y) for x,y in zip(a,b))
    return a==b
def assess(raw,expected):
    if type(raw)!=str or len(raw)>100000:return False,False,False
    try:
        z=parse_json(raw.strip())
        if type(z)==dict and set(z)=={'answer'}:
            typed=type(z['answer']) is type(expected)
            exact=answer_equal(z['answer'],expected)
            return typed,exact,exact
    except (ValueError,TypeError,RecursionError):pass
    t=raw.strip()
    # Lenient: one complete JSON code fence, or one complete bare answer.
    m=re.fullmatch(r'\x60\x60\x60(?:json)?\s*\n?(.*?)\x60\x60\x60',t,re.S|re.I)
    if m:t=m.group(1).strip()
    t=re.sub(r'^\s*(?:ответ|answer)\s*:\s*','',t,flags=re.I)
    try:
        z=parse_json(t)
        if type(z)==dict and set(z)=={'answer'}:z=z['answer']
        return False,False,answer_equal(z,expected)
    except (ValueError,TypeError,RecursionError):
        return False,False,type(expected)==str and norm(t)==norm(expected)
def load_suite(p):
    rows=json.loads(p.read_text(encoding='utf8'));seen=set()
    for r in rows:
        if set(r)!={'id','domain','family','system','prompt','answer','eligible','source'} or type(r['id'])!=str or r['id'] in seen or type(r['eligible'])!=bool:raise ValueError('invalid suite')
        seen.add(r['id'])
    return rows
def predictions(p,suite):
    allowed={r['id'] for r in suite if r['eligible']};out={}
    with p.open(encoding='utf8') as f:
        for i,line in enumerate(f,1):
            if len(line)>200000:raise ValueError('oversize prediction row')
            r=parse_json(line)
            if type(r)!=dict or set(r)-{'id','content','latency_seconds','model','error'} or 'id' not in r or 'content' not in r or type(r['id'])!=str or r['id'] in out or r['id'] not in allowed or type(r['content'])!=str:raise ValueError('unknown/duplicate/malformed row '+str(i))
            if 'latency_seconds' in r and (type(r['latency_seconds']) not in (int,float) or not math.isfinite(r['latency_seconds']) or r['latency_seconds']<0):raise ValueError('bad latency')
            out[r['id']]=r
    return out
def score(suite,pred):
    result=[]
    for r in suite:
        if not r['eligible']:continue
        one=pred.get(r['id']);present=one is not None and not one.get('error')
        fmt,exact,content=assess(one['content'],r['answer']) if present else (False,False,False)
        result.append(dict(id=r['id'],domain=r['domain'],family=r['family'],present=bool(present),strict_format=fmt,strict_correct=exact,content_correct=content,latency_seconds=one.get('latency_seconds') if present else None))
    groups={}
    for name in ['all']+sorted(set(x['domain'] for x in result)):
        rows=[x for x in result if name=='all' or x['domain']==name];lat=[x['latency_seconds'] for x in rows if x['latency_seconds'] is not None]
        groups[name]=dict(n=len(rows),present=sum(x['present'] for x in rows),format_valid=sum(x['strict_format'] for x in rows),strict_correct=sum(x['strict_correct'] for x in rows),content_correct=sum(x['content_correct'] for x in rows),median_latency_seconds=statistics.median(lat) if lat else None)
    return dict(groups=groups,rows=result,unavailable=[r['id'] for r in suite if not r['eligible']],complete=groups['all']['present']==groups['all']['n'])
def compare(base,tuned):
    a={r['id']:r for r in base['rows']};b={r['id']:r for r in tuned['rows']}
    if a.keys()!=b.keys():raise ValueError('suite mismatch')
    valid=[k for k in a if a[k]['present'] and b[k]['present']]
    def stat(ids,field):
        gained=sum(not a[k][field] and b[k][field] for k in ids);lost=sum(a[k][field] and not b[k][field] for k in ids);n=gained+lost
        p=min(1.,2*sum(math.comb(n,i) for i in range(min(gained,lost)+1))/2**n) if n else 1.
        return dict(n=len(ids),base_correct=sum(a[k][field] for k in ids),tuned_correct=sum(b[k][field] for k in ids),gained=gained,lost=lost,delta_points=100*(gained-lost)/len(ids) if ids else None,mcnemar_exact_p=p)
    return dict(complete_pairs=len(valid)==len(a),missing_pairs=sorted(set(a)-set(valid)),strict={g:stat([k for k in valid if g=='all' or a[k]['domain']==g],'strict_correct') for g in ['all']+sorted(set(r['domain'] for r in a.values()))},content=stat(valid,'content_correct'),scope='original local diagnostic; not MERA score; no claim if incomplete pairs')
def pairing_metadata(a,b):
    pa=Path(str(a)+'.meta.json');pb=Path(str(b)+'.meta.json')
    if not pa.exists() or not pb.exists():return {'matched_config_verified':False,'reason':'sidecar missing, manually verify generation configuration'}
    x=parse_json(pa.read_text());y=parse_json(pb.read_text())
    fields=('requests_sha','temperature','max_tokens','limit','timeout','system_and_prompt')
    if any(k not in x or k not in y for k in fields) or any(x[k]!=y[k] for k in fields):raise ValueError('generation metadata differs; do not compare as paired')
    return {'matched_config_verified':True,'base_model':x.get('model'),'tuned_model':y.get('model'),'config':{k:x.get(k) for k in fields}}
def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='cmd',required=True)
    s=sub.add_parser('score');s.add_argument('--suite',type=Path,required=True);s.add_argument('--predictions',type=Path,required=True);s.add_argument('--out',type=Path,required=True)
    c=sub.add_parser('compare');c.add_argument('--suite',type=Path,required=True);c.add_argument('--base',type=Path,required=True);c.add_argument('--tuned',type=Path,required=True);c.add_argument('--out',type=Path,required=True)
    a=p.parse_args();suite=load_suite(a.suite)
    if a.cmd=='score':
        r=score(suite,predictions(a.predictions,suite));r['suite_sha']=hashlib.sha256(a.suite.read_bytes()).hexdigest();r['predictions_sha']=hashlib.sha256(a.predictions.read_bytes()).hexdigest();print(json.dumps(r['groups'],ensure_ascii=False,indent=2))
    else:
        r=compare(score(suite,predictions(a.base,suite)),score(suite,predictions(a.tuned,suite)));r['pairing_metadata']=pairing_metadata(a.base,a.tuned);r.update(suite_sha=hashlib.sha256(a.suite.read_bytes()).hexdigest(),base_sha=hashlib.sha256(a.base.read_bytes()).hexdigest(),tuned_sha=hashlib.sha256(a.tuned.read_bytes()).hexdigest());print(json.dumps(r,ensure_ascii=False,indent=2))
    with a.out.open('x') as f:json.dump(r,f,ensure_ascii=False,indent=2,allow_nan=False)
if __name__=='__main__':main()

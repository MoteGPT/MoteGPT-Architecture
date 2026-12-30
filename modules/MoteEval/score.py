"""Offline scorer: exact strict JSON and explicitly bounded lenient content."""
import argparse,hashlib,json,math,re,statistics,unicodedata
from collections import defaultdict
from pathlib import Path
def norm(x):return unicodedata.normalize('NFC',x).casefold().replace('ё','е').strip()
def unique_object(pairs):
    out={}
    for k,v in pairs:
        if k in out:raise ValueError('duplicate key')
        out[k]=v
    return out
def _finite_float(value):
    out=float(value)
    if not math.isfinite(out):raise ValueError("nonfinite")
    return out
def parse_json(s):return json.loads(s,object_pairs_hook=unique_object,parse_float=_finite_float,parse_constant=lambda x:(_ for _ in ()).throw(ValueError('nonfinite')))
MAX_FILE_BYTES=64_000_000
MAX_ROW_BYTES=800_000  # 200,000 UTF-8 characters plus the LF; no unbounded readline.
def _snapshot(path,cap=MAX_FILE_BYTES):
    with path.open('rb') as f:raw=f.read(cap+1)
    if len(raw)>cap:raise ValueError('oversize file')
    return raw
def _jsonl(path,sha,cap=MAX_FILE_BYTES,row_cap=MAX_ROW_BYTES):
    total=0
    with path.open('rb') as f:
        while True:
            raw=f.readline(min(row_cap,cap-total)+1)
            if not raw:break
            total+=len(raw)
            if len(raw)>row_cap or total>cap:raise ValueError('oversize JSONL')
            sha.update(raw)
            yield raw.decode('utf-8')
def answer_equal(a,b):
    if type(a)!=type(b):return False
    if isinstance(b,str):return norm(a)==norm(b)
    if isinstance(b,list):return len(a)==len(b) and all(answer_equal(x,y) for x,y in zip(a,b))
    if isinstance(b,dict):return a.keys()==b.keys() and all(answer_equal(a[k],b[k]) for k in b)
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
def _load_suite_snapshot(p):
    raw=_snapshot(p);rows=parse_json(raw.decode('utf-8'));seen=set()
    if type(rows) is not list:raise ValueError('suite must be an array')
    for r in rows:
        if type(r) is not dict or set(r)!={'id','domain','family','system','prompt','answer','eligible','source'} or any(type(r[k]) is not str for k in ('id','domain','family','system','prompt')) or not r['id'] or not r['domain'] or r['domain']=='all' or not r['family'] or r['id'] in seen or type(r['eligible']) is not bool:raise ValueError('invalid suite')
        seen.add(r['id'])
    if not any(r['eligible'] for r in rows):raise ValueError('suite has no eligible tasks')
    return rows,hashlib.sha256(raw).hexdigest()
def load_suite(p):return _load_suite_snapshot(p)[0]
def _predictions_snapshot(p,suite):
    allowed={r['id'] for r in suite if r['eligible']};out={};sha=hashlib.sha256()
    for i,line in enumerate(_jsonl(p,sha),1):
        if len(line)>200000:raise ValueError('oversize prediction row')
        r=parse_json(line)
        if type(r)!=dict or set(r)-{'id','content','latency_seconds','model','error'} or 'id' not in r or 'content' not in r or type(r['id']) is not str or r['id'] in out or r['id'] not in allowed or type(r['content']) is not str:raise ValueError('unknown/duplicate/malformed row '+str(i))
        if any(k in r and (type(r[k]) is not str or not r[k]) for k in ('model','error')):raise ValueError('bad model/error field')
        if 'latency_seconds' in r:
            try:valid=type(r['latency_seconds']) in (int,float) and math.isfinite(r['latency_seconds']) and r['latency_seconds']>=0
            except OverflowError:valid=False
            if not valid:raise ValueError('bad latency')
        out[r['id']]=r
    return out,sha.hexdigest()
def predictions(p,suite):return _predictions_snapshot(p,suite)[0]
def score(suite,pred):
    result=[]
    for r in suite:
        if not r['eligible']:continue
        one=pred.get(r['id']);present=one is not None and not one.get('error')
        fmt,exact,content=assess(one['content'],r['answer']) if present else (False,False,False)
        result.append(dict(id=r['id'],domain=r['domain'],family=r['family'],present=bool(present),strict_format=fmt,strict_correct=exact,content_correct=content,latency_seconds=one.get('latency_seconds') if present else None))
    groups={};grouped=defaultdict(list)
    for row in result:grouped[row['domain']].append(row)
    for name,rows in [('all',result)]+sorted(grouped.items()):
        lat=[x['latency_seconds'] for x in rows if x['latency_seconds'] is not None]
        groups[name]=dict(n=len(rows),present=sum(x['present'] for x in rows),format_valid=sum(x['strict_format'] for x in rows),strict_correct=sum(x['strict_correct'] for x in rows),content_correct=sum(x['content_correct'] for x in rows),median_latency_seconds=statistics.median(lat) if lat else None)
    return dict(groups=groups,rows=result,unavailable=[r['id'] for r in suite if not r['eligible']],complete=groups['all']['present']==groups['all']['n'])
def compare(base,tuned):
    a={r['id']:r for r in base['rows']};b={r['id']:r for r in tuned['rows']}
    if len(a)!=len(base['rows']) or len(b)!=len(tuned['rows']) or a.keys()!=b.keys() or any((a[k]['domain'],a[k]['family'])!=(b[k]['domain'],b[k]['family']) for k in a):raise ValueError('suite mismatch')
    valid=[k for k in a if a[k]['present'] and b[k]['present']]
    grouped={d:[] for d in sorted({r['domain'] for r in a.values()})}
    for k in valid:grouped[a[k]['domain']].append(k)
    def stat(ids,field):
        gained=sum(not a[k][field] and b[k][field] for k in ids);lost=sum(a[k][field] and not b[k][field] for k in ids);n=gained+lost
        # Consecutive binomial coefficients by recurrence: exact integer
        # arithmetic without recomputing factorial products for each term.
        term=total=1
        for i in range(1,min(gained,lost)+1):
            term=term*(n-i+1)//i;total+=term
        p=min(1.,(2*total)/2**n) if n else 1.
        return dict(n=len(ids),base_correct=sum(a[k][field] for k in ids),tuned_correct=sum(b[k][field] for k in ids),gained=gained,lost=lost,delta_points=100*(gained-lost)/len(ids) if ids else None,mcnemar_exact_p=p)
    return dict(complete_pairs=len(valid)==len(a),missing_pairs=sorted(set(a)-set(valid)),strict={g:stat(ids,'strict_correct') for g,ids in [('all',valid)]+list(grouped.items())},content=stat(valid,'content_correct'),scope='original local diagnostic; not MERA score; no claim if incomplete pairs')
def pairing_metadata(a,b):
    pa=Path(str(a)+'.meta.json');pb=Path(str(b)+'.meta.json')
    if not pa.exists() or not pb.exists():return {'matched_config_verified':False,'reason':'sidecar missing, manually verify generation configuration'}
    x=parse_json(_snapshot(pa,256_000).decode('utf-8'));y=parse_json(_snapshot(pb,256_000).decode('utf-8'))
    fields=('requests_sha','temperature','max_tokens','limit','timeout','system_and_prompt')
    def valid(m):
        return type(m) is dict and type(m.get('requests_sha')) is str and re.fullmatch(r'[0-9a-f]{64}',m['requests_sha']) is not None and type(m.get('temperature')) in (int,float) and m['temperature']==0 and type(m.get('max_tokens')) is int and 1<=m['max_tokens']<=1024 and type(m.get('limit')) is int and m['limit']>=1 and type(m.get('timeout')) in (int,float) and 1<=m['timeout']<=180 and m.get('system_and_prompt')=='messages system/user'
    if not valid(x) or not valid(y) or any(type(x[k]) is not type(y[k]) or x[k]!=y[k] for k in fields):raise ValueError('generation metadata differs or malformed; do not compare as paired')
    return {'matched_config_verified':True,'base_model':x.get('model'),'tuned_model':y.get('model'),'config':{k:x.get(k) for k in fields}}
def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='cmd',required=True)
    s=sub.add_parser('score');s.add_argument('--suite',type=Path,required=True);s.add_argument('--predictions',type=Path,required=True);s.add_argument('--out',type=Path,required=True)
    c=sub.add_parser('compare');c.add_argument('--suite',type=Path,required=True);c.add_argument('--base',type=Path,required=True);c.add_argument('--tuned',type=Path,required=True);c.add_argument('--out',type=Path,required=True)
    a=p.parse_args();suite,suite_sha=_load_suite_snapshot(a.suite)
    if a.cmd=='score':
        pred,pred_sha=_predictions_snapshot(a.predictions,suite);r=score(suite,pred);r['suite_sha']=suite_sha;r['predictions_sha']=pred_sha;print(json.dumps(r['groups'],ensure_ascii=False,indent=2))
    else:
        base,base_sha=_predictions_snapshot(a.base,suite);tuned,tuned_sha=_predictions_snapshot(a.tuned,suite);r=compare(score(suite,base),score(suite,tuned));r['pairing_metadata']=pairing_metadata(a.base,a.tuned);r.update(suite_sha=suite_sha,base_sha=base_sha,tuned_sha=tuned_sha);print(json.dumps(r,ensure_ascii=False,indent=2))
    with a.out.open('x',encoding='utf-8') as f:json.dump(r,f,ensure_ascii=False,indent=2,allow_nan=False)
if __name__=='__main__':main()

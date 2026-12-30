"""Sequential local OpenAI-compatible chat-completions request runner, explicit only."""
import argparse,json,time,urllib.parse,urllib.request,hashlib,datetime
from pathlib import Path
from score import parse_json,_jsonl
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*a,**k):raise ValueError('redirect blocked')
def endpoint(s):
    if type(s) is not str or any(ord(ch)<=32 or ord(ch)==127 for ch in s):raise ValueError('invalid loopback URL')
    u=urllib.parse.urlsplit(s)
    if u.scheme!='http' or u.hostname not in ('127.0.0.1','::1') or u.username or u.password or u.path not in ('','/','/v1') or u.query or u.fragment or u.port is None or not 1<=u.port<=65535:raise ValueError('explicit numeric loopback URL and port required')
    host='[::1]' if u.hostname=='::1' else '127.0.0.1'
    return f'http://{host}:{u.port}/v1/chat/completions'
def run(base,model,requests,out,limit,max_tokens,timeout):
    address=endpoint(base);opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect())
    if type(limit) is not int or limit<1 or type(max_tokens) is not int or not 1<=max_tokens<=1024 or type(timeout) not in (int,float) or not 1<=timeout<=180 or type(model) is not str or not model.strip() or len(model)>1024:raise ValueError('invalid limit/model')
    sidecar=Path(str(out)+'.meta.json')
    if out.exists() or sidecar.exists():raise FileExistsError('output or metadata exists')
    ids=set();records=[];sha=hashlib.sha256()
    # Validate the entire input (including duplicate IDs beyond the chosen
    # subset), retain only the requested prefix, and hash exactly parsed bytes.
    for line in _jsonl(requests,sha,row_cap=200_000):
        r=parse_json(line)
        if type(r) is not dict or set(r)!= {'id','prompt','system'} or any(type(v) is not str or len(v)>10000 for v in r.values()) or not r['id'] or r['id'] in ids:raise ValueError('bad requests')
        ids.add(r['id'])
        if len(records)<limit:records.append(r)
    if len(records)!=limit:raise ValueError('invalid limit')
    with out.open('x',encoding='utf8') as f:
        for r in records:
            payload=dict(model=model,messages=[dict(role='system',content=r['system']),dict(role='user',content=r['prompt'])],temperature=0,max_tokens=max_tokens,stream=False)
            t=time.perf_counter();row=dict(id=r['id'],model=model)
            try:
                req=urllib.request.Request(address,data=json.dumps(payload,ensure_ascii=False).encode(),headers={'Content-Type':'application/json','Accept':'application/json'})
                with opener.open(req,timeout=timeout) as response:
                    raw=response.read(1_000_001)
                    if len(raw)>1_000_000:raise ValueError('oversize response')
                val=parse_json(raw.decode('utf-8'));content=val['choices'][0]['message']['content']
                if type(content) is not str or len(content)>100000:raise ValueError('malformed or oversize model response')
                content.encode('utf-8') # reject escaped unpaired surrogates before writing JSONL
                if len(json.dumps(dict(row,content=content),ensure_ascii=False))>199900:raise ValueError('response exceeds scorer row limit')
                row['content']=content
            except Exception as e:
                row.update(content='',error=type(e).__name__+': '+str(e)[:150])
            row['latency_seconds']=time.perf_counter()-t;f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n');f.flush()
    meta=dict(n=limit,limit=limit,requests_sha=sha.hexdigest(),model=model,temperature=0,max_tokens=max_tokens,timeout=timeout,system_and_prompt='messages system/user',completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    with sidecar.open('x',encoding='utf-8') as f:json.dump(meta,f,indent=2,allow_nan=False)
    return meta
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--url',required=True);p.add_argument('--model',required=True);p.add_argument('--requests',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--limit',type=int,required=True);p.add_argument('--max-tokens',type=int,default=128);p.add_argument('--timeout',type=int,default=60);a=p.parse_args()
    print(json.dumps(run(a.url,a.model,a.requests,a.out,a.limit,a.max_tokens,a.timeout)))
if __name__=='__main__':main()

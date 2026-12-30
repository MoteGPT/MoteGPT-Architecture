"""Sequential local OpenAI-compatible chat-completions request runner, explicit only."""
import argparse,json,time,urllib.parse,urllib.request,math,hashlib,datetime
from pathlib import Path
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*a,**k):raise ValueError('redirect blocked')
def endpoint(s):
    u=urllib.parse.urlsplit(s)
    if u.scheme!='http' or u.hostname not in ('127.0.0.1','::1') or u.username or u.password or u.path not in ('','/','/v1') or u.query or u.fragment or u.port is None or not 1<=u.port<=65535:raise ValueError('explicit numeric loopback URL and port required')
    return s.rstrip('/')+('/chat/completions' if u.path=='/v1' else '/v1/chat/completions')
def run(base,model,requests,out,limit,max_tokens,timeout):
    address=endpoint(base);opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect())
    ids=set();records=[]
    with requests.open(encoding='utf8') as stream:
        for line in stream:
            r=json.loads(line)
            if type(r)!=dict or set(r)!= {'id','prompt','system'} or any(type(v)!=str or len(v)>10000 for v in r.values()) or r['id'] in ids:raise ValueError('bad requests')
            ids.add(r['id']);records.append(r)
    if not 1<=limit<=len(records) or not 1<=max_tokens<=1024 or not 1<=timeout<=180:raise ValueError('invalid limit')
    with out.open('x',encoding='utf8') as f:
        for r in records[:limit]:
            payload=dict(model=model,messages=[dict(role='system',content=r['system']),dict(role='user',content=r['prompt'])],temperature=0,max_tokens=max_tokens,stream=False)
            t=time.perf_counter();row=dict(id=r['id'],model=model)
            try:
                req=urllib.request.Request(address,data=json.dumps(payload,ensure_ascii=False).encode(),headers={'Content-Type':'application/json','Accept':'application/json'})
                with opener.open(req,timeout=timeout) as response:
                    raw=response.read(1_000_001)
                    if len(raw)>1_000_000:raise ValueError('oversize response')
                val=json.loads(raw);content=val['choices'][0]['message']['content']
                if type(content)!=str:raise ValueError('malformed model response')
                row['content']=content
            except Exception as e:
                row.update(content='',error=type(e).__name__+': '+str(e)[:150])
            row['latency_seconds']=time.perf_counter()-t;f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n');f.flush()
    meta=dict(n=limit,limit=limit,requests_sha=hashlib.sha256(requests.read_bytes()).hexdigest(),model=model,temperature=0,max_tokens=max_tokens,timeout=timeout,system_and_prompt='messages system/user',completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    with Path(str(out)+'.meta.json').open('x') as f:json.dump(meta,f,indent=2,allow_nan=False)
    return meta
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--url',required=True);p.add_argument('--model',required=True);p.add_argument('--requests',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--limit',type=int,required=True);p.add_argument('--max-tokens',type=int,default=128);p.add_argument('--timeout',type=int,default=60);a=p.parse_args()
    print(json.dumps(run(a.url,a.model,a.requests,a.out,a.limit,a.max_tokens,a.timeout)))
if __name__=='__main__':main()

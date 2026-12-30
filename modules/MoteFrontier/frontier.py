"""MoteGPT Frontier bridge: CPU-only, offline, strict verifier + curriculum export."""
from __future__ import annotations
import argparse, hashlib, json, random, re, http.client, os, tempfile, time, heapq, math
from pathlib import Path
from collections import Counter, defaultdict
from fractions import Fraction

SCHEMA="mote-frontier-ru/1"
FAMILIES=("percent","sequence","code_sum","code_count","logic_chain","remainder")
SPLITS={"pool":96,"validation":16,"test":16}
SEED=20261227
FORMAT="Ответь только целым числом, без пояснений."
INT=re.compile(r"-?(?:0|[1-9][0-9]{0,11})\Z")
def canonical(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False)
def digest(x):return hashlib.sha256(canonical(x).encode()).hexdigest()
def strict_obj(pairs):
    out={}
    for k,v in pairs:
        if k in out: raise ValueError(f"duplicate JSON key {k}")
        out[k]=v
    return out
def _finite_float(value):
    out=float(value)
    if not math.isfinite(out):raise ValueError("nonfinite JSON number")
    return out
def load_line(s):
    return json.loads(s,object_pairs_hook=strict_obj,parse_float=_finite_float,parse_constant=lambda k: (_ for _ in ()).throw(ValueError(k)))
# Preserve historical total cap, but bound peak memory to a single record.
SNAPSHOT_MAX_BYTES=64_000_000
ROLLOUT_MAX_ROW_BYTES=64_000
def _snapshot_rows(path,sha, *, max_row_bytes=SNAPSHOT_MAX_BYTES):
    total=0
    with path.open("rb") as h:
        while True:
            raw=h.readline(min(max_row_bytes,SNAPSHOT_MAX_BYTES-total)+1)
            if not raw:break
            total+=len(raw)
            if total>SNAPSHOT_MAX_BYTES:raise ValueError("file too large")
            if len(raw)>max_row_bytes:raise ValueError("row too large")
            sha.update(raw)
            if raw.strip():yield load_line(raw.decode("utf-8"))
def read_snapshot(path):
    sha=hashlib.sha256()
    rows=list(_snapshot_rows(path,sha))
    return rows,sha.hexdigest()
def write_rows(path, data):
    with path.open("x",encoding="utf-8",newline="\n") as f:
        for x in data:f.write(canonical(x)+"\n")
def task(f,a):
    if f=="percent":
        n,p,q=a
        prompt=f"Цена товара {100*n} рублей. Сначала её уменьшили на {p}%, затем увеличили на {q}% от новой цены. Сколько рублей стоит товар теперь?"
        z=Fraction(100*n)*Fraction(100-p,100)*Fraction(100+q,100)
        if z.denominator!=1:return None
        answer=z.numerator;check=(n*(100-p)*(100+q))//100
    elif f=="sequence":
        x,d,k=a;prompt=f"Арифметическая прогрессия начинается с {x}, разность между соседними членами {d}. Чему равна сумма первых {k} членов?"
        answer=sum(x+i*d for i in range(k));check=k*(2*x+(k-1)*d)//2
    elif f=="code_sum":
        n,k,b=a;prompt=f"Что напечатает Python-код?\n\ns = {b}\nfor i in range(1, {n}+1):\n    if i % {k} == 0:\n        s += i\nprint(s)"
        answer=b+sum(i for i in range(1,n+1) if i%k==0);m=n//k;check=b+k*m*(m+1)//2
    elif f=="code_count":
        n,k,r=a;prompt=f"Что напечатает Python-код?\n\nc = 0\nfor i in range({n}):\n    if i % {k} == {r}:\n        c += 1\nprint(c)"
        answer=sum(1 for i in range(n) if i%k==r);check=0 if r>=n else (n-1-r)//k+1
    elif f=="logic_chain":
        x,d,e=a;prompt=f"В коробке A {x} предметов. В коробке B на {d} больше, чем в A. В коробке C на {e} меньше, чем в B. Сколько предметов во всех трёх коробках?"
        answer=x+(x+d)+(x+d-e);check=3*x+2*d-e
    elif f=="remainder":
        x,k,d=a;prompt=f"К числу {x} прибавили {d}. Какой остаток получится при делении результата на {k}?"
        answer=(x+d)%k;check=x+d-k*((x+d)//k)
    else: raise ValueError("unknown family")
    if type(answer) is not int or answer!=check:raise RuntimeError("oracle disagreement")
    return {"id":digest([SCHEMA,f,a])[:24],"family":f,"args":list(a),"question":prompt+"\n"+FORMAT,"answer":str(answer)}
def candidates(f):
    if f=="percent":
        return ((n,p,q) for n in range(4,51,2) for p in (10,20,25,30,40) for q in (10,20,25,30,40))
    if f=="sequence":return ((x,d,k) for x in range(-10,21) for d in range(-4,8) if d for k in range(3,13))
    if f=="code_sum":return ((n,k,b) for n in range(11,51) for k in range(2,9) for b in (-7,0,4))
    if f=="code_count":return ((n,k,r) for n in range(10,51) for k in range(2,10) for r in range(k))
    if f=="logic_chain":return ((x,d,e) for x in range(10,41) for d in range(2,15) for e in range(1,10))
    if f=="remainder":return ((x,k,d) for x in range(11,71) for k in range(2,15) for d in range(2,20))
    raise ValueError(f)
def dataset():
    out={s:[] for s in SPLITS}
    for f in FAMILIES:
        # Select the same prefix of the stable digest ordering without retaining
        # every candidate question in memory (not a change to split membership).
        pool=heapq.nsmallest(sum(SPLITS.values()),
            (t for a in candidates(f) if (t:=task(f,a)) is not None),
            key=lambda t:digest([SEED,t["id"]]))
        if len(pool)!=sum(SPLITS.values()):raise RuntimeError("insufficient unique candidates")
        offset=0
        for split,n in SPLITS.items():
            out[split]+=pool[offset:offset+n];offset+=n
    all_tasks=[t for ts in out.values() for t in ts]
    if not len({t["id"] for t in all_tasks})==len({t["question"] for t in all_tasks})==len(all_tasks):raise RuntimeError("duplicate task")
    return out
def requests(ts):
    return [{"id":t["id"],"family":t["family"],"messages":[{"role":"user","content":t["question"]}]} for t in ts]
def prepare(out):
    data=dataset();out.mkdir(parents=True,exist_ok=False)
    for split,ts in data.items():
        write_rows(out/f"{split}.requests.jsonl",requests(ts))
    # Keep keys in separate folder, not in requests or SFT.
    (out/"private").mkdir()
    for split,ts in data.items():write_rows(out/"private"/f"{split}.keys.jsonl",ts)
    m={"schema":SCHEMA,"seed":SEED,"splits":{s:{"examples":len(ts),"sha256":digest(ts)} for s,ts in data.items()},"note":"Synthetic exact tasks, disjoint IDs; same generation families, not OOD or MERA."}
    (out/"manifest.json").write_text(canonical(m)+"\n",encoding="utf-8")
    return m
def parse_answer(r):
    if type(r) is not str:return None
    r=r.strip()
    return r if INT.fullmatch(r) and r!="-0" else None
def check_rollouts(path,ts,samples,allow_mock=False,split=None):
    if type(samples) is not int or not 5<=samples<=64:raise ValueError("samples must be 5..64")
    by={t["id"]:t for t in ts};g=defaultdict(dict);meta=None
    if not by or len(by)!=len(ts):raise ValueError("empty or duplicate task identities")
    sha=hashlib.sha256()
    for x in _snapshot_rows(path,sha,max_row_bytes=ROLLOUT_MAX_ROW_BYTES):
        if type(x) is not dict or set(x)!={"id","sample","response","origin","run"}:raise ValueError("bad rollout fields")
        t,i,r=x["id"],x["sample"],x["response"]
        m=x["run"]
        if x["origin"]!="local-model" and not (allow_mock and x["origin"]=="mock"):raise ValueError("unapproved rollout provenance; mock requires --allow-mock")
        if type(m) is not dict or set(m)!={"origin","model","checkpoint_sha","split","samples","seed","temperature","max_tokens"} or m["origin"]!=x["origin"] or type(m["model"]) is not str or not m["model"].strip() or len(m["model"])>1024 or m["split"] not in SPLITS or (split is not None and m["split"]!=split) or type(m["samples"]) is not int or m["samples"]!=samples or type(m["seed"]) is not int or type(m["temperature"]) is not float or m["temperature"]!=0.8 or type(m["max_tokens"]) is not int or m["max_tokens"]!=24:raise ValueError("invalid run metadata")
        if x["origin"]=="local-model" and (type(m["checkpoint_sha"]) is not str or not re.fullmatch(r"[a-f0-9]{64}",m["checkpoint_sha"])):raise ValueError("invalid declared checkpoint SHA")
        if x["origin"]=="mock" and m["checkpoint_sha"] is not None:raise ValueError("mock cannot claim checkpoint identity")
        if meta is None:meta=m
        elif meta!=m:raise ValueError("mixed run metadata")
        if type(t) is not str or t not in by or type(i) is not int or not 0<=i<samples or i in g[t] or type(r) is not str or len(r)>8192:raise ValueError("invalid, duplicate, or foreign rollout")
        g[t][i]=parse_answer(r)==by[t]["answer"]
    if set(g)!=set(by) or any(set(p)!=set(range(samples)) for p in g.values()):raise ValueError("incomplete rollouts")
    return {"scores":{t:sum(p.values())/samples for t,p in g.items()},"sha256":sha.hexdigest(),"run":meta}
def select(path,out,samples,quota,seed,method,allow_mock=False,exclude=None):
    ts=dataset()["pool"];roll=check_rollouts(path,ts,samples,allow_mock,"pool");scores=roll["scores"]
    if type(quota) is not int or not 1<=quota<=SPLITS["pool"]:raise ValueError("invalid quota")
    forbidden=set()
    if exclude is not None:
        with exclude.open("rb") as h:raw=h.read(256_001)
        if len(raw)>256_000:raise ValueError("exclusion receipt too large")
        previous=load_line(raw.decode("utf-8"))
        if type(previous) is not dict or previous.get("schema")!=SCHEMA or type(previous.get("selected_ids")) is not list or type(previous.get("excluded_ids",[])) is not list:raise ValueError("invalid exclusion receipt")
        ids=previous["selected_ids"]+previous.get("excluded_ids",[])
        if any(type(i) is not str for i in ids) or len(set(ids))!=len(ids) or not set(ids)<=set(scores):raise ValueError("invalid exclusion receipt")
        forbidden=set(ids)
    picked=[]
    for f in FAMILIES:
        eligible=[t for t in ts if t["family"]==f and t["id"] not in forbidden]
        # Do not silently fill a frontier quota with all-failed or trivial tasks.
        if method=="frontier":
            eligible=[t for t in eligible if 0 < scores[t["id"]] <= .400000001]
            eligible.sort(key=lambda t:(abs(scores[t["id"]]-.2),digest([seed,t["id"]])))
        elif method=="stratified":
            eligible.sort(key=lambda t:digest([seed,t["id"]]))
        else: raise ValueError("invalid method")
        if len(eligible)<quota:raise ValueError(f"{f}: only {len(eligible)} eligible tasks for quota {quota}; lower quota or widen candidate pool")
        picked+=eligible[:quota]
    if len({t["id"] for t in picked})!=len(picked):raise RuntimeError("duplicate selection")
    out.mkdir(parents=True,exist_ok=False)
    write_rows(out/("mock_train.jsonl" if allow_mock else "train.jsonl"), [{"id":t["id"],"family":t["family"],"messages":[{"role":"user","content":t["question"]},{"role":"assistant","content":t["answer"]}]} for t in picked])
    rec={"schema":SCHEMA,"method":method,"scope":"mock-enabled fixture" if allow_mock else "local model declared by producer","samples":samples,"seed":seed,"per_family":quota,"selected":len(picked),"mean_distance_from_0.2":sum(abs(scores[t["id"]]-.2) for t in picked)/len(picked),"selected_ids":[t["id"] for t in picked],"excluded_count":len(forbidden),"excluded_ids":sorted(forbidden),"rollouts_sha256":roll["sha256"],"run":roll["run"],"warning":"Correct answers are executable synthetic oracle labels, not model reasoning or quality. Training export not validated on Nanbeige; use isolated adapter and compare an independently frozen holdout."}
    (out/"receipt.json").write_text(canonical(rec)+"\n",encoding="utf-8")
    return rec
def grade(path,split,samples,allow_mock=False):
    if split not in ("validation","test"):raise ValueError("not a heldout split")
    ts=dataset()[split];r=check_rollouts(path,ts,samples,allow_mock,split);s=r["scores"]
    return {"schema":SCHEMA,"scope":"mock-enabled fixture" if allow_mock else "local model declared by producer","split":split,"samples_per_task":samples,"n":len(ts),"rollouts_sha256":r["sha256"],"run":r["run"],"sample_accuracy":sum(s.values())/len(ts),"by_family":{f:sum(s[t["id"]] for t in ts if t["family"]==f)/sum(t["family"]==f for t in ts) for f in FAMILIES},"note":"Independent heldout identities, no model provenance attestation."}
def compare(base,candidate,split,samples,allow_mock=False):
    if split not in ("validation","test"):raise ValueError("not a heldout split")
    ts=dataset()[split];ra=check_rollouts(base,ts,samples,allow_mock,split);rb=check_rollouts(candidate,ts,samples,allow_mock,split);a=ra["scores"];b=rb["scores"]
    if any(ra["run"][k]!=rb["run"][k] for k in ("origin","split","samples","seed","temperature","max_tokens")):raise ValueError("non-matched rollout configuration")
    def metric(ids):
        n=len(ids)
        return {"tasks":n,"base_accuracy":sum(a[i] for i in ids)/n,"candidate_accuracy":sum(b[i] for i in ids)/n,"improved_tasks":sum(b[i]>a[i] for i in ids),"worsened_tasks":sum(b[i]<a[i] for i in ids),"tied_tasks":sum(b[i]==a[i] for i in ids)}
    return {"schema":SCHEMA,"scope":"mock-enabled fixture" if allow_mock else "local model declared by producer","split":split,"samples_per_task":samples,"overall":metric(list(a)),"by_family":{f:metric([t["id"] for t in ts if t["family"]==f]) for f in FAMILIES},"base_rollouts_sha256":ra["sha256"],"candidate_rollouts_sha256":rb["sha256"],"base_run":ra["run"],"candidate_run":rb["run"],"promotion":"MANUAL ONLY; matched inference settings, separate retention tasks and independent final evaluation required"}
def mock(path,split,samples):
    """Explicit synthetic fixture; never report as an actual model result."""
    ts=dataset()[split];r=random.Random(23)
    meta={"origin":"mock","model":"synthetic-fixture","checkpoint_sha":None,"split":split,"samples":samples,"seed":23,"temperature":0.8,"max_tokens":24}
    if type(samples) is not int or not 5<=samples<=64:raise ValueError("invalid sample count")
    write_rows(path,({"id":t["id"],"sample":i,"origin":"mock","run":meta,"response":t["answer"] if r.random() < (int(t["id"][:4],16)%101)/100 else "not a valid answer"} for t in ts for i in range(samples)))
def rollout(path,split,samples,port,model,seed,timeout,deadline,checkpoint_sha):
    if split not in SPLITS or type(samples) is not int or not 5<=samples<=64 or type(port) is not int or not 1<=port<=65535 or type(timeout) not in (int,float) or not 1<=timeout<=120 or type(deadline) not in (int,float) or not 1<=deadline<=7200 or type(model) is not str or not model.strip() or len(model)>1024 or type(seed) is not int:raise ValueError("invalid rollout settings")
    if not re.fullmatch(r"[a-f0-9]{64}",checkpoint_sha):raise ValueError("invalid declared checkpoint SHA")
    if path.exists():raise FileExistsError(path)
    meta={"origin":"local-model","model":model,"checkpoint_sha":checkpoint_sha,"split":split,"samples":samples,"seed":seed,"temperature":0.8,"max_tokens":24}
    ts=dataset()[split];start=time.monotonic();n=0
    # Deliberately only loopback, no redirects, no secrets, no tools.
    handle=tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",dir=path.parent,delete=False)
    temp=Path(handle.name)
    try:
        with handle as f:
            for t in ts:
                for i in range(samples):
                    remaining=deadline-(time.monotonic()-start)
                    if remaining<=0:raise TimeoutError("rollout deadline")
                    c=http.client.HTTPConnection("127.0.0.1",port,timeout=min(timeout,remaining))
                    try:
                        body=canonical({"model":model,"messages":[{"role":"user","content":t["question"]}],"temperature":0.8,"max_tokens":24,"seed":seed+i,"stream":False}).encode()
                        c.request("POST","/v1/chat/completions",body=body,headers={"Content-Type":"application/json"})
                        resp=c.getresponse()
                        if resp.status!=200:raise RuntimeError(f"server HTTP {resp.status}")
                        raw=resp.read(1_000_001)
                        if len(raw)>1_000_000:raise ValueError("response too large")
                        r=load_line(raw.decode())["choices"][0]["message"]["content"]
                        if type(r) is not str or len(r)>8192:raise ValueError("invalid response")
                    finally:c.close()
                    if time.monotonic()-start>=deadline:raise TimeoutError("rollout deadline")
                    f.write(canonical({"id":t["id"],"sample":i,"origin":"local-model","run":meta,"response":r})+"\n");n+=1
            f.flush();os.fsync(f.fileno())
        # File is closed before atomic publication (also on Windows).
        os.link(temp,path)
    finally:temp.unlink(missing_ok=True)
    return {"scope":"configured local endpoint; checkpoint identity not independently attested","model":model,"split":split,"samples":samples,"seed":seed,"requests":n,"seconds":time.monotonic()-start}
def main():
    p=argparse.ArgumentParser(description=__doc__);a=p.add_subparsers(dest="cmd",required=True)
    s=a.add_parser("prepare");s.add_argument("out",type=Path)
    s=a.add_parser("mock");s.add_argument("out",type=Path);s.add_argument("--split",choices=SPLITS,default="pool");s.add_argument("--samples",type=int,default=5)
    s=a.add_parser("rollout");s.add_argument("out",type=Path);s.add_argument("--split",choices=SPLITS,default="pool");s.add_argument("--samples",type=int,default=5);s.add_argument("--port",type=int,required=True);s.add_argument("--model",required=True);s.add_argument("--checkpoint-sha",required=True);s.add_argument("--seed",type=int,default=701);s.add_argument("--timeout",type=int,default=30);s.add_argument("--deadline",type=int,default=1800)
    s=a.add_parser("select");s.add_argument("--allow-mock",action="store_true");s.add_argument("--exclude",type=Path);s.add_argument("rollouts",type=Path);s.add_argument("out",type=Path);s.add_argument("--samples",type=int,default=5);s.add_argument("--quota",type=int,default=16);s.add_argument("--seed",type=int,default=701);s.add_argument("--method",choices=("frontier","stratified"),required=True)
    s=a.add_parser("grade");s.add_argument("--allow-mock",action="store_true");s.add_argument("rollouts",type=Path);s.add_argument("--split",choices=("validation","test"),required=True);s.add_argument("--samples",type=int,default=5)
    s=a.add_parser("compare");s.add_argument("base",type=Path);s.add_argument("candidate",type=Path);s.add_argument("--split",choices=("validation","test"),required=True);s.add_argument("--samples",type=int,default=5);s.add_argument("--allow-mock",action="store_true")
    x=p.parse_args()
    if x.cmd=="prepare":r=prepare(x.out)
    elif x.cmd=="mock":
        if not 5<=x.samples<=64:raise ValueError("invalid sample count")
        mock(x.out,x.split,x.samples);r={"scope":"MOCK ONLY","path":str(x.out)}
    elif x.cmd=="rollout":r=rollout(x.out,x.split,x.samples,x.port,x.model,x.seed,x.timeout,x.deadline,x.checkpoint_sha)
    elif x.cmd=="select":r=select(x.rollouts,x.out,x.samples,x.quota,x.seed,x.method,x.allow_mock,x.exclude)
    elif x.cmd=="grade":r=grade(x.rollouts,x.split,x.samples,x.allow_mock)
    else:r=compare(x.base,x.candidate,x.split,x.samples,x.allow_mock)
    print(canonical(r))
if __name__=="__main__":main()

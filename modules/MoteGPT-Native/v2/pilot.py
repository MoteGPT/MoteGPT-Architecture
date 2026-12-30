from architecture import *
from checkpoint_contract import checked_load,validate_tensors,DELTA_PATH,DELTA_SHA
from curriculum import row,quotas
from data_contract import validate_example,TOKENIZER_SHA as TOKENIZER_SHA256
import argparse,random,time,json,gzip,collections
def read(split):
    with gzip.open(D/(split+'.jsonl.gz'),'rt',encoding='utf8') as f:
        return [json.loads(s) for s in f]
def pack(x):
    if 'ids' in x:return validate_example(x['ids'],x['resp_start'])
    seq=prompt(x['q'],x.get('context',''))
    return validate_example(seq+TOKEN.encode(x['a']).ids+[7376,30001],len(seq))
def batch(rows,device='cuda'):
    if not 1<=len(rows)<=128:raise ValueError('Invalid batch length')
    data=[pack(x) for x in rows]
    n=max(len(ids) for ids,_ in data)-1
    x=torch.tensor([ids[:-1]+[0]*(n-len(ids)+1) for ids,_ in data],device=device)
    y=torch.tensor([[-100]*(s-1)+ids[s:]+[-100]*(n+1-len(ids)) for ids,s in data],device=device)
    return x,y
def norm(s):return s.strip().casefold().rstrip(' .!')
@torch.no_grad()
def score(m,rows,base=False,passes=2,max_new=12):
    m.eval()
    report=[]
    device=m.base.embed.weight.device
    with (torch.autocast('cuda',dtype=torch.bfloat16) if device.type=='cuda' else nullcontext()):
        for start in range(0,len(rows),24):
            subset=rows[start:start+24]
            seq=[prompt(z['q'],z.get('context','')) for z in subset]
            if any(len(s)+max_new>2048 for s in seq):raise ValueError('Evaluation context too large')
            active=list(range(len(seq)))
            preds=[[] for _ in seq]
            for _ in range(max_new):
                if not active:break
                lens=[len(seq[j]) for j in active]
                ids=torch.tensor([seq[j]+[0]*(max(lens)-len(seq[j])) for j in active],device=device)
                length=torch.tensor(lens,device=device)
                valid=torch.arange(ids.size(1),device=device)[None,:]<length[:,None]
                idx=(torch.arange(len(active),device=device),length-1)
                logits=m.base(ids)[0][idx] if base else m.head(m(ids,passes,valid=valid)[0][idx])
                remaining=[]
                for j,t in zip(active,logits.argmax(-1).tolist()):
                    if t in (7376,30001):continue
                    preds[j].append(t)
                    seq[j].append(t)
                    remaining.append(j)
                active=remaining
            for z,toks in zip(subset,preds):
                y=TOKEN.decode(toks)
                report.append(dict(**z,prediction=y,ok=norm(y)==norm(z['a'])))
    return report
def stats(report):
    return dict(collections.Counter(x['group'] for x in report if x['ok']),total=sum(x['ok'] for x in report))
def load_delta(m,path):
    if Path(path).absolute()!=DELTA_PATH:
        raise ValueError("Only the reviewed base/delta pairing may be used by this launcher")
    delta=checked_load(path,root=D,sha256=DELTA_SHA,max_bytes=64*1024**2)
    expected={k:v for k,v in m.state_dict().items() if not k.startswith('base.')}
    validate_tensors(delta,expected,validate_values=False)
    result=m.load_state_dict(delta,strict=False)
    if result.unexpected_keys or set(result.missing_keys)!={k for k in m.state_dict() if k.startswith('base.')}:
        raise RuntimeError("Delta load was not exact")
def run_path(name):
    import re
    if type(name) is not str or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,47}",name):
        raise ValueError("Invalid run ID")
    parent=ROOT/"runs"
    if parent.resolve(strict=True)!=parent:raise ValueError("Unsafe run root")
    folder=parent/"motegpt_sft"
    if folder.exists() and folder.resolve(strict=True)!=folder:raise ValueError("Unsafe run folder")
    return folder/name


def write_snapshot(path,m,opt,cpu,rng,step,corpus_sha,metadata):
    import json,os
    from data_contract import sha
    candidate=path/f"step-{step:07d}.pt"
    receipt=path/f"step-{step:07d}.json"
    temp=path/(candidate.name+".pending")
    if candidate.exists() or receipt.exists() or temp.exists():raise FileExistsError("Run step already exists")
    with temp.open("xb") as f:
        torch.save({"delta":m.delta(),"optimizer":opt.state_dict(),"memory_optimizer":cpu.state_dict(),
                   "rng_python":rng.getstate(),"rng_torch":torch.get_rng_state(),
                   "rng_cuda":torch.cuda.get_rng_state_all(),"step":step},f)
    temp.rename(candidate)
    details={"format":1,"file":candidate.name,"sha256":sha(candidate),"step":step,"corpus_sha256":corpus_sha,
             "base_sha256":BASE_SHA,"tokenizer_sha256":TOKENIZER_SHA256,"metrics":metadata}
    pending=receipt.with_name(receipt.name+".pending")
    with pending.open("x",encoding="utf8") as f:json.dump(details,f,ensure_ascii=False,indent=2)
    pending.rename(receipt)


def train(steps,run,corpus,*,warm_start=False,resume_run=None,seed=540):
    from data_contract import prepared,TOKENIZER_SHA
    from eval_integrity import load_split
    if type(steps) is not int or not 1<=steps<=100000:
        raise ValueError("Steps must be in 1..100000")
    out=run_path(run)
    if out.exists():raise FileExistsError("Choose a new run ID")
    records,h=prepared(corpus,"train")
    dev=load_split("dev")
    if not torch.cuda.is_available():raise RuntimeError("Training requires CUDA")
    torch.manual_seed(seed)
    rng=random.Random(seed)
    teacher=[json.loads(s) for s in (D/"teacher.jsonl").read_text(encoding="utf8").splitlines()]
    replay=[z for z in map(json.loads,(ROOT/"data_big/sft_train.jsonl").read_text(encoding="utf8").splitlines()) if len(z["ids"])<=64]
    m=MoteGPT(load_base(device="cuda"))
    if warm_start:load_delta(m,DELTA_PATH)
    params=[p for p in m.parameters() if p.requires_grad and p.is_cuda]
    opt=torch.optim.AdamW(params,lr=.00045 if warm_start or resume_run else .001,fused=True)
    cpu=torch.optim.SGD(m.mem.parameters(),lr=.3)
    start_step=0
    if resume_run:
        src=run_path(resume_run)
        if src.resolve(strict=True)!=src:raise ValueError("Unsafe resume path")
        receipts=sorted(src.glob("step-*.json"))
        if not receipts:raise FileNotFoundError("No complete checkpoint in source run")
        receipt=json.loads(receipts[-1].read_text(encoding="utf8"))
        start_step=receipt["step"]
        if receipt["file"]!=f"step-{start_step:07d}.pt" or receipt.get("format")!=1 or receipt.get("corpus_sha256")!=h or receipt.get("base_sha256")!=BASE_SHA or receipt.get("tokenizer_sha256")!=TOKENIZER_SHA:
            raise ValueError("Resume manifest does not match base, tokenizer or corpus")
        state=checked_load(src/receipt["file"],root=src,sha256=receipt["sha256"],max_bytes=120*1024**2)
        exp={k:v for k,v in m.state_dict().items() if not k.startswith("base.")}
        validate_tensors(state["delta"],exp)
        if state["step"]!=start_step or len(state["rng_cuda"])!=torch.cuda.device_count():
            raise ValueError("Resume metadata/device mismatch")
        m.load_state_dict(state["delta"],strict=False)
        opt.load_state_dict(state["optimizer"]); cpu.load_state_dict(state["memory_optimizer"])
        rng.setstate(state["rng_python"]); torch.set_rng_state(state["rng_torch"]); torch.cuda.set_rng_state_all(state["rng_cuda"])
    out.mkdir(parents=True,exist_ok=False)
    with (out/"run.json").open("x",encoding="utf8") as f:
        json.dump({"steps":steps,"parent_run":resume_run,"warm_start":warm_start,"seed":seed,
                   "corpus_sha256":h,"base_sha256":BASE_SHA,"tokenizer_sha256":TOKENIZER_SHA},f,indent=2)
    for step in range(start_step+1,start_step+steps+1):
        m.train()
        rows=rng.sample(records,min(18,len(records)))+rng.sample(teacher,4)+rng.sample(replay,6)
        x,y=batch(rows)
        lengths=[len(pack(z)[0])-1 for z in rows]
        valid=torch.arange(x.size(1),device=x.device)[None,:]<torch.tensor(lengths,device=x.device)[:,None]
        opt.zero_grad(set_to_none=True);cpu.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            hidd,balance=m(x,1 if step%4==0 else 2,valid=valid)
            target=y!=-100
            main=F.cross_entropy(m.head(hidd[target]).float(),y[target])
            pair=target[:,1:]&target[:,:-1]
            future=F.cross_entropy(m.head(hidd[:,:-1][pair],True).float(),y[:,1:][pair]) if pair.any() else main.new_zeros(())
            loss=main+.12*future+.01*balance
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step();cpu.step()
        if step%50==0:print("step",step,"loss",round(main.item(),4),flush=True)
        if step%200==0 or step==start_step+steps:
            metrics=stats(score(m,dev))
            write_snapshot(out,m,opt,cpu,rng,step,h,metrics)
            print("dev",step,metrics,flush=True)


def main():
    p=argparse.ArgumentParser(description="Explicit, versioned MoteGPT SFT using the reviewed prepared corpus")
    p.add_argument("--run",required=True,help="new run ID; existing checkpoints are never replaced")
    p.add_argument("--steps",type=int,default=800)
    p.add_argument("--corpus",type=Path,default=ROOT/"continuation_data/v2-sft")
    group=p.add_mutually_exclusive_group()
    group.add_argument("--warm-start","--resume",action="store_true",help="load the selected delta only; --resume is an old alias")
    group.add_argument("--resume-run",help="resume from an immutable audited run snapshot into a new run")
    args=p.parse_args()
    train(args.steps,args.run,args.corpus,warm_start=args.warm_start,resume_run=args.resume_run)

if __name__=="__main__":main()

"""Runnable CPU micro experiments; no production weights, no network."""
from pathlib import Path
import argparse,hashlib,json,math,os,re,sys,time
import numpy as np
import torch
from torch.nn import functional as F
from .model import MicroDecoder,CONTEXT,VOCAB
from .data import dataset,fingerprint,TASKS

ROOT=Path(__file__).resolve().parents[1]
PRESETS={"quick":{"steps":96,"batch":8,"train_rows":2048,"test_rows":256},
         "study":{"steps":384,"batch":16,"train_rows":8192,"test_rows":512}}
def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def run_path(run):
    if type(run) is not str or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,47}",run):
        raise ValueError("Invalid run name")
    path=ROOT/"micro_runs"/run
    if path.resolve()!=path:raise ValueError("Unsafe run path")
    return path
def write_json(path,value):
    raw=(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,"wb") as stream:stream.write(raw);stream.flush();os.fsync(stream.fileno())

@torch.no_grad()
def evaluate(model,x,y,t,batch=32):
    model.eval();correct=np.zeros(4,dtype=np.int64);total=np.zeros(4,dtype=np.int64);loss=0.
    for i in range(0,len(x),batch):
        xx=torch.from_numpy(x[i:i+batch]); yy=torch.from_numpy(y[i:i+batch]);tt=t[i:i+batch]
        logits=model(xx);loss+=F.cross_entropy(logits,yy,reduction="sum").item()
        hit=(logits.argmax(-1)==yy).cpu().numpy()
        for k in range(4):correct[k]+=int(hit[tt==k].sum());total[k]+=int((tt==k).sum())
    return {"loss":loss/len(x),"accuracy":float(correct.sum()/total.sum()),"by_task":{name:{"correct":int(correct[i]),"total":int(total[i])} for i,name in enumerate(TASKS)}}

def train(args):
    p=PRESETS[args.preset]; path=run_path(args.run)
    path.parent.mkdir(exist_ok=True)
    path.mkdir(exist_ok=False)
    torch.manual_seed(args.seed);torch.set_num_threads(args.threads);torch.set_num_interop_threads(1)
    model=MicroDecoder(args.variant)
    count=sum(x.numel() for x in model.parameters())
    if count>1_000_000:raise ValueError("Parameter budget exceeded")
    # Dataset seeds fixed per model seed and identical across variants.
    tx,ty,tt,seen=dataset(701003+args.seed,p["train_rows"])
    vx,vy,vt,test_seen=dataset(881003+args.seed,p["test_rows"],seen,split="test")
    if seen[0]&test_seen[0] or seen[1]&test_seen[1]:raise ValueError("Split leakage")
    order=np.random.default_rng(991003+args.seed).permutation(len(tx))
    if p["steps"]*p["batch"]>len(tx):raise ValueError("Exposure exceeds frozen one-pass rows")
    exposure=order[:p["steps"]*p["batch"]]
    config={"variant":args.variant,"seed":args.seed,"preset":args.preset,"params":count,"dtype":"fp32","device":"cpu",
            "threads":args.threads,"context":CONTEXT,"batch":p["batch"],"steps":p["steps"],"train_unique":len(tx),
            "test_unique":len(vx),"train_sha":fingerprint(tx,ty,tt),"test_sha":fingerprint(vx,vy,vt),
            "exposure_sha":fingerprint(exposure),"task_names":list(TASKS),"dataset_version":"synthetic-v2-semantic-split","semantic_train_unique":len(seen[1]),"semantic_test_unique":len(test_seen[1]),"objective":"one free endpoint token per full prompt"}
    write_json(path/"config.json",config)
    opt=torch.optim.AdamW(model.parameters(),lr=.002,betas=(.9,.98),weight_decay=.01)
    model.train();start=time.perf_counter();loss_sum=0.;last=[];n=0
    for i in range(p["steps"]):
        if (path/"STOP").exists() or (path/"STOP").is_symlink():raise RuntimeError("Training STOP: no completed artifact")
        ids=exposure[i*p["batch"]:(i+1)*p["batch"]]
        x=torch.from_numpy(tx[ids]);target=torch.from_numpy(ty[ids])
        opt.zero_grad(set_to_none=True);logits=model(x);loss=F.cross_entropy(logits,target)
        if not torch.isfinite(loss).item():raise RuntimeError("Nonfinite loss")
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
        loss_sum+=loss.detach().item();last.append(loss.detach().item());n+=1
        if (i+1)%64==0:print(f"step={i+1} mean_loss={sum(last)/len(last):.5f}",flush=True);last=[]
    seconds=time.perf_counter()-start
    if any(not torch.isfinite(t).all().item() for t in model.parameters()):raise RuntimeError("Nonfinite weights")
    # Weights are finalized before evaluating the fixed heldout rows.
    weights=path/"weights.npz"
    with weights.open("xb") as file:
        np.savez(file,**{k:t.detach().cpu().numpy() for k,t in model.state_dict().items()})
        file.flush();os.fsync(file.fileno())
    check=sha(weights)
    e=evaluate(model,vx,vy,vt)
    result={**config,"actual_steps":n,"processed_input_tokens":n*p["batch"]*CONTEXT,
        "supervised_tokens":n*p["batch"],"seconds_train":seconds,"input_tokens_s":n*p["batch"]*CONTEXT/seconds,
        "supervised_tokens_s":n*p["batch"]/seconds,"train_loss_mean":loss_sum/n,"test":e,"weights_sha256":check,
        "torch":str(torch.__version__),"scope":"synthetic endpoint microexperiment; not chat, production MoteGPT, or CUDA"}
    write_json(path/"RESULT.json",result);print(json.dumps(result,sort_keys=True,allow_nan=False),flush=True)

def report(run):
    p=run_path(run);f=p/"RESULT.json"
    if not f.is_file() or f.is_symlink() or f.stat().st_size>64*1024:raise ValueError("No complete ordinary micro result")
    value=json.loads(f.read_text())
    w=p/"weights.npz"
    if not w.is_file() or w.is_symlink() or w.stat().st_size>16*1024**2 or sha(w)!=value.get("weights_sha256"):raise ValueError("Weights hash/size mismatch")
    return value
def predict(args):
    r=report(args.run);p=run_path(args.run)
    if not re.fullmatch(r"[0-9]+(?:,[0-9]+){63}",args.tokens):raise ValueError("Exactly 64 comma-separated token IDs")
    tokens=[int(i) for i in args.tokens.split(",")]
    if any(i>=VOCAB for i in tokens):raise ValueError("Token outside vocabulary")
    torch.set_num_threads(1);m=MicroDecoder(r["variant"]).eval()
    with np.load(p/"weights.npz",allow_pickle=False) as stored:
        target=m.state_dict()
        if set(stored.files)!=set(target):raise ValueError("Weights key mismatch")
        state={}
        for k,t in target.items():
            a=stored[k]
            if a.dtype!=np.float32 or tuple(a.shape)!=tuple(t.shape) or not np.isfinite(a).all():raise ValueError("Invalid weight tensor")
            state[k]=torch.from_numpy(a.copy())
        m.load_state_dict(state,strict=True)
    with torch.no_grad():pr=m(torch.tensor([tokens])).softmax(-1)[0]; i=int(pr.argmax())
    print(json.dumps({"token":i,"probability":float(pr[i]),"scope":r["scope"]}))
def main():
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False);sub=parser.add_subparsers(dest="cmd",required=True)
    p=sub.add_parser("train",allow_abbrev=False)
    p.add_argument("--preset",choices=PRESETS,required=True);p.add_argument("--run",required=True)
    p.add_argument("--variant",choices=("transformer","mote-hybrid"),required=True)
    p.add_argument("--seed",type=int,required=True);p.add_argument("--threads",type=int,default=2)
    p=sub.add_parser("inspect",allow_abbrev=False);p.add_argument("--run",required=True)
    p=sub.add_parser("predict",allow_abbrev=False);p.add_argument("--run",required=True);p.add_argument("--tokens",required=True)
    a=parser.parse_args()
    try:
        if a.cmd=="train":
            if not (1<=a.threads<=4 and 1<=a.seed<=1_000_000_000):raise ValueError("Invalid CPU threads or seed")
            train(a)
        elif a.cmd=="inspect":print(json.dumps(report(a.run),sort_keys=True,allow_nan=False))
        else:predict(a)
    except (OSError,ValueError,TypeError,KeyError,RuntimeError) as e:parser.error(str(e))
if __name__=="__main__":main()

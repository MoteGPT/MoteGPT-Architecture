"""T2 exact-run state and two-slot transaction. Local, independently pinned input."""
from dataclasses import dataclass
import hashlib,json,math,random,re,stat
from pathlib import Path
import torch
from checkpoint_contract import checked_load
from nexus.atomic import torch_state,json_state
from nexus.runlock import acquire
from nexus.train import validate_generated
from .tempo_checkpoints import pack,restore

SCHEMA="motegpt-next-n26-tempo-t2-run-v1"
SAMPLER="sha256-permutation-one-pass-v1"
OPTIMIZER="adamw-fp32-named-clipped1-v1"

def canonical(data):
    return json.dumps(data,sort_keys=True,separators=(",",":"),allow_nan=False).encode("utf-8")
def digest(data):
    return hashlib.sha256(canonical(data)).hexdigest()

def is_sha(value):
    return type(value) is str and re.fullmatch(r"[a-f0-9]{64}",value) is not None

def read_regular(path,cap):
    path=Path(path).absolute()
    if path.resolve()!=path:
        raise ValueError("Unsafe path")
    with path.open("rb") as f:
        import os
        st=os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode) or not 0<st.st_size<=cap:
            raise ValueError("Unexpected local regular-file size")
        data=f.read(cap+1)
    if not 0<len(data)<=cap:raise ValueError("Invalid local file size")
    return data

@dataclass(frozen=True,init=False)
class Plan:
    """Immutable, single-pass, deterministic row permutation. No inferred split."""
    rows:tuple
    counts:tuple
    _manifest_json:bytes
    def __init__(self,rows,*,source_sha,seed,context,copy_policy):
        if (not is_sha(source_sha) or type(seed) is not int or not 0<=seed<=2**31-1 or
            type(context) is not int or not 32<=context<=8192 or copy_policy not in ("all","source")):
            raise ValueError("Invalid T2 sampler contract")
        selected=[]
        for i,row in enumerate(rows):
            ids,start=validate_generated(list(row[0]),row[1])
            if len(ids)-1>context:continue
            if copy_policy=="source" and (ids[1]!=30002 or ids[2]==7376):continue
            # Explicit source never ages in non-source text; no-source rows
            # can't train this profile. One pass over eligible rows only.
            k=hashlib.sha256(f"{seed}:{i}".encode("ascii")).digest()
            selected.append((k,i,tuple(ids),start))
        if not selected:raise ValueError("No eligible canonical train rows")
        selected.sort(key=lambda x:(x[0],x[1]))
        rows=tuple((ids,start) for _,_,ids,start in selected)
        counts=[(0,0)]
        for ids,start in rows:
            prev=counts[-1]
            counts.append((prev[0]+len(ids)-start,prev[1]+len(ids)-1))
        manifest=dict(profile=SAMPLER,split="train",source_sha=source_sha,
            seed=seed,context=context,copy_policy=copy_policy,rows=len(rows),
            schedule_sha=digest([[i,list(ids),start] for _,i,ids,start in selected]),
            eligible_assistant_tokens=counts[-1][0],eligible_input_tokens=counts[-1][1])
        object.__setattr__(self,"rows",rows)
        object.__setattr__(self,"counts",tuple(counts))
        object.__setattr__(self,"_manifest_json",canonical(manifest))
    @property
    def manifest(self):
        # Returned JSON is a fresh copy; mutating it cannot rebind the plan.
        return json.loads(self._manifest_json)
    def state(self,cursor):
        if type(cursor) is not int or not 0<=cursor<=len(self.rows):
            raise ValueError("Invalid T2 sampler cursor")
        target,total=self.counts[cursor]
        return dict(cursor=cursor,assistant_tokens=target,input_tokens=total,schedule_sha=self.manifest["schedule_sha"])
    def validate(self,state):
        if type(state) is not dict or set(state)!={"cursor","assistant_tokens","input_tokens","schedule_sha"}:
            raise ValueError("Invalid T2 sampler state fields")
        expected=self.state(state["cursor"])
        if any(type(state[k]) is not type(v) or state[k]!=v for k,v in expected.items()):
            raise ValueError("Impossible sampler exposure/cursor")

def make_optimizer(side,lr):
    if type(lr) not in (int,float) or not math.isfinite(lr) or not 0<lr<=.01:
        raise ValueError("Invalid T2 learning rate")
    return torch.optim.AdamW(side.parameters(),lr=lr,betas=(.9,.98),eps=1e-8,weight_decay=.01,foreach=False,fused=False)

def _fp32(t,shape):
    return (type(t) is torch.Tensor and t.device.type=="cpu" and t.layout==torch.strided and
            t.dtype==torch.float32 and t.shape==shape and bool(t.isfinite().all()))

def _order(side,opt):
    names=dict(side.named_parameters())
    if (type(opt) is not torch.optim.AdamW or len(opt.param_groups)!=1 or
        [id(p) for p in opt.param_groups[0]["params"]]!=[id(p) for p in names.values()]):
        raise ValueError("T2 optimizer layout/order mismatch")
    # Validate hyperparameters, not only parameter count.
    g=opt.param_groups[0];reference=make_optimizer(side,g["lr"]).param_groups[0]
    if {k:v for k,v in g.items() if k!="params"}!={k:v for k,v in reference.items() if k!="params"}:
        raise ValueError("Noncanonical T2 AdamW settings")
    return names

def pack_optimizer(side,opt,cursor):
    names=_order(side,opt)
    out={}
    if cursor==0:
        if opt.state:raise ValueError("Fresh T2 optimizer has unexpected state")
        return out
    if set(opt.state)!=set(names.values()):raise ValueError("T2 optimizer leaf state mismatch")
    for name,p in names.items():
        state=opt.state[p]
        if set(state)!={"step","exp_avg","exp_avg_sq"}:
            raise ValueError("Unexpected T2 optimizer tensors")
        out[name]={k:v.detach().to(device="cpu",copy=True).contiguous() for k,v in state.items()}
    validate_optimizer(side,out,cursor)
    return out

def validate_optimizer(side,state,cursor):
    names=dict(side.named_parameters())
    if type(state) is not dict or set(state)!=(set(names) if cursor else set()):
        raise ValueError("T2 named optimizer keys mismatch")
    for name,values in state.items():
        if type(values) is not dict or set(values)!={"step","exp_avg","exp_avg_sq"}:
            raise ValueError("Invalid T2 optimizer state")
        if (not _fp32(values["step"],torch.Size([])) or values["step"].item()!=cursor or
            not _fp32(values["exp_avg"],names[name].shape) or
            not _fp32(values["exp_avg_sq"],names[name].shape) or
            bool(values["exp_avg_sq"].lt(0).any())):
            raise ValueError("Impossible T2 optimizer geometry/moment/step")

def restore_optimizer(side,lr,state,cursor):
    opt=make_optimizer(side,lr)
    validate_optimizer(side,state,cursor)
    for name,p in side.named_parameters():
        if name in state:
            old=state[name]
            opt.state[p]={"step":old["step"].clone(),
                **{k:old[k].to(device=p.device,copy=True) for k in ("exp_avg","exp_avg_sq")}}
    return opt

def _byte_rng(value):
    return type(value) is torch.Tensor and value.device.type=="cpu" and value.dtype==torch.uint8 and value.layout==torch.strided and value.ndim==1 and 0<value.numel()<=65536

def pack_rng(device):
    return dict(cpu=torch.random.get_rng_state(),python=random.getstate(),
                cuda=torch.cuda.get_rng_state(device) if device.type=="cuda" else None)

def validate_rng(state,device):
    if type(state) is not dict or set(state)!={"cpu","python","cuda"} or not _byte_rng(state["cpu"]):
        raise ValueError("Invalid T2 RNG state")
    cpu=torch.Generator(device="cpu");cpu.set_state(state["cpu"])
    py=random.Random();py.setstate(state["python"])
    if device.type=="cuda":
        if not _byte_rng(state["cuda"]):raise ValueError("Invalid CUDA RNG checkpoint")
        gen=torch.Generator(device=device);gen.set_state(state["cuda"])
    elif state["cuda"] is not None:
        raise ValueError("CPU checkpoint cannot contain CUDA RNG")

def restore_rng(state,device):
    # Called only after independently validating all recovered run state.
    validate_rng(state,device)
    torch.random.set_rng_state(state["cpu"])
    random.setstate(state["python"])
    if device.type=="cuda":torch.cuda.set_rng_state(state["cuda"],device)

def open_run(path,resume):
    path=Path(path).absolute()
    if path.resolve()!=path:raise ValueError("Unsafe T2 run path")
    path.mkdir(parents=True,exist_ok=True)
    lock=acquire(path/"training.lock")
    try:
        receipt=path/"latest.json"
        if receipt.is_symlink():raise ValueError("Unsafe T2 receipt")
        if resume and not receipt.is_file():raise ValueError("No complete T2 checkpoint")
        if not resume and (receipt.exists() or any(path.glob("tempo-*"))):
            raise ValueError("Existing T2 run/artifacts; use --resume-sha or a fresh name")
        return lock
    except BaseException:
        lock.close();raise

def reject_bank_anchor(anchor):
    if type(anchor) is dict:
        profile=anchor.get("backend")
        if ((type(profile) is dict and profile.get("name")=="banktiles-cpu-fp32-v1") or
            profile=="banktiles-cpu-fp32-v1" or anchor.get("bank_ancestry") is True):
            raise ValueError("BankTiles-trained/derived anchor is not verified for Tempo checkpoint/export")


def commit(path,side,binding,opt,config,plan,cursor,previous_slot):
    reject_bank_anchor(config.get("anchor"))
    if type(previous_slot) is not int or previous_slot not in (0,1):
        raise ValueError("Invalid T2 snapshot slot")
    sampler=plan.state(cursor)
    if cursor<1:raise ValueError("No completed T2 update")
    device=next(side.parameters()).device
    if opt.param_groups[0]["lr"]!=config["lr"]:raise ValueError("T2 learning rate mismatch")
    rng=pack_rng(device);validate_rng(rng,device)
    payload=dict(schema=SCHEMA,run=config,sampler=sampler,side=pack(side,binding),
        optimizer=pack_optimizer(side,opt,cursor),rng=rng)
    slot=1-previous_slot
    sha=torch_state(path/f"tempo-{slot}.pt",payload)
    receipt=dict(schema=SCHEMA,slot=slot,sha256=sha,run=config,sampler=sampler)
    json_state(path/"latest.json",receipt)
    return receipt

def load_run(path,expected_sha,*,binding,geometry,config,plan,device):
    """No mutation of existing model; validate all externally bound fields first."""
    reject_bank_anchor(config.get("anchor"))
    if not is_sha(expected_sha):raise ValueError("Independent latest checkpoint SHA required")
    info=json.loads(read_regular(path/"latest.json",128*1024))
    if (type(info) is not dict or set(info)!={"schema","sha256","slot","run","sampler"} or
        info["schema"]!=SCHEMA or info["sha256"]!=expected_sha or
        type(info["slot"]) is not int or info["slot"] not in (0,1) or
        canonical(info["run"])!=canonical(config)):
        raise ValueError("T2 receipt/config/SHA mismatch")
    plan.validate(info["sampler"])
    cursor=info["sampler"]["cursor"]
    if cursor<1:raise ValueError("Untrained T2 checkpoint")
    payload=checked_load(path/f"tempo-{info['slot']}.pt",root=path,sha256=expected_sha,max_bytes=16*1024**2)
    if (type(payload) is not dict or set(payload)!={"schema","run","sampler","side","optimizer","rng"} or
        payload["schema"]!=SCHEMA or canonical(payload["run"])!=canonical(config) or
        canonical(payload["sampler"])!=canonical(info["sampler"])):
        raise ValueError("T2 payload/manifest mismatch")
    # Fresh CPU module. Never cast or overwrite a live frozen source model.
    side=restore(payload["side"],binding=binding,config=geometry)
    validate_optimizer(side,payload["optimizer"],cursor)
    validate_rng(payload["rng"],device)
    side=side.to(device)
    opt=restore_optimizer(side,config["lr"],payload["optimizer"],cursor)
    restore_rng(payload["rng"],device)
    return side,opt,info

"""Canonical N30 replay receipts; bool/int/float aliases reject. CPU-only by design."""
from pathlib import Path
import hashlib,json
import torch
from . import preflight as pf
from . import replay30_encoder as enc

ROOT=Path(__file__).resolve().parent.parent
PINS={**{k:v for k,v in pf.STRIPE_SOURCE_PINS.items() if k!="nexus/stripe_ce.py"},**enc.N28_SOURCE_PINS,
      "nexus/train.py":"7ff651368280ee212db44f207f404387d151ac83beefd210d34735d5efa99fbf",
      "nexus/preflight.py":"4fe65123f0618b6f3f95ab41fc22a86a6ab9658fea07d43696d141973c853e1c",
      "nexus/replay30_encoder.py":"a3c85b8c2a988933ff33a35fcf7aa674fd430430c076fd2280f5355440508b31",
      "nexus/replay30_engine.py":"8754201ed0227555f0a489b300f369c9da462569c7a5f4995df81bfa1a19bebd",
      "nexus/train_n30.py":"dc316841530987627bddeba71f3e3235b69df67f94fd3217861fff2307c2e1e9"}
PINNED_TORCH="2.11.0+cpu"
def canonical(v):
    return json.dumps(v,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False)
def same(a,b):return canonical(a)==canonical(b)
def sha(raw):return hashlib.sha256(raw).hexdigest()
def check_src():
    for name,digest in PINS.items():
        f=ROOT/name
        if f.resolve()!=f or sha(f.read_bytes())!=digest:raise ValueError("N30 source mismatch: "+name)
    return sha(canonical({**PINS,"nexus/replay30_profile.py":sha(Path(__file__).read_bytes())}).encode("ascii"))
def int_range(v,lo,hi):return type(v) is int and lo<=v<=hi
def runtime():
    return {**pf.bank_runtime_identity(torch),"ftz_probe":list(enc._ftz_signature()),
            "flash":torch.backends.cuda.flash_sdp_enabled(),"efficient":torch.backends.cuda.mem_efficient_sdp_enabled(),
            "math":torch.backends.cuda.math_sdp_enabled(),"cudnn_sdp":torch.backends.cuda.cudnn_sdp_enabled(),
            "reduced_sdp":torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed(),
            "autocast_cache":torch.is_autocast_cache_enabled()}
def make(span,mode,geometry,batch,context,smoke=False):
    p=dict(name="flat-groups-v1",span=span,passes=2,mode=mode,effect="inert-head" if mode=="head" else "grouped-adapter-replay",
           dtype="cpu-fp32",precision="highest",torch=PINNED_TORCH,threads=torch.get_num_threads(),runtime=runtime(),
           geometry=dict(geometry),context=context,batch=batch,smoke=smoke,sources=check_src())
    validate(p)
    return p
def validate(p):
    if (type(p) is not dict or set(p)!={"name","span","passes","mode","effect","dtype","precision","torch","threads","runtime","geometry","context","batch","smoke","sources"} or
        p["name"]!="flat-groups-v1" or not int_range(p["span"],2,11) or not int_range(p["passes"],2,2) or
        p["mode"] not in ("head","lora","qlora") or p["effect"]!=("inert-head" if p["mode"]=="head" else "grouped-adapter-replay") or
        p["dtype"]!="cpu-fp32" or p["precision"]!="highest" or p["torch"]!=PINNED_TORCH or not int_range(p["threads"],1,8) or
        not int_range(p["batch"],1,16) or not int_range(p["context"],128,8192) or type(p["smoke"]) is not bool or
        type(p["sources"]) is not str or p["sources"]!=check_src()):
        raise ValueError("Invalid N30 replay profile")
    g=p["geometry"]
    if (type(g) is not dict or set(g)!={"microbatch","query_chunk","token_budget","activation_checkpoint"} or
        not int_range(g["microbatch"],1,16) or not int_range(g["query_chunk"],4,128) or not int_range(g["token_budget"],128,8192)
        or type(g["activation_checkpoint"]) is not bool):raise ValueError("Invalid N30 replay geometry")
    r=p["runtime"];keys={"ftz_probe","flash","efficient","math","cudnn_sdp","reduced_sdp","autocast_cache"}
    if (type(r) is not dict or not keys<=r.keys() or any(type(r[k]) is not bool for k in keys-{"ftz_probe"}) or
        type(r["ftz_probe"]) is not list or len(r["ftz_probe"])!=2 or any(type(i) is not int for i in r["ftz_probe"])):
        raise ValueError("Invalid N30 runtime")
    pf.bank_runtime_contract({k:v for k,v in r.items() if k not in keys})
    if (r["platform"],r["machine"])!=("linux","x86_64"):raise ValueError("N30 flat replay validated only on x86_64 Linux CPU")
def verify_runtime(p):
    validate(p)
    if (str(torch.__version__)!=PINNED_TORCH or torch.is_autocast_enabled("cpu") or torch.get_default_dtype()!=torch.float32 or
        str(torch.get_default_device())!="cpu" or torch.get_float32_matmul_precision()!="highest" or
        torch.get_num_threads()!=p["threads"] or not same(runtime(),p["runtime"])):
        raise ValueError("N30 runtime differs: only matching CPU PyTorch 2.11.0+cpu FP32, no autocast")
def validate_training(t):
    p=t.get("replay_profile")
    validate(p)
    if (p["smoke"] or t.get("head_precision")!="fp32" or t.get("backbone")!="grouped" or
        t.get("peft",{}).get("mode")!=p["mode"] or any(k in t for k in (*pf.STRIPE_AUX,"training_backend","warm_start","curriculum")) or
        not same(t.get("geometry"),p["geometry"]) or not same(t.get("batch"),p["batch"]) or not same(t.get("context"),p["context"])):
        raise ValueError("N30 replay checkpoint/configuration disagree or unsupported combination")

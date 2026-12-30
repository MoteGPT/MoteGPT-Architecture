"""Opt-in TempoTrace T2 trainer and resume. Frozen verified N24; no promotion.

Production: use independently recorded N24 adapter hash + canonical train split.
QA fixture runs are explicitly segregated and never usable as production.
"""
import argparse
from datetime import datetime,timezone,timedelta
import hashlib,json,os,re,sys,time,platform
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
HOME=ROOT/"nexus"
RUN_HOME=HOME/"tempo_runs"
MSK=timezone(timedelta(hours=3))
T2_MODULES=("tempo_train.py","tempo_train_state.py","tempo_side_train.py","tempo_trace.py","tempo_checkpoints.py","tempo_parent.py")

def sha(path):
    if path.resolve()!=path or not path.is_file():raise ValueError(f"Unsafe required source path {path.name}")
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def verify_source(release_sha,patch_sha):
    from . import release_stage,preflight
    from .tempo_parent import N25_ARCHIVE_SHA,N25_MANIFEST_SHA,N25_PINS,N26_CHAT_SHA
    result=release_stage.verify_directory(ROOT,release_sha,patch_sha,source_only=False)
    if result["revision"]!="N26":raise ValueError("Tempo train/resume/chat/export is pinned to the separate exact N26-R2 release; N28 core does not rebind Tempo provenance")
    preflight.code_check(ROOT,ROOT/"NEXUS_PATCH_MANIFEST.json",patch_sha,lambda:False)
    for name,pin in {**N25_PINS,"nexus/chat.py":N26_CHAT_SHA}.items():
        if sha(ROOT/name)!=pin:raise ValueError(f"N26 differs from sealed N25 dependency: {name}")
    preflight.verify_stripe_sources(ROOT)
    return dict(revision="N26",release_manifest_sha256=release_sha,patch_manifest_sha256=patch_sha,
                n25_archive_sha256=N25_ARCHIVE_SHA,n25_manifest_sha256=N25_MANIFEST_SHA,
                modules={f:{"sha256":sha(HOME/f)} for f in T2_MODULES})

def _sha_string(x):
    return isinstance(x,str) and re.fullmatch(r"[a-f0-9]{64}",x) is not None

def _load_rows(stop):
    from nexus import base
    from data_contract import validate_example,TOKENIZER_SHA
    from .tempo_train_state import read_regular
    folder=ROOT/"continuation_data/v2-sft"
    m=json.loads(read_regular(folder/"manifest.json",1024*1024))
    meta=m["outputs"]["train.jsonl"]
    if m["tokenizer"]["sha256"]!=TOKENIZER_SHA or meta["sha256"]!=base.TRAIN_SHA or meta["examples"]!=7950:
        raise ValueError("T2 requires pinned train split and tokenizer")
    if stop():raise TimeoutError("STOP/deadline before reading train data")
    raw=read_regular(folder/"train.jsonl",64*1024**2)
    if hashlib.sha256(raw).hexdigest()!=base.TRAIN_SHA:
        raise ValueError("T2 train file differs from reviewed bytes")
    rows=[]
    for line in raw.splitlines():
        if stop():raise TimeoutError("STOP/deadline while validating train data")
        if not 0<len(line)<=32768:raise ValueError("Invalid train example size")
        item=json.loads(line)
        rows.append(validate_example(item["ids"],item["resp_start"]))
    if len(rows)!=7950:raise ValueError("Invalid pinned train count")
    return rows,base.TRAIN_SHA

def anchor_backend(training,allow_stripe=False):
    from .preflight import training_backend_contract,has_bank_ancestry
    backend=training_backend_contract(training)
    if has_bank_ancestry(training):raise ValueError("BankTiles-trained/derived anchors are not verified for Tempo; use separate exact N26-R2 anchor")
    if backend is not None and not allow_stripe:
        raise ValueError("A Stripe-trained frozen anchor requires explicit --allow-stripe-frozen-anchor")
    if backend is None and allow_stripe:
        raise ValueError("Stripe-anchor opt-in requires an actual matching Stripe receipt")
    return backend

def _load_anchor(adapter,expected,device,stop,*,allow_stripe=False):
    import torch
    from nexus import base,train,peft,curriculum,rank_profile
    from nexus.head import NexusHead,ARCH
    from checkpoint_contract import checked_load
    from .tempo_checkpoints import Binding
    from .tempo_train_state import digest,read_regular
    if not adapter or not _sha_string(expected) or adapter.lower().startswith(("qa_","do_not_use","fixture_")):
        raise ValueError("Select an explicitly verified trained N24 adapter, not QA")
    path=train.directory(adapter)
    info=json.loads(read_regular(path/"latest.json",2*1024**2))
    if (type(info) is not dict or info.get("arch")!=ARCH or info.get("base")!=base.BASE_ID or
        type(info.get("training")) is not dict or info["training"].get("fixture") or
        (info["training"].get("curriculum") or {}).get("fixture") or
        info.get("sha256")!=expected or type(info.get("slot")) is not int or info["slot"] not in (0,1)):
        raise ValueError("Frozen adapter does not match independently recorded SHA")
    anchor_backend(info["training"],allow_stripe)
    # Open that exact, independently pinned file, not any future latest slot.
    if stop():raise TimeoutError("STOP/deadline before N24 adapter load")
    ck=checked_load(path/f"adapter-{info['slot']}.pt",root=path,sha256=expected,max_bytes=256*1024**2)
    for k in ("arch","base","training","step","targets"):
        if ck[k]!=info[k]:raise ValueError("N24 adapter receipt mismatch")
    if (type(ck["step"]) is not int or ck["step"]<1 or type(ck["targets"]) is not int or ck["targets"]<1 or
        ck.get("sampler")!=info.get("sampler") or ck["training"].get("fixture") or
        (ck["training"].get("curriculum") or {}).get("fixture")):
        raise ValueError("Untrained or invalid N24 adapter")
    training=ck["training"]
    backend=anchor_backend(training,allow_stripe)
    manifest=training.get("curriculum")
    if manifest is not None:
        sampler=ck.get("sampler")
        if (type(manifest) is not dict or manifest.get("split")!="train" or manifest.get("fixture") or
            manifest.get("sha256")!=curriculum.digest({k:v for k,v in manifest.items() if k!="sha256"}) or
            type(sampler) is not dict or sampler.get("manifest_sha")!=manifest["sha256"] or
            sampler.get("run_steps")!=ck["step"] or sampler.get("run_targets")!=ck["targets"] or
            manifest.get("tokenizer_sha")!=base.BASE_ID["tokenizer"] or manifest.get("source_sha")!=base.TRAIN_SHA):
            raise ValueError("Invalid N24 curriculum anchor lineage")
    elif "sampler" in ck:
        raise ValueError("Unexpected N24 sampler")
    for contract in (train.segment_contract,train.rank_contract,train.retrieval_contract,train.teacher_contract,
                     train.status_contract,train.counterfactual_contract,train.depth_contract,train.reader_contract):
        contract(training)
    spec=peft.Spec(**training.get("peft",{}))
    if spec.rank_profile!=rank_profile.UNIFORM:
        raise ValueError("T2 supports uniform PEFT/head only; N24 static-rank validators require trainable A/B")
    # T2 deliberately only accepts the locally pinned original chain. No
    # derived NF4-only import, raw base, W8, merged adapter or random fallback.
    for rel in ("v2/selected.pt","runs/expand100/chat100.pt","runs/motegpt_sft/dec18_v2_night/resume-1.pt","runs/p20/final.pt"):
        p=ROOT/rel
        if p.resolve()!=p or not p.is_file():raise FileNotFoundError("Verified original N24 weight chain is required")
    model=base.load_for(spec,str(device),persist_quant=False,training=False,stop=stop)
    if getattr(model,"_nexus_verified_source",None)!=base.BASE_ID:
        raise ValueError("Unverified or compact-only original weight source")
    head=NexusHead(copy_policy=training.get("copy_policy","all"),
        refine_steps=training.get("refine_steps",2),
        reader_policy=train.reader_contract(training),
        answerability=bool(training.get("answerability_supervision"))).float().to(device)
    train.apply_checkpoint(ck,head,base_model=model)
    del ck
    binding=Binding(digest(dict(source=base.BASE_ID,initialization=training.get("qlora_init","standard"),
                               quantized=training.get("quantized"),residual=training.get("residual"),anchor_backend=backend)),
                    expected,base.BASE_ID["tokenizer"],head.copy_policy,head.reader_policy)
    return model,head,binding,dict(mode=spec.mode,source="verified-original-N24",step=info["step"],backend=backend if backend is not None else "dense-n24")

def _load_fixture(mode):
    from nexus import fixture,base
    from .tempo_checkpoints import Binding
    from .tempo_train_state import digest
    net,head,_,_,_=fixture.create(mode,"source")
    b=Binding(digest(["Tiny",614,mode]),digest(["UNTRAINED_QA_FIXTURE",614,mode]),
              base.BASE_ID["tokenizer"],head.copy_policy,head.reader_policy,fixture=True)
    rows=[]
    fixtures=[("Which color?","The mug is amber.","Amber."),("Code?","Code violet.","Violet."),
              ("How many?","There are 17 boxes.","17."),("Which room?","The dog is in room twelve.","Room twelve."),
              ("What color?","A"+" text"*2040+" The sign is green.","Green.")]
    for q,src,ans in fixtures:
        p=base.prompt(q,src);rows.append((p+base.TOKEN.encode(ans).ids+[7376,30001],len(p)))
    return net,head,b,dict(mode=mode,source="UNTRAINED_QA_FIXTURE",step=0),rows,digest(rows)

def _run_path(name,fixture):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,47}",name or ""):
        raise ValueError("Explicit safe --run name required")
    special=name.lower().startswith(("qa_","fixture_","do_not_use"))
    if special!=bool(fixture):raise ValueError("QA run names must start qa_; no QA names in production")
    path=RUN_HOME/name
    if path.resolve()!=path:raise ValueError("Unsafe T2 run path")
    return path

def _stopper(path,deadline,reserve):
    def stopped():
        if datetime.now(timezone.utc)>=deadline-timedelta(seconds=reserve):return True
        try:(path/"STOP").lstat()
        except FileNotFoundError:return False
        return True
    return stopped

def _night_delay(device,started,stop):
    if device.type!="cuda":return
    if not (datetime.now(MSK).hour>=23 or datetime.now(MSK).hour<10):return
    end=time.monotonic()+(time.monotonic()-started)*(1/.60-1.)
    while not stop() and time.monotonic()<end:
        time.sleep(min(.5,max(0.,end-time.monotonic())))

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-manifest-sha",required=True,help="Independent N26 release manifest SHA")
    parser.add_argument("--patch-manifest-sha",required=True,help="Independent N26 cumulative patch manifest SHA")
    parser.add_argument("--verify-source",action="store_true",help="Verify N26 full source, inherited N25 pins and exact Stripe dependencies")
    parser.add_argument("--run",help="Separate nexus/tempo_runs/<name> (never inherited nexus/runs)")
    parser.add_argument("--fixture",choices=("head","lora","qlora"),help="Random Tiny QA ONLY; qa_ name required. CPU, not production")
    parser.add_argument("--adapter",help="Locally verified trained N24 run name in this isolated copy")
    parser.add_argument("--adapter-sha",help="Independent SHA-256 for the exact adapter slot")
    parser.add_argument("--allow-stripe-frozen-anchor",action="store_true",help="Explicit N25 Stripe-trained weight anchor only; NEVER a joint Stripe+Tempo objective")
    parser.add_argument("--resume-sha",help="SHA-256 of last independently recorded committed T2 slot")
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("--threads",type=int,default=2)
    parser.add_argument("--rank",type=int)
    parser.add_argument("--block",type=int,default=64)
    parser.add_argument("--context",type=int,default=2048)
    parser.add_argument("--query-chunk",type=int,default=16)
    parser.add_argument("--seed",type=int,default=31)
    parser.add_argument("--lr",type=float,default=.001)
    parser.add_argument("--max-steps",type=int,help="Absolute total committed steps; never beyond one selected train pass")
    parser.add_argument("--deadline",help="ISO timestamp with timezone; production stops with two-minute reserve")
    parser.add_argument("--vram-budget-mib",type=int,default=6144)
    a=parser.parse_args(argv)
    try:implementation=verify_source(a.release_manifest_sha,a.patch_manifest_sha)
    except (OSError,ValueError) as exc:parser.error(str(exc))
    if a.verify_source:
        print(json.dumps(dict(status="passed exact N26/N25 and Stripe dependency pins",implementation=implementation)),flush=True);return
    if (not a.max_steps or not 1<=a.max_steps<=100000 or not 1<=a.threads<=8 or
        not 0<=a.seed<=2**31-1 or not 32<=a.context<=8192 or not 1<=a.query_chunk<=128 or
        not a.deadline or not 1<=a.block<=256 or (a.rank is not None and not 1<=a.rank<=256) or
        (a.resume_sha is not None and not _sha_string(a.resume_sha))):
        parser.error("Explicit bounded max steps, timezone-aware deadline and valid training geometry required")
    if bool(a.fixture)==bool(a.adapter) or (a.fixture and (a.device!="cpu" or a.adapter_sha or a.allow_stripe_frozen_anchor)) or (a.adapter and not _sha_string(a.adapter_sha)):
        parser.error("Choose either CPU QA fixture or independently SHA-pinned trained N24 adapter")
    try:
        deadline=datetime.fromisoformat(a.deadline)
        if deadline.tzinfo is None:raise ValueError("Deadline timezone required")
        path=_run_path(a.run,a.fixture)
    except ValueError as exc:parser.error(str(exc))
    stop=_stopper(path,deadline,0 if a.fixture else 120)
    if stop():parser.error("STOP or deadline reached before preparation")
    # Check what actually exists before heavy model preparation; acquire final
    # lock after verification, then repeat run/no-clobber checks.
    if a.resume_sha and not (path/"latest.json").is_file():parser.error("No resumable T2 checkpoint")
    if not a.resume_sha and ((path/"latest.json").exists() or any(path.glob("tempo-*"))):
        parser.error("Existing T2 checkpoint/artifacts; use --resume-sha or fresh name")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    import random,torch
    from nexus import base,peft
    from nexus.engine import configure_cuda,StepCancelled
    from .tempo_trace import TempoConfig,TempoTrace
    from .tempo_side_train import optimize_row,OBJECTIVE
    from .tempo_train_state import Plan,make_optimizer,open_run,commit,load_run,OPTIMIZER
    torch.set_num_threads(a.threads)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    device=torch.device("cuda:0" if a.device=="cuda" else "cpu")
    if device.type=="cuda":
        if not torch.cuda.is_available():parser.error("CUDA unavailable")
        torch.cuda.set_device(device)
        configure_cuda(a.vram_budget_mib)
    try:
        if a.fixture:
            net,head,binding,anchor,rows,source_sha=_load_fixture(a.fixture)
        else:
            rows,source_sha=_load_rows(stop)
            net,head,binding,anchor=_load_anchor(a.adapter,a.adapter_sha,device,stop,allow_stripe=a.allow_stripe_frozen_anchor)
        if stop():raise TimeoutError("STOP/deadline after source preparation")
        peft.training(net,False)
        net.eval().requires_grad_(False);head.eval().requires_grad_(False)
        geometry=TempoConfig(width=head.cfg.width,rank=a.rank if a.rank is not None else (8 if a.fixture else 32),block=a.block)
        plan=Plan(rows,source_sha=source_sha,seed=a.seed,context=min(a.context,head.cfg.context),copy_policy=head.copy_policy)
        del rows
        if a.max_steps>len(plan.rows):raise ValueError(f"Exceeds one-pass sampler: {len(plan.rows)} eligible examples")
        runtime=dict(device=str(device),torch_version=str(torch.__version__),threads=a.threads,
                     platform=sys.platform,machine=platform.machine(),cpu_capability=torch.backends.cpu.get_cpu_capability(),
                     interop_threads=torch.get_num_interop_threads(),
                     device_name=torch.cuda.get_device_name(device) if device.type=="cuda" else "cpu",
                     capability=list(torch.cuda.get_device_capability(device)) if device.type=="cuda" else None,
                     cuda_version=torch.version.cuda if device.type=="cuda" else None,
                     deterministic=True,backbone_amp="bf16" if device.type=="cuda" else "fp32")
        # No raw geometry/adaptor defaults inferred from checkpoint payload.
        from dataclasses import asdict
        config=dict(implementation=implementation,fixture=bool(a.fixture),anchor=anchor,binding=asdict(binding),
            geometry={**asdict(geometry),"half_lives":list(geometry.half_lives)},refine_steps=head.refine_steps,
            runtime=runtime,objective=OBJECTIVE,optimizer=OPTIMIZER,seed=a.seed,lr=a.lr,
            query_chunk=a.query_chunk,sampler=plan.manifest,segments="prefix2048-1024-256-v2",
            new_objectives="NONE: T2 mixture-only, no Stripe or joint LoRA/N24 losses")
        base.prepare_projection(net)
        if stop():raise TimeoutError("STOP/deadline before run lock")
        with open_run(path,bool(a.resume_sha)):
            if a.resume_sha:
                side,opt,info=load_run(path,a.resume_sha,binding=binding,geometry=geometry,config=config,plan=plan,device=device)
                cursor=info["sampler"]["cursor"];slot=info["slot"]
                if a.max_steps<cursor:raise ValueError("Requested total step precedes checkpoint")
                print(json.dumps(dict(event="resumed",step=cursor,sha256=info["sha256"],fixture=bool(a.fixture))),flush=True)
            else:
                random.seed(a.seed);torch.manual_seed(a.seed)
                if device.type=="cuda":torch.cuda.manual_seed(a.seed)
                side=TempoTrace(geometry).to(device);opt=make_optimizer(side,a.lr)
                cursor=0;slot=1
            if a.fixture:print("QA ONLY: random Tiny weights, synthetic examples; never release/use as production.",flush=True)
            print(json.dumps(dict(event="prepared",parameters=sum(p.numel() for p in side.parameters()),eligible_rows=len(plan.rows),
                    eligible_targets=plan.manifest["eligible_assistant_tokens"],fixture=bool(a.fixture),device=str(device))),flush=True)
            while cursor<a.max_steps:
                if stop():break
                started=time.monotonic()
                # optimize_row checks STOP at each encoder/scan/query/reverse
                # block and immediately before AdamW. Interrupted updates stay
                # uncommitted; if STOP lands after AdamW, finish the tiny atomic
                # transaction for that already completed step.
                try:
                    loss,count=optimize_row(net,head,side,opt,plan.rows[cursor],a.query_chunk,stop)
                except StepCancelled:break
                if count!=len(plan.rows[cursor][0])-plan.rows[cursor][1]:raise RuntimeError("Assistant target count mismatch")
                if device.type=="cuda":torch.cuda.synchronize(device)
                receipt=commit(path,side,binding,opt,config,plan,cursor+1,slot)
                cursor+=1;slot=receipt["slot"]
                print(json.dumps(dict(event="committed",step=cursor,loss=loss,sha256=receipt["sha256"],
                       assistant_tokens=receipt["sampler"]["assistant_tokens"],input_tokens=receipt["sampler"]["input_tokens"])),flush=True)
                _night_delay(device,started,stop)
            print(json.dumps(dict(event="stopped" if stop() else "complete",step=cursor,
                                 run=str(path.relative_to(ROOT)),fixture=bool(a.fixture))),flush=True)
    except (OSError,ValueError,RuntimeError,TimeoutError,FloatingPointError) as exc:
        parser.error(str(exc))

if __name__=="__main__":main()

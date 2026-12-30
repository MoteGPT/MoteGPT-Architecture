"""N30 opt-in training CLI; the N28 trainer and all archived dependencies stay unchanged.
Default/explicit layer-reference invokes the unchanged legacy process. Flat runs
use a distinct root and never silently fall back or resume another profile."""
import argparse,sys,subprocess,json,re
from pathlib import Path
from . import train as legacy, replay30_profile as rp
from .replay30_engine import optimize_flat
from .train import (Execution,HiddenCache,LEGACY_READER,MSK,NexusHead,READER_POLICIES,SEGMENT_PROFILE,SOURCE_READER,StepCancelled,TRAIN,adapters,adopt_n6_aux,answerability,argparse,backend_model_contract,backend_profiles,batch_rows,configure_cuda,counterfactual,curriculum,datetime,depth_consistency,frozen,grounded_smoke_row,grounding,json,json_state,open_run,partial,prepared,procedural,random,rank_profiles,reader_contract,retention,state_mix,step_depth,time,timedelta,torch,warm_start)
HOME=Path(__file__).resolve().parent/"flat_n30"

def directory(run):
    if type(run) is not str or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,47}",run):raise ValueError("Invalid N30 run name")
    path=HOME/"runs"/run
    if path.resolve()!=path:raise ValueError("Unsafe N30 run path")
    return path

def save_state(path,head,opt,config,step,targets,**kw):
    rp.validate_training(config)
    rp.verify_runtime(config["replay_profile"])
    return legacy.save_state(path,head,opt,config,step,targets,**kw)

def adapter_info(path):
    info=legacy.adapter_info(path)
    rp.validate_training(info["training"])
    return info

def read_checkpoint(path,allow_fixture=False):
    info,ck=legacy.read_checkpoint(path,allow_fixture=allow_fixture)
    rp.validate_training(info["training"]);rp.validate_training(ck["training"])
    if not rp.same(ck["training"],info["training"]):raise ValueError("N30 canonical checkpoint/manifest mismatch")
    return info,ck

def load_state(path,head,*,optimizer,configuration,base_model,sampler=None,allow_fixture=False,receipt_stop=None):
    rp.validate_training(configuration);rp.verify_runtime(configuration["replay_profile"])
    _,ck=read_checkpoint(path,allow_fixture=allow_fixture)
    if not rp.same(ck["training"],configuration):raise ValueError("N30 resume config differs")
    return legacy.apply_checkpoint(ck,head,optimizer=optimizer,configuration=configuration,base_model=base_model,
                      sampler=sampler,allow_fixture=allow_fixture,receipt_stop=receipt_stop)

def _flat_main(argv,span):
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--run",default=None)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("--threads",type=int,default=3)
    parser.add_argument("--batch",type=int,default=4)
    parser.add_argument("--context",type=int,default=384)
    parser.add_argument("--max-steps",type=int,default=1000)
    parser.add_argument("--lr",type=float,default=3e-4)
    parser.add_argument("--seed",type=int,default=20261224)
    parser.add_argument("--deadline",help="ISO datetime with timezone, required for CUDA")
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--warm-start",help="New run from verified adapter weights; source optimizer is never loaded")
    parser.add_argument("--curriculum",choices=("legacy","grounded-v2","grounded-v3","grounded-v4","grounded-v1"),default="legacy",help="Opt-in train-only target-token sampler and grounded fictional worlds")
    parser.add_argument("--real-target-share",type=int,default=60,help="Desired real supervised-token share for grounded-v2, 45..80")
    parser.add_argument("--retrieval-aux",type=float,default=0.,help="Opt-in marginal source-hop loss, weight 0..0.2; grounded-v2/source only")
    parser.add_argument("--teacher-kl",type=float,default=0.,help="Opt-in prior-to-final-mixture KL, 0..0.1, general no-context assistant positions only")
    parser.add_argument("--status-aux",type=float,default=0.,help="Opt-in diagnostic-only source status CE, 0..0.1, neutral paired grounded-v3/v4 source only")
    parser.add_argument("--counterfactual-aux",type=float,default=0.,help="Opt-in paired V4 state first-differing-token final-mixture margin, 0..0.1, source only")
    parser.add_argument("--depth-kl",type=float,default=0.,help="Opt-in detached current depth2 → shallow final-mixture KL, 0..0.1, requires depth2 mixed schedule; excludes computed state rows")
    parser.add_argument("--smoke",action="store_true",help="One functional step, no checkpoint (CUDA requires deadline)")
    parser.add_argument("--smoke-stop-run",help="Smoke only: read the named experimental run STOP marker without creating, locking, loading or resuming that run")
    parser.add_argument("--telemetry",action="store_true",help="Optional bounded local committed-run observations; no model promotion or benchmark")
    parser.add_argument("--mode",choices=("head","lora","qlora"),default="head")
    parser.add_argument("--lora-rank",type=int,default=8)
    parser.add_argument("--lora-alpha",type=float,default=16.)
    parser.add_argument("--lora-dropout",type=float,default=0.)
    parser.add_argument("--lora-targets",choices=("qv","attention","all"),default="all")
    parser.add_argument("--lora-last-layers",type=int,default=14)
    parser.add_argument("--lora-rank-profile",choices=rank_profiles.PROFILES,default=rank_profiles.UNIFORM,help="Explicit static balanced-Q/O profile only for rank8 alpha16 all targets; uniform default unchanged")
    parser.add_argument("--qlora-init",choices=adapters.INIT_PROFILES,default="standard",help="Optional fixed-Q residual low-rank init from checksum-verified original FP32 weights; expensive CPU preparation")
    parser.add_argument("--prepare-qlora",action="store_true",help="Prepare a separate CPU-derived NF4 artifact; no training")
    parser.add_argument("--copy-policy",choices=("all","source"),default="all",help="Opt-in source-only copy distribution")
    parser.add_argument("--reader-policy",choices=READER_POLICIES,default=None,help="Opt-in source-first latent hops; fresh default mixed-v1, warm-start inherits omitted profile")
    parser.add_argument("--refine-steps",type=int,choices=(0,1,2),default=2,help="Maximum latent FFN updates; 0 direct associative read, 1/2 tied updates")
    parser.add_argument("--refine-schedule",choices=("fixed","mixed-v1"),default="fixed",help="Opt-in deterministic mixed depth training, preserving resume/OOM semantics")
    parser.add_argument("--microbatch",type=int,default=None)
    parser.add_argument("--token-budget",type=int,default=1536)
    parser.add_argument("--query-chunk",type=int,default=32)
    parser.add_argument("--activation-checkpoint",action="store_true",help="Recompute each bounded query chunk instead of storing its activations")
    parser.add_argument("--head-precision",choices=("auto","fp32","bf16"),default="auto")
    parser.add_argument("--train-backend",choices=backend_profiles.TRAIN_BACKENDS,action=backend_profiles.SingleBackend,help="Explicit CPU FP32 StripeCE OR BankTiles; dense default unchanged")
    parser.add_argument("--stripe-tile",type=int,help="StripeCE only, 1..4096; defaults to 512")
    parser.add_argument("--bank-tile",type=int,help="BankTiles only, 1..4096; defaults to 512")
    parser.add_argument("--bank-ambiguity",choices=backend_profiles.BANK_AMBIGUITY,help="BankTiles only: reject default or explicit original dense fallback")
    parser.add_argument("--backbone-mode",choices=("auto","reference","grouped"),default="auto")
    parser.add_argument("--hidden-cache-mib",type=int,default=None,help="Exact FP32 natural-row hidden cache in host RAM; auto=256 MiB CUDA, 0 CPU")
    parser.add_argument("--vram-budget-mib",type=int,default=6144,help="Application-local PyTorch CUDA allocator ceiling; not GPU hardware settings")
    a=parser.parse_args(argv)
    if (a.device!="cpu" or a.backbone_mode!="grouped" or a.head_precision not in ("auto","fp32") or
        a.train_backend not in (None,backend_profiles.DENSE_BACKEND) or a.stripe_tile is not None or
        a.bank_tile is not None or a.bank_ambiguity is not None or a.hidden_cache_mib not in (None,0) or
        a.prepare_qlora or a.warm_start or a.curriculum!="legacy" or a.telemetry or not a.run or
        any((a.retrieval_aux,a.teacher_kl,a.status_aux,a.counterfactual_aux,a.depth_kl))):
        parser.error("N30 flat replay requires an explicit isolated run, CPU FP32 grouped backbone, dense NLL/anchor, legacy rows, no warm-start, auxiliary, cache, telemetry or preparation")
    try:
        tile=backend_profiles.training_backend_options(a.train_backend,a.stripe_tile,a.device,a.head_precision,
            aux=any((a.retrieval_aux,a.teacher_kl,a.status_aux,a.counterfactual_aux,a.depth_kl)),prepare=a.prepare_qlora,bank_tile=a.bank_tile,bank_ambiguity=a.bank_ambiguity)
    except ValueError as exc:parser.error(str(exc))
    if a.smoke_stop_run is not None and (not a.smoke or a.prepare_qlora or a.run not in (None,a.smoke_stop_run)):
        parser.error("--smoke-stop-run requires an unambiguous smoke-only run anchor")
    if a.run is None:a.run="dec24-nexus"
    if a.telemetry and (a.smoke or a.prepare_qlora):parser.error("Telemetry is only for an actual isolated training run, never smoke or standalone preparation")
    reader_requested=a.reader_policy is not None
    a.reader_policy=a.reader_policy or LEGACY_READER
    if a.curriculum=="grounded-v1":
        print("Grounded-v1 CLI alias now selects the audited grounded-v2 recipe; old v1 checkpoints cannot resume.",flush=True)
        a.curriculum="grounded-v2"
    grounded=a.curriculum!="legacy"
    recipe={"grounded-v3":curriculum.V3_RECIPE,"grounded-v4":curriculum.V4_RECIPE}.get(a.curriculum,curriculum.RECIPE)
    try:
        step_depth(a.refine_steps,a.refine_schedule,1,a.seed)
        spec=adapters.Spec.create(a.mode,a.lora_rank,a.lora_alpha,a.lora_dropout,a.lora_targets,a.lora_last_layers,a.lora_rank_profile)
        adapters.validate_initialization(spec.mode,a.qlora_init)
    except (ValueError,TypeError) as exc:
        parser.error(str(exc))
    if a.warm_start and (a.resume or a.smoke or a.warm_start==a.run):
        parser.error("Warm-start requires a separate fresh run, not --resume or --smoke")
    if grounded and (a.context<256 or not 45<=a.real_target_share<=80):
        parser.error("Grounded curriculum requires context >=256 and real target share 45..80")
    if a.curriculum=="legacy" and a.real_target_share!=60:
        parser.error("--real-target-share applies only to grounded-v2")
    if not 0<=a.retrieval_aux<=.2 or (a.retrieval_aux and (not grounded or a.copy_policy!="source")):
        parser.error("Retrieval auxiliary requires grounded-v2/v3 and source, weight 0..0.2")
    if not 0<=a.teacher_kl<=.1:
        parser.error("Teacher KL weight must be 0..0.1")
    if not 0<=a.status_aux<=.1 or (a.status_aux and (recipe not in (curriculum.V3_RECIPE,curriculum.V4_RECIPE) or a.copy_policy!="source")):
        parser.error("Status auxiliary requires neutral paired grounded-v3/v4 source, weight 0..0.1")
    if not 0<=a.counterfactual_aux<=.1 or (a.counterfactual_aux and (recipe!=curriculum.V4_RECIPE or a.copy_policy!="source")):
        parser.error("Counterfactual auxiliary requires strict grounded-v4/source, weight 0..0.1")
    if not 0<=a.depth_kl<=.1 or (a.depth_kl and (a.refine_steps!=2 or a.refine_schedule!="mixed-v1")):
        parser.error("Depth consistency requires --refine-steps 2 --refine-schedule mixed-v1, weight 0..0.1")
    if a.reader_policy==SOURCE_READER and a.copy_policy!="source":
        parser.error("Source-first latent reader requires explicit source copy policy")
    if a.prepare_qlora:
        if a.device!="cpu" or a.smoke or a.resume or a.warm_start or a.curriculum!="legacy" or a.retrieval_aux or a.teacher_kl or a.status_aux or a.counterfactual_aux or a.depth_kl or a.reader_policy!=LEGACY_READER or a.qlora_init!="standard" or a.lora_rank_profile!=rank_profiles.UNIFORM or not 1<=a.threads<=8:
            parser.error("NF4 preparation is CPU-only, independent of training")
        try:end=datetime.fromisoformat(a.deadline) if a.deadline else None
        except ValueError:parser.error("Deadline must be a valid ISO datetime")
        if end is not None and end.tzinfo is None:parser.error("Deadline must include timezone")
        prep_stop=(lambda:datetime.now(MSK)>=end-timedelta(minutes=2)) if end is not None else None
        stop_kw={"stop":prep_stop} if prep_stop is not None else {}
        torch.set_num_threads(a.threads)
        from . import portable,nf4
        try:
            adapters.check_preparation(prep_stop,"before CPU NF4 preparation")
            if portable.available():
                net=portable.load(adapters.Spec.create("qlora"),**stop_kw)
                packed=[m for m in net.modules() if isinstance(m,nf4.NF4Linear)]
                cid=adapters.metadata(net)[1]
                print(f"Standalone NF4 cache verified: {len(packed)} matrices; {sum(m.packed_bytes for m in packed):,} bytes packed weights+scales; content {cid}",flush=True)
            else:
                net=frozen.load("cpu",**stop_kw)
                packed,cid=adapters.quantized(net,persist=True,**stop_kw)
                print(f"NF4 cache ready: {len(packed)} matrices; {sum(v['packed'].numel()+4*v['scales'].numel() for v in packed.values()):,} bytes packed weights+scales; content {cid}",flush=True)
        except adapters.PreparationCancelled as exc:parser.error(str(exc))
        return
    if a.microbatch is None:
        a.microbatch=1 if spec.mode!="head" else 2
    if spec.mode!="head" and a.hidden_cache_mib not in (0,None):
        parser.error("Frozen hidden cache is invalid while LoRA parameters train")
    if not 1<=a.threads<=8 or not 1<=a.batch<=16 or not 128<=a.context<=8192 or not 1<=a.max_steps<=100000 or not 0<a.lr<=0.01:
        parser.error("Unsupported training geometry")
    try:end=datetime.fromisoformat(a.deadline) if a.deadline else None
    except ValueError:parser.error("Deadline must be a valid ISO datetime")
    if end is not None and end.tzinfo is None:
        parser.error("Deadline must include timezone")
    if a.device=="cuda" and (end is None or not torch.cuda.is_available()):
        parser.error("CUDA training needs an explicit deadline and available CUDA")
    if a.smoke and a.resume:
        parser.error("A functional smoke cannot resume")
    if not 1<=a.microbatch<=16 or not 128<=a.token_budget<=8192 or not 4<=a.query_chunk<=128:
        parser.error("Unsupported execution geometry")
    if a.hidden_cache_mib is not None and not 0<=a.hidden_cache_mib<=1024:
        parser.error("Host hidden cache must be 0..1024 MiB")
    if a.device=="cpu" and a.head_precision=="bf16":
        parser.error("Use FP32 Nexus head on CPU")
    execution=Execution(a.microbatch,a.token_budget,a.query_chunk,a.activation_checkpoint,
                        ("bf16" if a.device=="cuda" else "fp32") if a.head_precision=="auto" else a.head_precision,
                        ("grouped" if a.device=="cuda" else "reference") if a.backbone_mode=="auto" else a.backbone_mode)
    execution.peft_train=spec.mode!="head"
    execution.retrieval_weight=a.retrieval_aux
    execution.teacher_weight=a.teacher_kl
    execution.status_weight=a.status_aux
    execution.counterfactual_weight=a.counterfactual_aux
    execution.depth_weight=a.depth_kl
    def time_left():
        return end is None or datetime.now(MSK) < end-timedelta(minutes=2)
    if not time_left():
        parser.error("Deadline reached")
    torch.set_num_threads(a.threads)
    backend=None
    try:
        replay_profile=rp.make(span,a.mode,execution.geometry(),a.batch,a.context,a.smoke)
        rp.verify_runtime(replay_profile)
    except (OSError,ValueError,RuntimeError) as exc:parser.error(str(exc))
    print("N30 "+("head-only: replay inert; original N28 encoder" if a.mode=="head" else f"flat replay span={span}"),flush=True)
    step_fn=partial(optimize_flat,profile=replay_profile)
    bank_usage=None
    bank_usage_total=None
    bank_attempt=None
    bank_ambiguity_error=()
    bank_backward_error=()
    if tile is not None:raise ValueError("Non-dense replay is unsupported")
    torch.manual_seed(a.seed)
    path=directory(a.smoke_stop_run if a.smoke_stop_run is not None else a.run)
    def preparation_stop():
        if not time_left():return True
        # Unnamed manual smoke remains independent of historical runs. The doctor
        # always supplies a named read-only anchor; never create it or open STOP.
        if a.smoke and a.smoke_stop_run is None:return False
        try:(path/"STOP").lstat()
        except FileNotFoundError:return False
        return True
    if preparation_stop():parser.error("Deadline/STOP before model preparation")
    if not a.smoke:
        # Fast preflight only. Acquire/create a run after both weights and data
        # validate; the locked recheck still closes the race with other starts.
        if a.resume and not (path/"latest.json").is_file():
            parser.error("No resumable checkpoint")
        if not a.resume and (path/"latest.json").is_file():
            parser.error("Run already has a checkpoint; choose --resume or another run")
        if a.resume:
            try:
                saved=adapter_info(path)["training"]
                rp.validate_training(saved)
                if not rp.same(saved["replay_profile"],replay_profile):
                    raise ValueError("N30 replay resume profile differs (span/mode/geometry/runtime/source)")
                previous_backend=backend_profiles.training_backend_contract(saved)
            except (ValueError,OSError,KeyError,TypeError) as exc:parser.error(str(exc))
            if previous_backend!=backend:
                parser.error("Resume training backend/tile/ambiguity/Torch/threads differs from saved profile; use matching options or a fresh warm-start")
    sampler=None;source=None;warm_info=None;warm_ck=None;warm_mode=None
    if not a.smoke:
        # Only the canonical train split, and check its actual file SHA before
        # expensive model loading. Never discover other datasets as fallback.
        if (TRAIN/"manifest.json").is_symlink():
            raise ValueError("Unsafe train manifest")
        rows,fingerprint=prepared(TRAIN,"train")
        if fingerprint!=frozen.TRAIN_SHA:
            raise ValueError("Unexpected corpus")
        all_source=[(row["ids"],row["resp_start"]) for row in rows]
        del rows
        source=[row for row in all_source if len(row[0])-1<=a.context]
        if not source:raise ValueError("No rows fit")
        if grounded:
            sampler=curriculum.Sampler(all_source,fingerprint,a.context,a.seed,a.real_target_share,recipe=recipe)
            if a.resume:
                previous=adapter_info(path)["training"].get("curriculum")
                sampler.adopt_compatible_manifest(previous)
        del all_source
        if not time_left():
            parser.error("Deadline reached while verifying train corpus")
    if a.warm_start:
        warm_path=directory(a.warm_start)
        if warm_path.name.lower().startswith(("qa_","do_not_use","fixture_")):
            parser.error("QA artifacts cannot be warm-start sources")
        warm_info,warm_ck=read_checkpoint(warm_path)
        prior_backend=backend_profiles.training_backend_contract(warm_ck["training"])
        if prior_backend is not None and a.train_backend is None:
            parser.error("StripeCE/BankTiles warm-start requires explicit target --train-backend (fresh optimizer only)")
        if prior_backend is not None and backend is not None and {prior_backend["name"],backend["name"]}=={backend_profiles.STRIPE_BACKEND,backend_profiles.BANK_BACKEND}:
            parser.error("Direct StripeCE/BankTiles warm-start combination is unverified; use a dense source and separate fresh run")
        if backend is not None and backend["name"]==backend_profiles.STRIPE_BACKEND and backend_profiles.has_bank_ancestry(warm_ck["training"]):
            parser.error("StripeCE warm-start from BankTiles ancestry is not verified")
        if backend is not None and backend["name"]==backend_profiles.BANK_BACKEND and backend_profiles.has_stripe_ancestry(warm_ck["training"]):
            parser.error("BankTiles warm-start from StripeCE ancestry is not verified")
        if not reader_requested:a.reader_policy=reader_contract(warm_ck["training"])
        if a.reader_policy==SOURCE_READER and a.copy_policy!="source":
            parser.error("Inherited/selected source-first reader requires --copy-policy source")
        warm_spec=adapters.Spec(**warm_ck["training"].get("peft",{}))
        warm_mode=warm_spec.mode
        if warm_mode!="head" and (warm_spec!=spec or a.qlora_init!="standard"):
            parser.error("PEFT warm-start requires identical profile and no new initialization")
    if a.device=="cuda":
        configure_cuda(a.vram_budget_mib)
    init="standard" if a.resume or (warm_mode is not None and warm_mode!="head") else a.qlora_init
    if init!="standard":
        print("QLoRA fixed-Q residual initialization from verified original CPU matrices; one layer at a time.",flush=True)
    try:
        base=frozen.load_for(spec,a.device,persist_quant=(not a.smoke),training=True,
            initialization=init,init_seed=a.seed,stop=preparation_stop)
    except adapters.PreparationCancelled as exc:parser.error(str(exc))
    if preparation_stop():
        parser.error("Deadline/STOP reached during model preparation")
    frozen.prepare_projection(base)
    head=NexusHead(copy_policy=a.copy_policy,refine_steps=a.refine_steps,answerability=bool(a.status_aux),reader_policy=a.reader_policy).to(a.device)
    if backend is not None:
        try:backend_model_contract(base,head)
        except (ValueError,TypeError,AttributeError) as exc:parser.error(str(exc))
        if backend["name"]==backend_profiles.BANK_BACKEND:head._nexus_banktiles_anchor=True
    trainable=list(head.parameters())+adapters.trainable(base)
    optimizer=torch.optim.AdamW(trainable,lr=a.lr,betas=(.9,.98),weight_decay=.01,
                                fused=True if a.device=="cuda" else None)
    profile,quant_id=adapters.metadata(base)
    print("Execution: "+execution.summary(),flush=True)
    print(f"PEFT: {spec.mode} | backbone adapter params {sum(p.numel() for p in adapters.trainable(base)):,}",flush=True)
    config=dict(dataset=frozen.TRAIN_SHA,recipe="sft-v2+records-v3",seed=a.seed,batch=a.batch,context=a.context,lr=a.lr,head_precision=execution.head_precision,backbone=execution.backbone_mode,peft=profile,quantized=quant_id,residual=adapters.residual_id(base),segments=SEGMENT_PROFILE,geometry=execution.geometry(),copy_policy=a.copy_policy,refine_steps=a.refine_steps,refine_schedule=a.refine_schedule,qlora_init=a.qlora_init)
    config["replay_profile"]=replay_profile
    if backend is not None:config["training_backend"]=backend
    static_map=adapters.rank_manifest(base)
    if static_map is not None:
        config["rank_map"]=static_map
        config["rank_optimizer_order"]=adapters.rank_optimizer_order(base,head,optimizer)
        print(f"Static LoRA {static_map['profile']} | {len(static_map['sites'])} exact sites | {static_map['trainable_params']:,} vs {static_map['uniform_trainable_params']:,} uniform adapter params | map {static_map['sha256']}",flush=True)
    if a.reader_policy!=LEGACY_READER:config["reader_policy"]=a.reader_policy
    if sampler is not None:
        config["recipe"]="sft-v2+"+sampler.manifest["recipe"]
        config["curriculum"]=sampler.manifest
    if a.retrieval_aux:
        config["retrieval_supervision"]=dict(profile=grounding.PROFILE,weight=a.retrieval_aux,
            implementation_sha=grounding.implementation_sha())
    if a.teacher_kl:
        config["teacher_retention"]=dict(profile=retention.PROFILE,weight=a.teacher_kl,
            implementation_sha=retention.implementation_sha(),prior="nf4-pinned-prior" if spec.mode=="qlora" else "dense-pilot20-prior",
            position_limit=retention.POSITION_LIMIT,chunk=retention.CHUNK,scope="general-no-context",anchor="replaced")
    if a.status_aux:
        config["answerability_supervision"]=dict(profile=answerability.PROFILE,weight=a.status_aux,implementation_sha=answerability.implementation_sha(),classes=list(answerability.CLASSES),scope="paired-grounded-v3",diagnostic_only=True)
    if a.counterfactual_aux:
        config["counterfactual_supervision"]=dict(profile=counterfactual.PROFILE,weight=a.counterfactual_aux,margin=counterfactual.MARGIN,scope=counterfactual.SCOPE,implementation_sha=counterfactual.implementation_sha())
    if a.depth_kl:
        config["depth_consistency"]=dict(profile=depth_consistency.PROFILE,weight=a.depth_kl,teacher="current-shared-detached",teacher_depth=2,
            scope=depth_consistency.SCOPE,position_limit=depth_consistency.POSITION_LIMIT,chunk=depth_consistency.CHUNK,implementation_sha=depth_consistency.implementation_sha())
    if a.warm_start:
        config["warm_start"]=warm_start(warm_info,warm_ck,head,base,sampler,a.warm_start,allow_reader_change=reader_requested,receipt_stop=preparation_stop)
        receipt=config["warm_start"]
        if prior_backend is not None or backend is not None:
            receipt.update(backend_from=prior_backend or backend_profiles.DENSE_BACKEND,
                           backend_to=backend or backend_profiles.DENSE_BACKEND)
        if backend_profiles.has_bank_ancestry(warm_ck["training"]):
            receipt["bank_ancestry"]=True
        if backend_profiles.has_stripe_ancestry(warm_ck["training"]):
            receipt["stripe_ancestry"]=True
        if backend is not None and backend["name"]==backend_profiles.BANK_BACKEND:head._nexus_banktiles_anchor=True
        elif backend_profiles.has_bank_ancestry(warm_ck["training"]):
            # Even fresh dense warm-start weights retain BankTiles provenance
            # until a separately reviewed Tempo compatibility contract.
            head._nexus_banktiles_anchor=True
        if receipt["reader_from"]!=receipt["reader_to"]:
            print(f"Explicit fresh reader profile: {receipt['reader_from']} -> {receipt['reader_to']}",flush=True)
        del warm_ck,warm_info
        print("Warm-started verified adapter weights; optimizer and run step initialized fresh.",flush=True)
    if a.smoke:
        # Ordinary correctness smoke: one short row, no persistent changes.
        retrieval_metadata=status_metadata=None
        if grounded:
            smoke_recipe=curriculum.V3_RECIPE if recipe==curriculum.V4_RECIPE else recipe
            row,meta=grounded_smoke_row(a.seed,min(a.context,3072) if a.device=="cuda" else 256,
                need_long=a.context>=3072 and a.device=="cuda",need_retrieval=bool(a.retrieval_aux),need_status=bool(a.status_aux),recipe=smoke_recipe)
            if a.status_aux:
                status_metadata=(meta["status"],)
                if a.retrieval_aux:retrieval_metadata=(meta["retrieval"],)
            elif a.retrieval_aux:retrieval_metadata=(meta,)
        else:
            row=procedural(random.Random(721),min(a.context,3072) if a.device=="cuda" else 128)
        if a.context>=3072 and a.device=="cuda" and len(row[0])-1<=2048:
            raise RuntimeError("Extended smoke failed to build a genuinely long input")
        started=time.monotonic()
        smoke_rows=[row];pure=[False] if recipe==curriculum.V4_RECIPE else None
        cfm=[None] if a.counterfactual_aux else None
        if recipe==curriculum.V4_RECIPE:
            choice=state_mix.smoke_choice(a.seed,a.context);computed=choice.row
            if retention.prepare_batch([computed]).total_positions:
                raise RuntimeError("State reasoning must not receive frozen-teacher targets")
            smoke_rows.append(computed);pure.append(True)
            if cfm is not None:cfm.append(counterfactual.annotate(choice))
            if retrieval_metadata is not None:retrieval_metadata+=(None,)
            if status_metadata is not None:status_metadata+=(None,)
            print(f"Verified state smoke: {len(computed[0])-computed[1]-2} numeric supervised tokens, no auxiliary labels.",flush=True)
        if a.teacher_kl:
            prefix=frozen.prompt("Give a short greeting.")
            answer=frozen.TOKEN.encode("Hello.").ids
            smoke_rows.append((prefix+answer+[7376,30001],len(prefix)))
            if pure is not None:pure.append(False)
            if cfm is not None:cfm.append(None)
            if retrieval_metadata is not None:retrieval_metadata+= (None,)
            if status_metadata is not None:status_metadata+=(None,)
        if a.depth_kl:
            # Exercise the actual shallow branch (teacher stays explicit
            # depth2) even when the mixed schedule's first step is depth2.
            head.set_refine_steps(1)
        try:
            loss,count=step_fn(base,head,optimizer,smoke_rows,a.device,execution,stop=preparation_stop,retrieval_metadata=retrieval_metadata,status_metadata=status_metadata,nll_only=tuple(pure) if pure is not None else None,counterfactual_metadata=tuple(cfm) if cfm is not None else None)
        except StepCancelled:parser.error("Deadline/STOP during functional smoke; no run checkpoint saved")
        except bank_ambiguity_error as exc:
            parser.error(f"{exc}; no smoke checkpoint saved; explicit dense-fallback is a different fresh profile")
        if bank_usage is not None:print("BankTiles smoke dispatch (attempted, may include replay): "+json.dumps(bank_usage.report(),sort_keys=True),flush=True)
        if a.depth_kl:
            if not 1<=execution.last_depth_positions<=depth_consistency.POSITION_LIMIT:
                raise RuntimeError("Depth consistency smoke had no eligible shallow content queries")
            print(f"Verified shallow consistency smoke: {execution.last_depth_positions} content queries, detached depth2 teacher.",flush=True)
        if a.counterfactual_aux and execution.last_counterfactual_rows!=1:raise RuntimeError("State smoke did not exercise one counterfactual pair label")
        if pure is not None and execution.last_nll_only_rows!=1:raise RuntimeError("State smoke did not apply exact NLL-only mask")
        if a.device=="cuda":
            torch.cuda.synchronize()
            if datetime.now(MSK).hour>=23 or datetime.now(MSK).hour<10:
                delay=(time.monotonic()-started)*(1/.60-1)
                while delay>0 and not preparation_stop():
                    sleep=min(delay,1.0);time.sleep(sleep);delay-=sleep
        if preparation_stop():parser.error("Deadline/STOP during/after functional smoke; no run checkpoint saved")
        assert count>0 and all(p.grad is None for p in base.parameters() if not p.requires_grad)
        if a.retrieval_aux and execution.last_retrieval_groups<1:
            raise RuntimeError("Retrieval smoke had no aligned evidence labels")
        if a.teacher_kl and execution.last_teacher_positions<1:
            raise RuntimeError("Teacher smoke had no general replay positions")
        if a.status_aux and execution.last_status_rows<1:
            raise RuntimeError("Status smoke had no neutral paired source labels")
        if spec.mode!="head":
            assert any(p.grad is not None and p.grad.abs().sum().item()>0 for p in adapters.trainable(base))
            assert any(isinstance(m,adapters.LoRALinear) and m.B.abs().sum().item()>0 for m in base.modules())
        print(f"PASS: Pilot20 source weights frozen, finite {spec.mode} forward/backward, isolated adapter update.",flush=True)
        return
    if preparation_stop():
        parser.error("Deadline/STOP reached before run creation")
    import psutil
    requested=(256 if a.device=="cuda" else 0) if a.hidden_cache_mib is None else a.hidden_cache_mib
    host_cap=min(requested*1024**2,max(0,psutil.virtual_memory().available-1024**3))
    execution.hidden_cache=HiddenCache(source,host_cap) if host_cap and spec.mode=="head" else None
    print("Final execution: "+execution.summary(),flush=True)
    try:
        run_lock=open_run(path,a.resume)
    except (ValueError,RuntimeError) as exc:
        parser.error(str(exc))
    with run_lock:
        if sampler is not None:
            manpath=path/"curriculum.json"
            if manpath.is_symlink():raise ValueError("Unsafe curriculum manifest path")
            if manpath.is_file():
                if json.loads(manpath.read_text(encoding="utf-8"))!=sampler.manifest:
                    raise ValueError("Run's curriculum manifest differs")
            elif a.resume:
                raise ValueError("Grounded resume lacks its curriculum manifest")
            else:
                json_state(manpath,sampler.manifest)
        if a.resume:
            existing=adapter_info(path)["training"]
            adopt_n6_aux(config,existing)
            if "warm_start" in existing:
                config["warm_start"]=existing["warm_start"]
            saved_geometry=existing.get("geometry")
            if saved_geometry is None:
                raise ValueError("Old training geometry is unpinned; start a fresh run")
            execution.restore_geometry(saved_geometry)
            config["geometry"]=execution.geometry()
            print("Restored effective execution: "+execution.summary(),flush=True)
            step,targets=load_state(path,head,optimizer=optimizer,configuration=config,base_model=base,sampler=sampler,receipt_stop=preparation_stop)
        else:
            step=targets=0
        saved=step
        next_save=time.monotonic()+300
        print(f"Nexus train | {len(source)} verified local rows | trainable {sum(p.numel() for p in trainable):,} | step {step}",flush=True)
        telemetry_session=None
        if a.telemetry:
            from .telemetry import open_session
            telemetry_session=open_session(path,config,a.device,a.max_steps,end,step,targets,sampler)
        terminal_reason="error"
        def stop_reason(fallback):
            if (path/"STOP").exists() or (path/"STOP").is_symlink():return "stop_file"
            if not time_left():return "deadline"
            return fallback
        try:
            in_step=False
            finish_reason=None
            try:
                while step<a.max_steps and not preparation_stop():
                    active_start=time.monotonic()
                    if sampler is not None:
                        def meta(record,row):return dict(retrieval=grounding.annotate(record,row) if a.retrieval_aux else None,status=answerability.annotate(record,row))
                        annotator=meta if a.status_aux else (grounding.annotate if a.retrieval_aux else None)
                        plan=sampler.plan(a.batch,step+1,annotator=annotator,counterfactual_enabled=bool(a.counterfactual_aux))
                        if plan is None:
                            print("Grounded curriculum exhausted eligible natural pass; stopping without repeated real rows.",flush=True)
                            finish_reason="corpus_exhausted"
                            break
                        rows=plan.rows
                    else:
                        plan=None
                        rows=batch_rows(source,step+1,a.seed,a.batch,a.context)
                    in_step=True
                    # Reproducible adapter dropout starting point across resume. Shape
                    # changes on OOM can still change individual dropout mask layout.
                    if spec.mode!="head":
                        torch.manual_seed(a.seed+(step+1)*7919)
                    head.set_refine_steps(step_depth(a.refine_steps,a.refine_schedule,step+1,a.seed))
                    rm=sm=None
                    if plan is not None:
                        if a.status_aux:
                            sm=tuple(m["status"] if m is not None else None for m in plan.annotations)
                            if a.retrieval_aux:rm=tuple(m["retrieval"] if m is not None else None for m in plan.annotations)
                        elif a.retrieval_aux:rm=plan.annotations
                        if a.counterfactual_aux:sampler.verify_counterfactual_plan(plan)
                    loss,count=step_fn(base,head,optimizer,rows,a.device,execution,stop=preparation_stop,retrieval_metadata=rm,status_metadata=sm,nll_only=plan.nll_only if plan is not None and plan.nll_only else None,counterfactual_metadata=plan.counterfactual_annotations if plan is not None and a.counterfactual_aux else None)
                    if a.device=="cuda":
                        torch.cuda.synchronize()
                    if sampler is not None:
                        sampler.commit(plan,count)
                    step+=1
                    targets+=count
                    in_step=False
                    if bank_usage_total is not None:
                        if bank_usage is None:raise RuntimeError("Missing BankTiles per-step dispatch receipt")
                        usage=bank_usage.report()
                        for k in bank_usage_total:bank_usage_total[k]+=usage[k]
                    if telemetry_session is not None:
                        committed_hour=datetime.now(MSK).hour
                        telemetry_session.committed(step,targets,rows,count,loss,head.refine_steps,
                            a.device=="cuda" and (committed_hour>=23 or committed_hour<10),time.monotonic()-active_start,sampler,
                            **({"bank_usage":usage} if bank_usage_total is not None else {}))
                    if step==1 or step%25==0:
                        extra=f" | retrieval groups {execution.last_retrieval_groups}" if a.retrieval_aux else ""
                        if a.teacher_kl:extra+=f" | teacher positions {execution.last_teacher_positions}"
                        if a.status_aux:extra+=f" | status rows {execution.last_status_rows} (supported/missing/conflict {execution.last_status_classes})"
                        if bank_usage_total is not None:extra+=f" | BankTiles dispatch calls tiled={bank_usage_total['tiled_calls']} dense={bank_usage_total['fallback_calls']} ambiguous rows={bank_usage_total['ambiguous_rows']} conditioning rows={bank_usage_total['conditioning_rows']} (incl replay)"
                        if recipe==curriculum.V4_RECIPE:extra+=f" | state response rows {execution.last_nll_only_rows}"
                        if a.counterfactual_aux:extra+=f" | counterfactual rows {execution.last_counterfactual_rows}"
                        if a.depth_kl:extra+=f" | shallow consistency positions {execution.last_depth_positions}"
                        label="train objective" if a.retrieval_aux or a.teacher_kl or a.status_aux or a.counterfactual_aux or a.depth_kl else "train loss"
                        print(f"step {step} | assistant targets {targets} | {label} {loss:.4f} | refine {head.refine_steps}/{a.refine_steps}"+extra,flush=True)
                        if sampler is not None:print(sampler.summary(),flush=True)
                    now=time.monotonic()
                    if now>=next_save:
                        config['geometry']=execution.geometry()
                        save_state(path,head,optimizer,config,step,targets,base_model=base,sampler=sampler)
                        saved=step
                        if telemetry_session is not None:telemetry_session.checkpoint()
                        next_save=now+300
                    # Quiet schedule: local process duty cycle, no driver/fan/clock changes.
                    hour=datetime.now(MSK).hour
                    if a.device=="cuda" and (hour>=23 or hour<10):
                        delay=(now-active_start)*(1/.60-1)
                        while delay>0 and not preparation_stop():
                            sleep=min(delay,1.0)
                            time.sleep(sleep)
                            delay-=sleep
            except StepCancelled:
                # The engine cancelled before touching optimizer state. Save the last
                # complete step, if newer than the existing durable snapshot.
                in_step=False
                finish_reason=stop_reason("step_cancelled")
                if bank_usage is not None:bank_attempt=bank_usage.report()
                print("Deadline/STOP reached between partial computations; no partial update saved.",flush=True)
            except bank_ambiguity_error as exc:
                # The isolated BankTiles wrapper has rejected before the
                # optimizer, cleared partial grads and restored CPU RNG.
                in_step=False;finish_reason="bank_backward_refused" if isinstance(exc,bank_backward_error) else "bank_guard_refused"
                bank_attempt=bank_usage.report()
                print(f"{exc}; no partial update committed. Preserving last complete step.",flush=True)
            except KeyboardInterrupt:
                if in_step:
                    terminal_reason="interrupted_in_step"
                    print("Interrupted inside an update; preserving the last durable snapshot.",flush=True)
                    return
                finish_reason="interrupted"
                print("Interrupted between updates.",flush=True)
            if step>saved:
                config['geometry']=execution.geometry()
                save_state(path,head,optimizer,config,step,targets,base_model=base,sampler=sampler)
                if telemetry_session is not None:telemetry_session.checkpoint()
            if sampler is not None:print(sampler.summary(),flush=True)
            if bank_usage_total is not None:
                print("BankTiles committed-step dispatch observations (incl replay; not unique rows): "+json.dumps(bank_usage_total,sort_keys=True),flush=True)
                if bank_attempt is not None:print("BankTiles aborted-step dispatch observations: "+json.dumps(bank_attempt,sort_keys=True),flush=True)
            print(f"Stopped at step {step}; adapter only; original source weights untouched.",flush=True)
            terminal_reason=finish_reason or ("max_steps" if step>=a.max_steps else stop_reason("step_cancelled"))
        finally:
            if telemetry_session is not None:telemetry_session.finish(terminal_reason,**({"bank_attempt":bank_attempt} if bank_usage_total is not None else {}))
        if terminal_reason=="bank_guard_refused":parser.error("BankTiles strict numerical guard refused; no partial update. Last complete checkpoint preserved; use a NEW explicit dense-fallback run if desired")
        if terminal_reason=="bank_backward_refused":parser.error("BankTiles nonfinite backward refused; no partial update or dense retry. Last complete checkpoint preserved")

class Once(argparse.Action):
    def __call__(self,parser,namespace,values,option_string=None):
        if getattr(namespace,self.dest,None) is not None:parser.error(f"Duplicate {option_string}")
        setattr(namespace,self.dest,values)

def main(argv=None):
    argv=list(sys.argv[1:] if argv is None else argv)
    gate=argparse.ArgumentParser(add_help=False,allow_abbrev=False)
    gate.add_argument("--replay-profile",action=Once,choices=("layer-reference","flat-groups-v1"))
    gate.add_argument("--replay-span",action=Once,type=int)
    a,rest=gate.parse_known_args(argv)
    if a.replay_profile in (None,"layer-reference"):
        if a.replay_span is not None:gate.error("--replay-span requires flat-groups-v1")
        if any(x in rest for x in ("-h","--help")):
            print("N30 optional: --replay-profile flat-groups-v1 --replay-span 2..11",flush=True)
        return subprocess.run([sys.executable,"-B","-m","nexus.train",*rest],cwd=str(legacy.frozen.ROOT),check=False).returncode
    args=[x.split("=")[0] for x in rest if x.startswith("--")]
    if len(args)!=len(set(args)):gate.error("Duplicate flat replay CLI option")
    try:_flat_main(rest,4 if a.replay_span is None else a.replay_span)
    except FileNotFoundError as exc:
        gate.error(f"Required local file not found: {Path(exc.filename).name if exc.filename else 'source asset'}. Check the staged source, pinned corpus and model files; nothing is downloaded.")
    return 0

if __name__=="__main__":sys.exit(main())

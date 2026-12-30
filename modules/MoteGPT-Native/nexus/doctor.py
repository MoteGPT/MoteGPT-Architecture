"""Consolidated release doctor: verify source first, optionally plan one stage.

Read-only. Never launches a command, creates a run, installs a dependency,
reads a held-out split, or promotes an adapter. Separate actual functional
smoke on the real machine is mandatory before any proposed training step.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

from . import preflight as p
from . import asset_stage
from . import release_stage as release


def facts():
    # Exact structural arithmetic, NOT measurements of real quality/latency/RAM.
    h,w,v,layers,kv,ff=768,256,30003,14,128,5120
    head=5*h*w+((2*w)*(2*w)+2*w)+(2*w*w+w)+(h+w+2+1)+2+2*w
    status=3*(h+4)+3
    heavy=layers*(2*h*h+2*h*kv+2*h*ff)
    tied=v*h
    uniform_all=layers*8*(2*(h+h)+2*(h+kv)+2*(h+ff))
    balanced_all=layers*(12*2*(h+h)+8*2*(h+kv)+7*2*(h+ff))
    return {"basis":"Analytical production dimensions; not measured model ability, latency, throughput, total process RAM or CUDA peak",
            "geometry":{"backbone_context":2048,"max_logical_bank":16384,"max_bank_transitions":16383,"layers":layers,"hidden":h,"query_heads":12,"kv_heads":2,"head_dim":64,"ff":ff,"vocabulary":v},
            "parameters":{"pilot20_backbone":152411164,"pilot20_outer":5427973,"pilot20_full":157839137,"nexus_head":head,"nexus_total":157839137+head,"optional_status_head":status,"nexus_with_status_total":157839137+head+status,"uniform_qv_rank8_last8_factors":8*8*((h+h)+(h+kv)),"uniform_all_rank8_all14_factors":uniform_all,"balanced_all_all14_factors":balanced_all},
            "storage_bytes":{"heavy_weights":heavy,"heavy_fp32":4*heavy,"heavy_bf16":2*heavy,"heavy_nf4_g64_packed_plus_fp32_scale":heavy//2+heavy//64*4,"tied_fp32":4*tied,"tied_w8_plus_row_scale":tied+4*v,"logical_bank_key_value_bf16_only":16383*2*w*2,"logical_bank_key_value_fp32_only":16383*2*w*4},
            "limitations":["Logical 16K associative bank is not a full-attention 16K backbone.","Packed/heavy/tied/bank counts exclude residuals, IDs, kernels, temporary tiles, allocator and other state.","Overnight actual Windows production weights/corpus and CUDA were unavailable; functional CPU fixtures, not a quality or speed benchmark."]}


def compatibility():
    return {"head":"Pinned dense originals; minimal head-256 + actual CUDA functional smoke first; source-first, grounded-v4, uniform legacy PEFT, all optional aux off by default.",
            "lora":"Pinned dense originals only; exact selected rank profile/adapter and fresh PEFT optimizer; optional after real smoke and successful head checkpoint.",
            "qlora":"Canonical packed NF4, pinned dense originals or historical exact independently pinned compact archive when original absent; actual CUDA smoke required, never late cold preparation.",
            "explicit_derived_portable":"Independently verified original export, externally pinned SHA and residual ID, exact checked QLoRA adapter; unmerged inference only, no W8/train/resume/teacher.",
            "w8":"Optional checked tied INT8 deployment for supported original/historical source; one storage, no training or quality claim.",
            "source_retrieval":"Explicit selected local files and source-copy adapter, no recursive scans/network; retrieved provenance is not proof of model answer.",
            "auxiliaries":"Retrieval, teacher retention, status diagnostic, counterfactual and depth consistency explicit; zero-weight legacy behavior retained, no automatic hard refusal or adaptive halting.",
            "telemetry":"Explicit actual run observation only; separate durable receipt/actual process identity, no auto STOP/promotion."}


def required_assets():
    items=[{"path":name,"sha256":p.PINS.base[key],"max_mib":cap} for key,name,cap in p.ORIGINALS]
    items += [{"path":p.NIGHT_RECEIPT,"receipt_for":"night slot and independent pinned night SHA"},{"path":p.TRAIN_FILE,"sha256":p.PINS.train_sha,"examples":p.PINS.train_count},{"path":p.TRAIN_MANIFEST,"receipt_for":"exact pinned train-only output/tokenizer/count"}]
    return {"copy_only_if_missing_after_verified_source_stage":items,"already_in_source_release":{"path":p.TOKENIZER_FILE,"sha256":p.PINS.base["tokenizer"]},
            "exclude":[".win relocation/copy","entire datasets directory","val.jsonl","test.jsonl","old unrelated runs or caches","real source/weights upload"],"copy_policy":"Prefer nexus.asset_stage read-only exact plan then explicit --copy --plan-sha. Ordinary independent byte copies to new experiment only; never hardlink/symlink, overwrite original or silently substitute source. Verify actual hashes before smoke."}


def inspect(root,*,release_sha,patch_sha,deadline,source_only=False,stage="head-256",device="cpu",run="dec24_nexus_head256",steps=4,runtime_root=None,telemetry=False,resume=False,warm_start=None,health_run=None,objectives=None,rank_profile=None,vram_mib=6144,now=None,resource_probe=p.probe_resources,train_backend=None,stripe_tile=None,bank_tile=None,bank_ambiguity=None):
    root=Path(root)
    start=now or datetime.now(p.MSK)
    end=datetime.fromisoformat(deadline)
    if end.tzinfo is None or start.tzinfo is None:raise ValueError("Doctor deadline must include timezone")
    if source_only and (runtime_root is not None or telemetry or resume or warm_start is not None or health_run is not None or objectives is not None or rank_profile is not None or train_backend is not None or stripe_tile is not None or bank_tile is not None or bank_ambiguity is not None):
        raise ValueError("Source-only release check cannot be combined with runtime/run options")
    stop=lambda:(now or datetime.now(p.MSK))>=end
    try:verified={"ok":True,**release.verify_directory(root,release_sha,patch_sha,source_only=source_only,stop=stop)}
    except (OSError,ValueError,TypeError,KeyError,RuntimeError) as exc:verified={"ok":False,"reason":str(exc)}
    out={"schema":"nexus-release-doctor-v1","checked_at":start.isoformat(),"deadline":end.isoformat(),"release":verified,"state":"BLOCKED","launch_plan":None,
         "structure":facts(),"compatibility":compatibility(),"required_assets":required_assets(),
         "scope":"Read-only verified known source release; no execution of proposals, no real model/quality/speed claim, no val/test read. Trusted installed environment and no concurrent external mutation assumed."}
    if not verified["ok"]:return out
    if source_only:out["state"]="SOURCE_ONLY_VERIFIED";return out
    if stop():out["release"]["postcheck"]="Deadline reached before stage planning";return out
    # Receipt is optional (verified manual byte copies still supported), but
    # an existing conflicting receipt is never ignored. Actual preflight
    # still hashes all pinned weight/train bytes; do not follow original path.
    try:
        asset=asset_stage.verify_receipt(root,asset_stage.release_binding(verified),pins=p.PINS,stop=stop)
        out["asset_transfer"]=asset or {"state":"NO_RECEIPT_MANUAL_COPIES_STILL_REQUIRE_PINNED_PREFLIGHT"}
    except (OSError,ValueError,TypeError,KeyError,RuntimeError) as exc:
        out["asset_transfer"]={"state":"BLOCKED","reason":str(exc)};return out
    plan=p.inspect(root,stage=stage,device=device,run=run,deadline=deadline,manifest_path=root/release.PATCH_MANIFEST,manifest_sha=patch_sha,steps=steps,
                   resume=resume,warm_start=warm_start,health_run=health_run,objectives=objectives,rank_profile=rank_profile,telemetry=telemetry,vram_mib=vram_mib,runtime_root=runtime_root,now=now,resource_probe=resource_probe,train_backend=train_backend,stripe_tile=stripe_tile,bank_tile=bank_tile,bank_ambiguity=bank_ambiguity)
    out.update(state=plan["selected_state"],launch_plan=plan)
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-manifest-sha",required=True,help="Independent exact RELEASE_SOURCE_MANIFEST.json SHA-256")
    parser.add_argument("--manifest-sha",required=True,help="Independent exact NEXUS_PATCH_MANIFEST.json SHA-256")
    parser.add_argument("--deadline",required=True,help="ISO timestamp with timezone; launch plan at most Dec24 14:45 MSK")
    parser.add_argument("--source-only",action="store_true",help="Exact source-only tree; no resource probe or local weight/train reads")
    parser.add_argument("--stage",choices=p.STAGES,default="head-256")
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("--run",default="dec24_nexus_head256")
    parser.add_argument("--steps",type=int,default=4)
    parser.add_argument("--runtime-root",type=Path,help="Explicit existing original Windows sibling project with .win; no installation/relocation")
    parser.add_argument("--telemetry",action="store_true")
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--warm-start")
    parser.add_argument("--health-run")
    parser.add_argument("--objectives",choices=("minimal","full","full-depth"))
    parser.add_argument("--rank-profile",choices=("uniform-v1","balanced-qo-v1"))
    parser.add_argument("--train-backend",choices=p.TRAIN_BACKENDS,action=p.SingleBackend,help="Fresh only; exact resume uses saved backend")
    parser.add_argument("--stripe-tile",type=int,help="Explicit StripeCE only; 1..4096")
    parser.add_argument("--bank-tile",type=int,help="Explicit BankTiles only; 1..4096")
    parser.add_argument("--bank-ambiguity",choices=p.BANK_AMBIGUITY,help="BankTiles only; reject default or dense fallback")
    parser.add_argument("--vram-budget-mib",type=int,default=6144)
    a=parser.parse_args()
    if not sys.flags.dont_write_bytecode:parser.error("Use -B and the documented isolated source cache path")
    try:
        result=inspect(p.ROOT,release_sha=a.release_manifest_sha,patch_sha=a.manifest_sha,deadline=a.deadline,source_only=a.source_only,
                       stage=a.stage,device=a.device,run=a.run,steps=a.steps,runtime_root=a.runtime_root,telemetry=a.telemetry,resume=a.resume,warm_start=a.warm_start,
                       health_run=a.health_run,objectives=a.objectives,rank_profile=a.rank_profile,vram_mib=a.vram_budget_mib,train_backend=a.train_backend,stripe_tile=a.stripe_tile,bank_tile=a.bank_tile,bank_ambiguity=a.bank_ambiguity)
        print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
    except (OSError,ValueError,TypeError,RuntimeError) as exc:parser.error(str(exc))
    raise SystemExit(0 if result["state"] in ("SOURCE_ONLY_VERIFIED","READY_FOR_FUNCTIONAL_SMOKE_ONLY") else 2)


if __name__=="__main__":main()

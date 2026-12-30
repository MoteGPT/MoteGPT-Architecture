"""One-turn chat using an explicitly pinned trained TempoTrace T2 run.

No QA fixture, no raw state-dict, no implicit adapter/deployment selection.
"""
import argparse,json
from dataclasses import asdict
from pathlib import Path
from .tempo_train import ROOT,verify_source,_run_path,_load_anchor,_sha_string

def read_receipt(path,expected_sha):
    from .tempo_train_state import read_regular,SCHEMA,SAMPLER
    from nexus.base import TRAIN_SHA
    if not _sha_string(expected_sha) or path.name.lower().startswith(("qa_","fixture_","do_not_use")):
        raise ValueError("An exact trusted T2 non-QA side checkpoint SHA is required")
    info=json.loads(read_regular(path/"latest.json",128*1024))
    if (type(info) is not dict or set(info)!={"schema","sha256","slot","run","sampler"} or
        info["schema"]!=SCHEMA or info["sha256"]!=expected_sha or
        type(info["slot"]) is not int or info["slot"] not in (0,1) or
        type(info["run"]) is not dict or info["run"].get("fixture") is not False):
        raise ValueError("Incompatible T2 receipt, QA fixture, or unexpected SHA")
    s=info["sampler"];plan=info["run"].get("sampler")
    if (type(s) is not dict or type(plan) is not dict or
        set(s)!={"cursor","assistant_tokens","input_tokens","schedule_sha"} or
        any(type(s[k]) is not int or s[k]<1 for k in ("cursor","assistant_tokens","input_tokens")) or
        plan.get("profile")!=SAMPLER or plan.get("split")!="train" or plan.get("source_sha")!=TRAIN_SHA or
        not _sha_string(s["schedule_sha"]) or s["schedule_sha"]!=plan.get("schedule_sha") or
        any(type(plan.get(k)) is not int or plan[k]<1 for k in ("rows","eligible_assistant_tokens","eligible_input_tokens")) or
        not 1<=s["cursor"]<=plan["rows"] or not s["assistant_tokens"]<=plan["eligible_assistant_tokens"] or
        not s["input_tokens"]<=plan["eligible_input_tokens"]):
        raise ValueError("Invalid trained T2 exposure receipt")
    return info

def read_side(path,info,expected_sha,*,binding,geometry,anchor,refine_steps,implementation):
    from checkpoint_contract import checked_load
    from .tempo_train_state import canonical,SCHEMA,OPTIMIZER,reject_bank_anchor
    reject_bank_anchor(anchor)
    from .tempo_side_train import OBJECTIVE
    from .tempo_checkpoints import restore
    g={**asdict(geometry),"half_lives":list(geometry.half_lives)}
    if info.get("sha256")!=expected_sha or path.name.lower().startswith(("qa_","fixture_","do_not_use")):
        raise ValueError("Invalid production T2 receipt")
    run=info["run"]
    expected=dict(fixture=False,binding=asdict(binding),anchor=anchor,geometry=g,refine_steps=refine_steps,
                  implementation=implementation,objective=OBJECTIVE,optimizer=OPTIMIZER,
                  segments="prefix2048-1024-256-v2",
                  new_objectives="NONE: T2 mixture-only, no Stripe or joint LoRA/N24 losses")
    if binding.fixture or any(canonical(run.get(k))!=canonical(v) for k,v in expected.items()):
        raise ValueError("T2 side differs from independently selected anchor/profile/code")
    payload=checked_load(path/f"tempo-{info['slot']}.pt",root=path,sha256=expected_sha,max_bytes=16*1024**2)
    if (type(payload) is not dict or set(payload)!={"schema","run","sampler","side","optimizer","rng"} or
        payload["schema"]!=SCHEMA or canonical(payload["run"])!=canonical(run) or
        canonical(payload["sampler"])!=canonical(info["sampler"])):
        raise ValueError("T2 side checkpoint/receipt differs")
    # Optimizer and RNG are not applied, not needed by inference. The whole
    # state file is independently pinned and only weight-only parsed.
    return restore(payload["side"],binding=binding,config=geometry).eval()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-manifest-sha",required=True)
    parser.add_argument("--patch-manifest-sha",required=True)
    parser.add_argument("--adapter",required=True)
    parser.add_argument("--allow-stripe-frozen-anchor",action="store_true")
    parser.add_argument("--adapter-sha",required=True)
    parser.add_argument("--run",required=True)
    parser.add_argument("--side-sha",required=True)
    parser.add_argument("--rank",type=int,default=32)
    parser.add_argument("--block",type=int,default=64)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("--threads",type=int,default=3)
    parser.add_argument("--vram-budget-mib",type=int,default=6144)
    parser.add_argument("--limit",type=int,default=96)
    parser.add_argument("--prompt",required=True)
    parser.add_argument("--context",default="")
    a=parser.parse_args()
    if not 1<=a.rank<=256 or not 1<=a.block<=256 or not 1<=a.threads<=8 or not 1<=a.limit<=256:
        parser.error("Invalid chat geometry")
    try:
        implementation=verify_source(a.release_manifest_sha,a.patch_manifest_sha)
        path=_run_path(a.run,False)
        info=read_receipt(path,a.side_sha)
        import torch
        from nexus import base,peft,chat
        from nexus.engine import configure_cuda
        from .tempo_trace import TempoConfig
        torch.set_num_threads(a.threads)
        device=torch.device("cuda:0" if a.device=="cuda" else "cpu")
        if device.type=="cuda":
            if not torch.cuda.is_available():raise ValueError("CUDA unavailable")
            torch.cuda.set_device(device);configure_cuda(a.vram_budget_mib)
        net,head,binding,anchor=_load_anchor(a.adapter,a.adapter_sha,device,lambda:False,allow_stripe=a.allow_stripe_frozen_anchor)
        peft.training(net,False);net.eval().requires_grad_(False);head.eval().requires_grad_(False)
        geometry=TempoConfig(width=head.cfg.width,rank=a.rank,block=a.block)
        side=read_side(path,info,a.side_sha,binding=binding,geometry=geometry,anchor=anchor,
                       refine_steps=head.refine_steps,implementation=implementation).to(device)
        base.prepare_projection(net)
        ids=chat.pack(a.prompt,a.context,[],a.limit,min(16384,head.cfg.context),head.copy_policy)
        print(f"MoteGPT Next | TempoTrace T2 experimental | {info['sampler']['cursor']} side-only updates | no quality claim",flush=True)
        for part in chat.generate(net,head,ids,a.limit,tempo_side=side):
            print(part,end="",flush=True)
        print()
    except (OSError,ValueError,RuntimeError,TimeoutError) as exc:parser.error(str(exc))

if __name__=="__main__":main()

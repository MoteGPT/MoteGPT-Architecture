"""Read-only chat with the exact selected Unified native adapter or pinned base."""
import argparse,sys
import torch
from . import base as frozen,peft as adapters
from .head import NexusHead,LEGACY_READER
from .chat import generate,pack
from .checkpoint_rc import adapter_info,load_state
from .train_rc import directory
from .production_source import verify_source
from .engine import configure_cuda
from .rc_lifecycle import require_usable,validate_chat_input,MAX_ANSWER_CHARS,MAX_TURNS

def load_model(manifest_sha,run,device,threads,vram_budget=4096):
    verify_source(manifest_sha)
    if type(threads) is not int or not 1<=threads<=8 or device not in ("cpu","cuda"):
        raise ValueError("Invalid inference device/threads")
    torch.set_num_threads(threads)
    if device=="cuda":configure_cuda(vram_budget)
    if run is None:return frozen.load(device),None,{"mode":"pinned-dense-base","step":0}
    path=directory(run);info=adapter_info(path);cfg=info["training"]
    if cfg.get("rc_manifest")!=manifest_sha:
        raise ValueError("Adapter belongs to another RC release; no silent cross-version load")
    spec=adapters.Spec(**cfg["peft"])
    model=frozen.load_for(spec,device,persist_quant=False,training=False)
    if adapters.metadata(model)[1]!=cfg.get("quantized"):raise ValueError("Quantized source mismatch")
    head=NexusHead(copy_policy=cfg.get("copy_policy","all"),refine_steps=cfg.get("refine_steps",2),
        answerability=bool(cfg.get("answerability_supervision")),reader_policy=cfg.get("reader_policy",LEGACY_READER)).to(device).eval()
    frozen.prepare_projection(model)
    step,_=load_state(path,head,base_model=model,expected_receipt=info)
    return model,head,{"mode":spec.mode,"step":step,"run":run,"checkpoint_sha":info["sha256"]}

def answer(model,head,q,context,limit,turns=()):
    require_usable(model,head)
    validate_chat_input(q,context,turns)
    if type(limit) is not int or not 1<=limit<=128:raise ValueError("Limit must be 1..128")
    capacity=16384 if head is not None else 2048
    if head is not None:capacity=min(capacity,head.cfg.context)
    ids=pack(q,context,turns,limit,capacity=capacity,copy_policy=head.copy_policy if head else "all")
    return "".join(generate(model,head,ids,limit))

def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False);p.add_argument("--manifest-sha",required=True)
    p.add_argument("--adapter",help="Explicit isolated trained RC2 run; omit for pinned base")
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu");p.add_argument("--threads",type=int,default=2)
    p.add_argument("--vram-budget-mib",type=int,default=4096);p.add_argument("--limit",type=int,default=48)
    p.add_argument("--prompt");p.add_argument("--context",default="")
    a=p.parse_args()
    try:
        if not 1<=a.limit<=128:raise ValueError("Limit must be 1..128")
        model,head,meta=load_model(a.manifest_sha,a.adapter,a.device,a.threads,a.vram_budget_mib)
        print(f"MoteGPT Unified | {meta['mode']} | step {meta['step']}",file=sys.stderr,flush=True)
        if a.prompt is not None:
            print(answer(model,head,a.prompt,a.context,a.limit));return
        turns=[]
        while True:
            try:q=input("You> ").strip()
            except (EOFError,KeyboardInterrupt):break
            if q=="/quit":break
            if q=="/new":turns.clear();continue
            if not q:continue
            try:
                result=answer(model,head,q,a.context,a.limit,turns)
                print("MoteGPT> "+result)
                # Extremely large generated strings are still shown, but not retained.
                if result.strip() and len(result)<=MAX_ANSWER_CHARS:
                    turns.append((q,result));del turns[:-MAX_TURNS]
            except ValueError as exc:print("Error:",exc,file=sys.stderr)
    except (OSError,ValueError,TypeError,KeyError,RuntimeError) as exc:p.error(str(exc))
if __name__=="__main__":main()

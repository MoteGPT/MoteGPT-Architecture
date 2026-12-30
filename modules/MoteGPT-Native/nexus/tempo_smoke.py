"""Public research entry: CPU-only synthetic end-to-end N25 check; no saved weights."""
import argparse,json
import torch
from nexus import fixture,peft,chat,base
from nexus.chunks import hidden as chunk_hidden
from .tempo_trace import TempoConfig,TempoTrace,side_nll

def exercise(mode="head"):
    net,head,_,_,_=fixture.create(mode,"source")
    peft.training(net,False);net.eval().requires_grad_(False);head.eval().requires_grad_(False)
    side=TempoTrace(TempoConfig(width=24,rank=8,block=8))
    # No QA file I/O, no access to real training/validation or weights.
    ids=base.prompt("Which color?","The mug is amber.")
    answers=base.TOKEN.encode("Amber.").ids+[7376]
    assert len(answers)>1
    seq=torch.tensor(ids+answers[:-1],dtype=torch.long)
    with torch.no_grad():h=chunk_hidden(net,seq[None,:])[0]
    p=torch.arange(len(ids)-1,len(seq));y=torch.tensor(answers)
    opt=torch.optim.AdamW(side.parameters(),lr=0.003,weight_decay=0)
    touched=set()
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        loss=side_nll(side,head,h,seq,p,y,lambda x:base.project(net,x))
        if not torch.isfinite(loss):raise RuntimeError("nonfinite NLL")
        loss.backward()
        for k,param in side.named_parameters():
            if param.grad is None or not param.grad.isfinite().all():raise RuntimeError("missing or nonfinite gradient")
            if param.grad.abs().max().item()>0:touched.add(k)
        opt.step()
    if touched!=set(dict(side.named_parameters())):raise RuntimeError("unreached parameters")
    assert not any(v.grad is not None for v in [*head.parameters(),*net.parameters()])
    # Real generate, source tokenizer, 2-window chunk seam, inference, guard,
    # chat formatting and NF4 path where selected. Nonzero side.
    side.eval()
    list(chat.generate(net,head,ids,4,force_chunked=True,window=8,overlap=2,tempo_side=side))
    return dict(result="pass",peft=mode,fixture="random_tiny_14_block_NOT_A_TRAINED_MODEL",
                trained_optim_steps=3,logical_targets=3*len(y),grad_families=sorted(touched),stream="nexus.chat.generate",saved_weights=False)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke",choices=("head","lora","qlora","all"))
    parser.add_argument("--describe",action="store_true")
    args=parser.parse_args()
    if not (args.smoke or args.describe):parser.error("Use --describe or --smoke")
    torch.set_num_threads(1)
    if args.describe:
        s=TempoTrace()
        print(json.dumps(dict(**s.geometry(),parameters=sum(p.numel() for p in s.parameters()),stream_state_bytes=s.zero().numel()*4,context_native_unchanged=2048,checkpoint="none",status="untrained research extension")))
    if args.smoke:
        for mode in (("head","lora","qlora") if args.smoke=="all" else (args.smoke,)):
            print(json.dumps(exercise(mode)),flush=True)

if __name__=="__main__":main()

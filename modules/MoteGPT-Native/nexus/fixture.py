"""DO NOT TRAIN/RELEASE: generated miniature Pilot20-shaped integration fixture.

No corpus or real checkpoint is loaded; unit smoke only. Uses the identical
Nexus optimizer, NF4/LoRA, input framing, checkpoint and streaming classes.
"""
from pathlib import Path
import tempfile
import argparse
import torch
from torch import nn
from . import base, peft, chat
from .head import Config,NexusHead
from .engine import Execution,optimize_step
from .train import HOME,save_state,load_state,step_depth
from model import ModelConfig,Nano1M


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.base=Nano1M(ModelConfig(vocab_size=30003,d_model=24,n_layer=14,n_head=4,
            n_kv_head=2,head_dim=6,d_ff=48,max_seq_len=2048,smear=True))
        self.gate=nn.Linear(24,1)
        self.mem=nn.Embedding(128,8)
        self.read=nn.Linear(8,24,bias=False)
        self.route=nn.Linear(24,4)
        self.experts=nn.ModuleList([nn.Sequential(nn.Linear(24,12,bias=False),nn.SiLU(),
            nn.Linear(12,24,bias=False)) for _ in range(4)])
        self.memory=True
        self.moe=True
        self.window=32
        self.fp8=False
        self.extended=None

    # Execute the reviewed model's generic forward/head/expert equations.
    forward=base.MoteGPT.forward
    _experts=base.MoteGPT._experts
    head=base.MoteGPT.head


def create(mode,policy):
    torch.manual_seed(614)
    net=Tiny().requires_grad_(False)
    spec=peft.Spec.create(mode,4,8.,.1,"all",14)
    if mode=="qlora":
        packed=peft.make_cache(net)
        peft.attach(net,spec,packed_state=packed,expected_content_id=peft.content_id(packed))
    else:
        peft.attach(net,spec)
    peft.training(net,True)
    head=NexusHead(Config(width=24,heads=2,head_dim=8,vocab=30003,context=16384),copy_policy=policy)
    optimizer=torch.optim.AdamW(list(head.parameters())+peft.trainable(net),lr=.001)
    execution=Execution(peft_train=mode!="head",backbone_mode="grouped",
        query_chunk=4,microbatch=1,token_budget=128)
    profile,quant=peft.metadata(net)
    cfg=dict(fixture=True,peft=profile,quantized=quant,residual=peft.residual_id(net),
        geometry=execution.geometry(),copy_policy=policy,refine_steps=2,refine_schedule="mixed-v1")
    return net,head,optimizer,execution,cfg


def frozen_copy(model):
    return {k:v.clone() for k,v in model.state_dict().items() if not k.endswith((".A",".B"))}


def update(state,number):
    net,head,opt,execution,cfg=state
    # Assistant targets include the end tokens; source/question have no labels.
    prompt=base.prompt("What is the code?","Code=violet.")
    long_prompt=base.prompt("Give exact code.","A"+(" text"*2040)+" Code=green.")
    row=(prompt+[5,8,2,7376,30001],len(prompt))
    # One longer logical example crosses 2048, without supervising any prefix.
    row2=(long_prompt+[14,13,7376,30001],len(long_prompt))
    assert len(long_prompt)>2048 and len(long_prompt)<4096
    rows=[row,row2] if number==1 else [row]
    torch.manual_seed(71+number*7919)
    head.set_refine_steps(step_depth(cfg["refine_steps"],cfg["refine_schedule"],number,2))
    loss,count=optimize_step(net,head,opt,rows,"cpu",execution)
    assert count==sum(len(ids)-start for ids,start in rows) and torch.isfinite(torch.tensor(loss))
    return count


def verify(mode,policy="source"):
    initial=create(mode,policy)
    net,head,opt,execution,cfg=initial
    frozen=frozen_copy(net)
    count=update(initial,1)
    with tempfile.TemporaryDirectory(prefix="DO_NOT_USE_fixture_",dir=HOME) as dn:
        path=Path(dn).resolve()
        save_state(path,head,opt,cfg,1,count,base_model=net)
        # Production loading must refuse QA weights. Only this fixture runner
        # can intentionally test its own isolated checkpoint.
        resumed=create(mode,policy)
        rnet,rhead,ropt,rexc,rcfg=resumed
        try:
            load_state(path,rhead,base_model=rnet)
        except ValueError as exc:
            assert "QA fixture" in str(exc)
        else:
            raise AssertionError("Fixture escaped production isolation")
        assert rcfg==cfg
        assert load_state(path,rhead,optimizer=ropt,configuration=rcfg,base_model=rnet,allow_fixture=True)==(1,count)
        # Cross-device or changed effective geometry is not silently selected.
        count2=update(initial,2)
        assert count2==update(resumed,2)
        for left,right in zip((*net.parameters(),*head.parameters()),(*rnet.parameters(),*rhead.parameters())):
            torch.testing.assert_close(left,right,rtol=0,atol=0)
        for k,v in frozen.items():
            assert torch.equal(v,net.state_dict()[k]) and torch.equal(v,rnet.state_dict()[k]),k
        assert all(p.grad is None for p in rnet.parameters() if not p.requires_grad)
        if mode!="head":
            assert any(m.B.abs().sum().item()>0 for m in rnet.modules() if isinstance(m,peft.LoRALinear))
        save_state(path,rhead,ropt,rcfg,2,count+count2,base_model=rnet)
        checked=create(mode,policy)
        cnet,chead,copt,_,ccfg=checked
        assert load_state(path,chead,optimizer=copt,configuration=ccfg,base_model=cnet,allow_fixture=True)==(2,count+count2)
        peft.training(cnet,False);chead.eval()
        # Real ring cache, tokenizer and streaming call, including production
        # first-2048 geometry and subsequent overlap, not a mocked decoder.
        seq=base.prompt("What is the code?","A"+(" text"*2040)+" Code=green.")
        assert len(seq)>2048
        for depth in (0,1,2):
            chead.set_refine_steps(depth)
            list(chat.generate(cnet,chead,seq,2))
    print("PASS fixture only: "+mode+" | mixed depth train, long prefix, save, exact resume, frozen state, reload, streaming depths 0/1/2",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=("all","head","lora","qlora"),default="all")
    parser.add_argument("--copy-policy",choices=("source","all"),default="source")
    a=parser.parse_args()
    torch.set_num_threads(2)
    for mode in ("head","lora","qlora") if a.mode=="all" else (a.mode,):
        verify(mode,a.copy_policy)

if __name__=="__main__":
    main()

"""Frozen, locally pinned Pilot20 backbone. No benchmark or training imports."""
from pathlib import Path
import sys
import json
from contextlib import nullcontext
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "v2"))
sys.path.insert(0, str(ROOT))
from architecture import MoteGPT, load_base, TOKEN, prompt
from checkpoint_contract import checked_load, validate_tensors, BASE_SHA, DELTA_SHA
from data_contract import TOKENIZER_SHA

PILOT_SHA = "48315cbe3fe2d381fa1e9ca50616a4675ae15cc3ae29a630fb0a8c077d601cd1"
NIGHT_SHA = "e3c5515796214d81d396c09d61988d61d09745a4944b644fd627329bb047e3a6"
TRAIN_SHA = "97a0627104ea1917b5a01fe02f03c6af21ab6bd7243f3d044aa9c5d5d376792e"
BASE_ID = {"base": BASE_SHA, "delta": DELTA_SHA, "night": NIGHT_SHA,
           "pilot20": PILOT_SHA, "tokenizer": TOKENIZER_SHA, "passes": 2}


def load(device="cpu",*,stop=None):
    from .peft import check_preparation
    check_preparation(stop,"before pinned original load")
    # The current Pilot20 lineage directly replaces all fourteen block states;
    # referenced Foundation blocks are not required once those states are loaded.
    net = MoteGPT(load_base("cpu"))
    check_preparation(stop,"after original foundation load")
    folder = ROOT / "runs" / "motegpt_sft" / "dec18_v2_night"
    manifest = json.loads((folder/"resume.json").read_text(encoding="utf-8"))
    if manifest["sha256"] != NIGHT_SHA or manifest["slot"] != 1 or manifest["progress"]["step"] != 227130:
        raise ValueError("Nexus base mismatch: expected the pinned night snapshot")
    ck = checked_load(folder/"resume-1.pt", root=folder, sha256=NIGHT_SHA, max_bytes=1600*1024**2)
    check_preparation(stop,"after pinned night file load")
    if ck["progress"] != manifest["progress"] or any(ck["meta"][k] != v for k,v in (
            ("base",BASE_SHA),("delta",DELTA_SHA),("tokenizer",TOKENIZER_SHA))):
        raise ValueError("Night checkpoint lineage mismatch")
    validate_tensors(ck["model"],net.state_dict())
    net.load_state_dict(ck["model"],strict=True)
    del ck
    check_preparation(stop,"before Pilot20 block load")
    p = ROOT/"runs"/"p20"
    ck = checked_load(p/"final.pt", root=p, sha256=PILOT_SHA)
    check_preparation(stop,"after Pilot20 block file load")
    if ck["step"] != 7957 or ck["tokens"] != 20_000_000:
        raise ValueError("Unexpected Pilot20 progress")
    for block in net.base.blocks:
        block.mlp.up = nn.Linear(768,5120,bias=False)
        block.mlp.down = nn.Linear(5120,768,bias=False)
    net.base.cfg.d_ff = 5120
    validate_tensors(ck["blocks"],net.base.blocks.state_dict())
    net.base.blocks.load_state_dict(ck["blocks"],strict=True)
    del ck
    # Provenance marker set only by the exact pinned source loader after all
    # checked_load and tensor verification; portable sources lack dense W.
    net._nexus_verified_source=dict(BASE_ID)
    check_preparation(stop,"before original model device transfer")
    net=net.requires_grad_(False).eval().to(device)
    check_preparation(stop,"after original model device transfer")
    return net


def prepare_projection(base):
    """Reuse the frozen tied BF16 matrix, instead of recasting it per query chunk."""
    from . import tied_w8,peft
    peft.require_complete(base)
    if tied_w8.active(base):
        tied_w8.validate_model(base)
        return
    weight=base.base.embed.weight
    if not weight.is_cuda:
        return
    if weight.requires_grad:
        raise ValueError("Nexus projection requires a frozen tied embedding")
    key=(weight.device,weight.data_ptr(),weight._version)
    if getattr(base,"_nexus_vocab_key",None)!=key:
        # Keep a process-local nonparameter cache, not part of any checkpoint.
        with torch.inference_mode(False),torch.no_grad():
            base._nexus_vocab=weight.detach().to(torch.bfloat16).contiguous()
        base._nexus_vocab_key=key


def project(base,hidden):
    from . import tied_w8,peft
    peft.require_complete(base)
    if tied_w8.active(base):
        tied_w8.validate_model(base)
        return base.base.embed.project(hidden)
    if hidden.is_cuda:
        prepare_projection(base)
        with torch.autocast("cuda",enabled=False):
            return F.linear(hidden.to(torch.bfloat16),base._nexus_vocab)
    return base.head(hidden.to(base.base.embed.weight.dtype))

def load_for(spec,device="cpu",persist_quant=False,training=False,*,initialization="standard",init_seed=0,stop=None,portable_only=False,w8_source=False):
    """Choose exact original or independently checked compact QLoRA source."""
    from . import peft,portable,tied_w8
    peft.check_preparation(stop,"before selecting verified source")
    stop_kw={"stop":stop} if stop is not None else {}
    if w8_source and (training or torch.device(device).type!="cpu" or initialization!="standard"):
        raise ValueError("W8 source must load verified original on CPU for deployment only")
    original_present=(ROOT/"v2"/"selected.pt").is_file() and (ROOT/"runs"/"expand100"/"chat100.pt").is_file() and (ROOT/"runs"/"motegpt_sft"/"dec18_v2_night"/"resume-1.pt").is_file() and (ROOT/"runs"/"p20"/"final.pt").is_file()
    peft.validate_initialization(spec.mode,initialization)
    if portable_only and (spec.mode!="qlora" or initialization!="standard"):
        raise ValueError("Portable-only source is available for standard attached QLoRA, not dense/residual-SVD")
    if initialization!="standard" and not original_present:
        raise FileNotFoundError("Residual SVD needs exact original FP32 Pilot20 files; no compact fallback")
    if portable_only or (spec.mode=="qlora" and not original_present and portable.available()):
        model=portable.load(spec,**stop_kw)
    elif spec.mode=="head":
        model=load(device,**stop_kw)
        peft.check_preparation(stop,"after head-only source load")
        return tied_w8.mark_source(model) if w8_source else model
    else:
        model=load("cpu",**stop_kw)
        peft.attach(model,spec,persist_quant=persist_quant,initialization=initialization,init_seed=init_seed,stop=stop)
    peft.check_preparation(stop,"before attached model device transfer")
    model.to(device)
    peft.check_preparation(stop,"after attached model device transfer")
    peft.training(model,training)
    peft.check_preparation(stop,"after attached model preparation")
    return tied_w8.mark_source(model) if w8_source else model

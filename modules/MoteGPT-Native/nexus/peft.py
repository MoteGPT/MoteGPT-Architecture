"""Nexus LoRA and native NF4 QLoRA attachment, checkpoint contract and cache."""
from dataclasses import dataclass,asdict
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
import math
import os
import stat
import tempfile
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from .nf4 import NF4Linear,quantize,validate as validate_nf4,FORMAT
from . import base as frozen
from . import tied_w8,rank_profile as rank_profiles
from .runlock import acquire
from .atomic import torch_state,json_state
from checkpoint_contract import checked_load,validate_tensors
from data_contract import sha

QUANT=Path(__file__).resolve().parent/"quantized"
CANONICAL_NF4_ID="9ce574f3c85e0748c8a6c2300a360001c6a9ca53359b14b26b3add0a654b4723"
_TEACHER=ContextVar("nexus_frozen_teacher_without_adapters",default=False)
MATRICES=rank_profiles.PARTS


class PreparationCancelled(TimeoutError):
    """Deadline/STOP before a complete prepared model or cache receipt."""


def check_preparation(stop=None,phase="PEFT preparation"):
    if stop is not None and stop():
        raise PreparationCancelled(f"Deadline/STOP during {phase}; no training update or run checkpoint")


def require_complete(model):
    if getattr(model,"_nexus_attach_incomplete",False):
        raise ValueError("Incomplete PEFT attachment; reload original source")


def require_training_source(model):
    if getattr(model,"_nexus_derived_inference_only",False) or getattr(model,"_nexus_derived_receipt",None) is not None or getattr(model,"_nexus_derived_source_stamp",None) is not None:
        raise ValueError("Explicit derived portable source is inference-only; train on a verified original or previously pinned trusted compact source")


def _stat_identity(path):
    st=path.lstat()
    if not stat.S_ISREG(st.st_mode) or path.resolve()!=path:
        raise ValueError("Unsafe unreceipted NF4 artifact")
    return st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns


def _sync_directory(path):
    if os.name!="nt":
        fd=os.open(path,os.O_RDONLY)
        try:os.fsync(fd)
        finally:os.close(fd)


def _publish_new_cache(path,manifest,state,cid,stop):
    """Stage both complete files privately; exclusive no-clobber pair publish.

    A cancelled expensive staging leaves no published artifact. After the
    final deadline check, the short two-link receipt transaction finishes
    without polling STOP in between, then cancels attachment if STOP arrived.
    If an I/O/external collision interrupts publication, leave any published
    path untouched; a missing/invalid receipt is fail-closed on next load.
    """
    with tempfile.TemporaryDirectory(prefix=".nf4-prepare-",dir=path.parent) as stage_name:
        stage=Path(stage_name).resolve()
        pending_state=stage/"candidate.pt";pending_receipt=stage/"receipt.json"
        check_preparation(stop,"before staging NF4 state")
        digest=torch_state(pending_state,{"base":frozen.BASE_ID,"format":FORMAT,"matrices":state})
        check_preparation(stop,"before durable NF4 receipt (staged state only)")
        json_state(pending_receipt,{"base":frozen.BASE_ID,"format":FORMAT,"sha256":digest,"content_id":cid})
        sid=_stat_identity(pending_state);mid=_stat_identity(pending_receipt)
        check_preparation(stop,"before durable NF4 receipt transaction")
        if path.exists() or path.is_symlink() or manifest.exists() or manifest.is_symlink():
            raise ValueError("NF4 publication path changed; refusing overwrite")
        # Hard-linking a same-volume staged file is exclusive publication:
        # EEXIST never clobbers a user path. Unsupported filesystems refuse
        # rather than silently fall back to os.replace. State first, receipt
        # last, with the original staged file identity verified.
        try:
            os.link(pending_state,path)
            if _stat_identity(path)!=sid:
                raise ValueError("Published NF4 state identity changed; no receipt")
            _sync_directory(path.parent)
            os.link(pending_receipt,manifest)
            if _stat_identity(manifest)!=mid or _stat_identity(path)!=sid:
                raise ValueError("Published NF4 receipt/state identity changed; inspect artifacts")
            _sync_directory(path.parent)
        except OSError as exc:
            raise ValueError("Exclusive NF4 publication refused; preserve any conflicting/unreceipted artifacts") from exc
        # Private candidates are cleaned by TemporaryDirectory; no final
        # path is ever auto-unlinked or overwritten by this preparation.
    check_preparation(stop,"after complete NF4 receipt")


@dataclass(frozen=True)
class Spec:
    mode: str="head"
    rank: int=0
    alpha: float=0.
    dropout: float=0.
    targets: str="none"
    last_layers: int=0
    quant_format: str="none"
    rank_profile: str=rank_profiles.UNIFORM

    def __post_init__(self):
        rank_profiles.validate_profile(self.rank_profile,self.mode,self.rank,self.alpha,self.targets,self.last_layers)
        if self.mode=="head":
            if (self.rank,self.alpha,self.dropout,self.targets,self.last_layers,self.quant_format)!=(0,0.,0.,"none",0,"none"):
                raise ValueError("Invalid head-only contract")
            return
        if self.mode not in ("lora","qlora") or type(self.rank) is not int or not 1<=self.rank<=64:
            raise ValueError("Unsupported PEFT mode/rank")
        if not math.isfinite(self.alpha) or not 0<self.alpha<=256 or not math.isfinite(self.dropout) or not 0<=self.dropout<.5:
            raise ValueError("Invalid LoRA scaling/dropout")
        if self.targets not in ("qv","attention","all") or type(self.last_layers) is not int or not 1<=self.last_layers<=14:
            raise ValueError("Invalid LoRA target/layer selection")
        if self.quant_format!=(FORMAT if self.mode=="qlora" else "none"):
            raise ValueError("Unsupported quantization contract")

    @classmethod
    def create(cls,mode,rank=8,alpha=16.,dropout=0.,targets="all",last_layers=14,rank_profile=rank_profiles.UNIFORM):
        if mode=="head":
            if rank_profile!=rank_profiles.UNIFORM:raise ValueError("Head-only mode has no static LoRA rank profile")
            return cls()
        return cls(mode,rank,alpha,dropout,targets,last_layers,FORMAT if mode=="qlora" else "none",rank_profile)


def spec_metadata(spec):
    """Preserve exact historical uniform checkpoint schema."""
    info=asdict(spec)
    if info["rank_profile"]==rank_profiles.UNIFORM:del info["rank_profile"]
    return info


def expected_rank_map(spec):
    return rank_profiles.expected_manifest(spec.rank_profile,spec.mode,spec.rank,spec.alpha,spec.targets,spec.last_layers)


def _model_rank_map(model,spec):
    expected=expected_rank_map(spec)
    if expected is None:return None
    cfg=model.base.cfg
    if ((cfg.d_model,cfg.n_kv_head*cfg.head_dim,cfg.d_ff,cfg.n_layer)!=rank_profiles.GEOMETRY or
        cfg.n_head*cfg.head_dim!=cfg.d_model):
        raise ValueError("balanced-qo-v1 requires exact pinned backbone geometry")
    dimensions=rank_profiles.dimensions()
    for name,_,part,layer in layers(model):
        if (layer.in_features,layer.out_features)!=dimensions[part]:
            raise ValueError(f"Static LoRA site dimensions differ: {name}")
    return expected


def _storage_key(t):
    if t.is_meta:raise ValueError("Unmaterialized source/factor tensor")
    return str(t.device),t.untyped_storage().data_ptr()


def validate_adapter_leaves(model,actual=None):
    """Common PEFT training invariant: exact independent A/B, frozen source.

    Reject alias names AND shared storage even through a distinct Parameter
    view. Valid canonical LoRA math/parameter order is unchanged.
    """
    if actual is None:actual={name:m for name,m in model.named_modules() if isinstance(m,LoRALinear)}
    leaves={}
    for name,layer in actual.items():
        leaves[name+".A"]=layer.A;leaves[name+".B"]=layer.B
    ids=set();stores=set()
    for name,p in leaves.items():
        if (not isinstance(p,nn.Parameter) or not p.is_leaf or not p.requires_grad or p.dtype!=torch.float32 or
            not p.is_contiguous() or p.storage_offset()!=0 or p.untyped_storage().nbytes()!=p.numel()*p.element_size()):
            raise ValueError(f"Invalid PEFT factor leaf/trainability/storage: {name}")
        key=_storage_key(p)
        if id(p) in ids or key in stores:raise ValueError("PEFT A/B parameter/storage alias")
        ids.add(id(p));stores.add(key)
    for name,p in model.named_parameters(remove_duplicate=False):
        if name in leaves:
            if p is not leaves[name]:raise ValueError("PEFT factor parameter identity changed")
            continue
        if id(p) in ids or (stores and _storage_key(p) in stores):
            raise ValueError("PEFT factor aliases original/other parameter")
        if p.requires_grad:raise ValueError("PEFT requires frozen non-adapter backbone parameters; unfrozen non-LoRA base parameter")
    if stores:
        for _,t in model.named_buffers(remove_duplicate=False):
            if _storage_key(t) in stores:raise ValueError("PEFT factor aliases frozen source buffer")
    return ids


def rank_manifest(model):
    """Verified actual attached profile/map, no mutable arbitrary rank plan."""
    require_complete(model)
    if getattr(model,"_nexus_merged",False) or getattr(model,"_nexus_merge_incomplete",False):
        raise ValueError("Merged runtime has no intact static rank map")
    spec=getattr(model,"_nexus_peft",Spec())
    expected=_model_rank_map(model,spec)
    rank_profiles.verify_manifest(getattr(model,"_nexus_rank_map",None),expected)
    if expected is None:return None
    actual={name:m for name,m in model.named_modules() if isinstance(m,LoRALinear)}
    if set(actual)!={x["path"] for x in expected["sites"]}:
        raise ValueError("Static rank map does not match exact attached module paths")
    for name,_,_,layer in layers(model):
        source=layer.base_layer if isinstance(layer,LoRALinear) else layer
        if (spec.mode=="qlora" and type(source) is not NF4Linear) or (spec.mode=="lora" and type(source) is not nn.Linear):
            raise ValueError(f"Static rank source layer type differs: {name}")
        if source.bias is not None or (isinstance(source,nn.Linear) and source.weight.dtype!=torch.float32):
            raise ValueError(f"Static rank original source geometry/dtype differs: {name}")
    count=0
    for site in expected["sites"]:
        layer=actual[site["path"]];r=site["rank"];fi=site["in_features"];fo=site["out_features"]
        source=layer.base_layer
        source_device=source.packed.device if isinstance(source,NF4Linear) else source.weight.device
        if ((layer.in_features,layer.out_features)!=(fi,fo) or (source.in_features,source.out_features)!=(fi,fo) or
            tuple(layer.A.shape)!=(r,fi) or tuple(layer.B.shape)!=(fo,r) or layer.A.dtype!=torch.float32 or layer.B.dtype!=torch.float32 or
            layer.A.device!=layer.B.device or layer.A.device!=source_device or layer.scale!=site["scale"] or layer.dropout.p!=spec.dropout or
            not layer.A.requires_grad or not layer.B.requires_grad):
            raise ValueError(f"Static rank map/factor geometry, trainability or scaling changed: {site['path']}")
        count+=layer.A.numel()+layer.B.numel()
    adapter_ids=validate_adapter_leaves(model,actual)
    if count!=expected["trainable_params"] or len(adapter_ids)!=2*len(expected["sites"]):
        raise ValueError("Static rank parameter accounting differs")
    return expected


def require_rank_profile(model):
    if model is not None:
        spec=getattr(model,"_nexus_peft",None)
        if getattr(spec,"rank_profile",rank_profiles.UNIFORM)!=rank_profiles.UNIFORM or getattr(model,"_nexus_rank_map",None) is not None:
            rank_manifest(model)



def validate_head_storage(model,head):
    """Head state writes/optimizer leaves must not alias any source or A/B.

    This checks ordinary Torch leaf storage identities, not arbitrary external
    memory mutation. The canonical independent FP32 head is unaffected.
    """
    head_params=list(head.named_parameters(remove_duplicate=False))
    ids=set();stores=set()
    for name,p in head_params:
        if (not isinstance(p,nn.Parameter) or not p.is_leaf or not p.is_contiguous() or
            p.storage_offset()!=0 or p.untyped_storage().nbytes()!=p.numel()*p.element_size()):
            raise ValueError(f"Nexus head leaf does not own independent storage: {name}")
        key=_storage_key(p)
        if id(p) in ids or key in stores:raise ValueError("Nexus head parameter/storage alias")
        ids.add(id(p));stores.add(key)
    # Buffers are written by load_state_dict as well; do not allow them to
    # alias parameters, other head buffers, or any of the frozen source.
    for name,t in head.named_buffers(remove_duplicate=False):
        key=_storage_key(t)
        if key in stores:raise ValueError("Nexus head buffer/storage alias")
        stores.add(key)
    if model is not None:
        for t in (*model.parameters(),*model.buffers()):
            if _storage_key(t) in stores:
                raise ValueError("Nexus head storage aliases frozen source or A/B")
    return ids


def rank_optimizer_order(model,head,optimizer=None):
    """Canonical head then backbone A/B names for this static profile."""
    manifest=rank_manifest(model)
    if manifest is None:return None
    validate_head_storage(model,head)
    h=list(head.named_parameters())
    if any(not p.requires_grad for _,p in h):
        raise ValueError("Static rank optimizer requires distinct trainable Nexus head leaves")
    b=[(name,p) for name,p in model.named_parameters() if p.requires_grad]
    names=["head."+name for name,_ in h]+["backbone."+name for name,_ in b]
    expected=["backbone."+site["path"]+"."+factor for site in manifest["sites"] for factor in ("A","B")]
    if names[len(h):]!=expected:
        raise ValueError("Static rank optimizer A/B name order differs from exact map")
    params=[p for _,p in h+b]
    if len(set(map(id,params)))!=len(params):raise ValueError("Aliased static rank optimizer leaves")
    if optimizer is not None:
        actual=[p for group in optimizer.param_groups for p in group["params"]]
        if len(actual)!=len(params) or any(x is not y for x,y in zip(actual,params)):
            raise ValueError("Static rank optimizer must contain every exact trainable A/B and Nexus head parameter once, in canonical order")
    return names


def validate_rank_optimizer_state(model,head,optimizer,saved):
    names=rank_optimizer_order(model,head,optimizer)
    if names is None:return
    current=[p for group in optimizer.param_groups for p in group["params"]]
    groups=saved.get("param_groups") if type(saved) is dict else None
    state=saved.get("state") if type(saved) is dict else None
    if type(groups) is not list or type(state) is not dict or len(groups)!=len(optimizer.param_groups):
        raise ValueError("Static rank optimizer checkpoint group/state geometry differs")
    indices=[]
    for group,live in zip(groups,optimizer.param_groups):
        if type(group) is not dict or type(group.get("params")) is not list or len(group["params"])!=len(live["params"]):
            raise ValueError("Static rank optimizer checkpoint grouping differs")
        indices.extend(group["params"])
    if any(type(i) is not int for i in indices) or indices!=list(range(len(names))):
        raise ValueError("Static rank optimizer checkpoint order differs")
    for index,data in state.items():
        if type(index) is not int or not 0<=index<len(current) or type(data) is not dict:
            raise ValueError("Invalid static rank optimizer slot")
        param=current[index]
        for key,value in data.items():
            if isinstance(value,torch.Tensor):
                if key=="step":
                    if value.numel()!=1 or not bool(torch.isfinite(value).all()) or value.item()<0:
                        raise ValueError("Invalid static rank optimizer step counter")
                elif (value.shape!=param.shape or value.dtype!=param.dtype or not bool(torch.isfinite(value).all())):
                    raise ValueError("Static rank optimizer tensor shape/dtype/finite check failed")
            elif type(value) not in (int,float,bool) or (type(value) in (int,float) and not math.isfinite(value)):
                raise ValueError("Malformed static rank optimizer scalar state")


class LoRALinear(nn.Module):
    """Standard W0x + alpha/r * B A dropout(x). FP32 trainable master matrices."""
    def __init__(self,layer,spec):
        super().__init__()
        if getattr(spec,"rank_profile",rank_profiles.UNIFORM)!=rank_profiles.UNIFORM:
            raise ValueError("Static rank profile requires exact per-site materialization")
        self.base_layer=layer.requires_grad_(False)
        self.in_features=layer.in_features
        self.out_features=layer.out_features
        self.A=nn.Parameter(torch.empty(spec.rank,self.in_features,dtype=torch.float32))
        self.B=nn.Parameter(torch.zeros(self.out_features,spec.rank,dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A,a=math.sqrt(5))
        self.scale=spec.alpha/spec.rank
        self.dropout=nn.Dropout(spec.dropout)

    def forward(self,x):
        original=self.base_layer(x)
        if _TEACHER.get():
            # Only inside a detached teacher computation; never toggle model
            # eval/training or mutate LoRA weights/dropout RNG.
            if torch.is_grad_enabled():
                raise ValueError("Frozen teacher must not track gradients")
            return original
        delta=F.linear(F.linear(self.dropout(x.float()),self.A),self.B)*self.scale
        return original+delta.to(original.dtype)


INIT_PROFILES=("standard","residual-svd-v1")


def validate_initialization(mode,initialization):
    if initialization not in INIT_PROFILES or (initialization!="standard" and mode!="qlora"):
        raise ValueError("Residual SVD initialization is QLoRA-only")


@torch.no_grad()
def initialize_residual(layer,source,seed=0):
    """Fixed-Q one-shot residual approximation W - dequant(NF4(W)).

    Small matrices use exact thin SVD; larger matrices use a bounded randomized
    rank range. No NF4 code, scale, original source or RNG state is modified.
    This is not iterative joint LoftQ quantization/initialization.
    """
    if not isinstance(layer,LoRALinear) or not isinstance(layer.base_layer,NF4Linear) or not isinstance(source,nn.Linear):
        raise ValueError("Residual initialization requires a dense/packed NF4 pair")
    qlayer=layer.base_layer
    weight=source.weight.detach()
    if weight.dtype!=torch.float32 or weight.device.type!="cpu" or layer.A.device.type!="cpu" or qlayer.packed.device.type!="cpu" or weight.shape!=(layer.out_features,layer.in_features):
        raise ValueError("Residual initialization requires original CPU FP32 geometry")
    codes,scales=quantize(weight)
    if not torch.equal(codes,qlayer.packed) or not torch.equal(scales,qlayer.scales):
        raise ValueError("NF4 codes and scales do not correspond to this FP32 source")
    del codes,scales
    residual=weight.clone().sub_(qlayer.dense())
    before=torch.linalg.vector_norm(residual)
    if before.item()==0:
        # Keep standard random A and zero B: two all-zero factors would
        # prevent learning on this exactly representable layer.
        return
    rank=min(layer.A.shape[0],*residual.shape)
    if min(residual.shape)<=128 or rank+8>=min(residual.shape):
        u,s,vh=torch.linalg.svd(residual,full_matrices=False)
        v=vh.T
    else:
        with torch.random.fork_rng(devices=[]):
            # CPU generator only; do not mutate a CUDA training RNG.
            torch.random.default_generator.manual_seed(seed%2**63)
            u,s,v=torch.svd_lowrank(residual,q=min(rank+8,*residual.shape),niter=2)
    s=s[:rank].clamp_min(0.)
    # Factor scale ensures alpha/r * B @ A equals the retained residual SVD.
    # Very small/zero singular values retain the initialized random A with B=0.
    alpha=layer.scale
    keep=s>(torch.finfo(s.dtype).eps*s.max())
    a=layer.A.detach().clone()
    b=torch.zeros_like(layer.B)
    mag=(s[keep]/alpha).sqrt()
    active=torch.nonzero(keep,as_tuple=False).flatten()
    a[active]=v[:,active].T*mag[:,None]
    b[:,active]=u[:,active]*mag
    if not torch.isfinite(a).all().item() or not torch.isfinite(b).all().item():
        raise ValueError("Non-finite residual SVD factors")
    # Mathematical reconstruction guard, not a task/throughput benchmark.
    # Reuse the temporary residual buffer to avoid another dense allocation.
    residual.addmm_(b,a,beta=1.,alpha=-alpha)
    after=torch.linalg.vector_norm(residual)
    if not torch.isfinite(after).item() or after.item()>before.item()*(1.+1e-5):
        raise ValueError("Failed residual SVD reconstruction invariant")
    layer.A.copy_(a)
    layer.B.copy_(b)


@contextmanager
def frozen_teacher():
    if torch.is_grad_enabled():
        raise ValueError("Frozen teacher requires no_grad")
    token=_TEACHER.set(True)
    try:
        yield
    finally:
        _TEACHER.reset(token)


def layers(model):
    if len(model.base.blocks)!=14:
        raise ValueError("Unsupported Pilot20 block count")
    return [(f"base.blocks.{i}.{part}",i,part,model.get_submodule(f"base.blocks.{i}.{part}"))
            for i in range(14) for part in MATRICES]


def replace(model,name,layer):
    parent,attr=name.rsplit(".",1)
    setattr(model.get_submodule(parent),attr,layer)


def content_id(state,*,stop=None):
    digest=hashlib.sha256()
    for name in sorted(state):
        check_preparation(stop,"NF4 content fingerprint")
        digest.update(name.encode("ascii")+b"\x00")
        for key in ("packed","scales"):
            value=state[name][key].contiguous().cpu()
            # Contiguous byte view, without allocating a second full tensor copy.
            digest.update(memoryview(value.numpy()).cast("B"))
    check_preparation(stop,"NF4 content fingerprint")
    return digest.hexdigest()


def residual_fingerprint(model,*,stop=None):
    """Canonical identity for all non-NF4 frozen tensors, not just the codebook archive."""
    tied_w8.require_original(model)
    require_complete(model)
    check_preparation(stop,"frozen residual fingerprint")
    omitted={name+".weight" for name,_,_,_ in layers(model)}
    residual={name:value for name,value in model.state_dict().items() if name not in omitted}
    digest=hashlib.sha256()
    for name in sorted(residual):
        check_preparation(stop,"frozen residual fingerprint")
        value=residual[name].detach().cpu().contiguous()
        if value.dtype!=torch.float32:
            raise ValueError(f"Portable residual must be canonical FP32: {name}")
        digest.update((name+":"+str(tuple(value.shape))+":float32\0").encode("ascii"))
        digest.update(memoryview(value.numpy()).cast("B"))
    check_preparation(stop,"frozen residual fingerprint")
    return digest.hexdigest()


def residual_id(model):
    return getattr(model,"_nexus_residual_id",None)


def check_cache(model,state,*,stop=None):
    check_preparation(stop,"NF4 cache validation")
    expected=layers(model)
    if type(state) is not dict or set(state)!={name for name,_,_,_ in expected}:
        raise ValueError("NF4 matrix list mismatch")
    for name,_,_,layer in expected:
        check_preparation(stop,"NF4 matrix validation")
        block=state[name]
        if type(block) is not dict or set(block)!={"packed","scales"}:
            raise ValueError("Invalid NF4 state")
        validate_nf4(block["packed"],block["scales"],layer.out_features,layer.in_features)
    return content_id(state,stop=stop)


def make_cache(model,*,stop=None):
    packed={}
    for name,_,_,layer in layers(model):
        check_preparation(stop,f"cold NF4 quantization ({name})")
        if not isinstance(layer,nn.Linear):
            raise ValueError("Quantization requires the pinned unmodified CPU base")
        codes,scales=quantize(layer.weight)
        check_preparation(stop,f"cold NF4 quantization ({name})")
        packed[name]={"packed":codes,"scales":scales}
    check_preparation(stop,"cold NF4 preparation")
    return packed


def quantized(model,persist=False,*,stop=None):
    """Read or make separate, locally derived immutable packed weights.

    Cold quantization checks cancellation at each matrix and before receipt.
    No accepted partial state. Existing source/cache is never overwritten.
    """
    check_preparation(stop,"NF4 preparation")
    path=QUANT/"pilot20-nf4-g64.pt"
    manifest=QUANT/"pilot20-nf4-g64.json"
    if QUANT.resolve()!=QUANT or path.is_symlink() or manifest.is_symlink():
        raise ValueError("Unsafe quantized root/artifact")
    def existing():
        check_preparation(stop,"existing NF4 cache")
        if manifest.is_symlink():
            raise ValueError("Unsafe NF4 manifest")
        info=json.loads(manifest.read_text(encoding="utf-8"))
        if info["format"]!=FORMAT or info["base"]!=frozen.BASE_ID:
            raise ValueError("Wrong quantized artifact lineage")
        ck=checked_load(path,root=QUANT,sha256=info["sha256"],max_bytes=128*1024**2)
        check_preparation(stop,"existing NF4 cache load")
        if ck["format"]!=FORMAT or ck["base"]!=frozen.BASE_ID:
            raise ValueError("NF4 state lineage mismatch")
        cid=check_cache(model,ck["matrices"],stop=stop)
        if cid!=info["content_id"] or cid!=CANONICAL_NF4_ID:
            raise ValueError("Packed content mismatch")
        check_preparation(stop,"verified NF4 cache")
        return ck["matrices"],cid

    def derive():
        state=make_cache(model,stop=stop)
        cid=check_cache(model,state,stop=stop)
        if cid!=CANONICAL_NF4_ID:
            raise ValueError("Unexpected canonical NF4 content; source/quantization needs review")
        check_preparation(stop,"canonical NF4 derivation")
        return state,cid

    if manifest.is_file():
        return existing()
    if path.exists() or path.is_symlink() or manifest.exists() or manifest.is_symlink():
        raise ValueError("Incomplete quantized artifact; refusing overwrite. Inspect before rebuilding.")
    if not persist:
        return derive()
    QUANT.mkdir(exist_ok=True)
    with acquire(QUANT/"prepare.lock"):
        check_preparation(stop,"NF4 preparation lock")
        if manifest.is_file():
            return existing()
        if path.exists() or path.is_symlink() or manifest.exists() or manifest.is_symlink():
            raise ValueError("Incomplete quantized artifact; refusing overwrite. Inspect before rebuilding.")
        state,cid=derive()
        _publish_new_cache(path,manifest,state,cid,stop)
        return state,cid


def attach(model,spec,persist_quant=False,*,packed_state=None,expected_content_id=None,initialization="standard",init_seed=0,stop=None):
    tied_w8.require_original(model)
    require_training_source(model)
    check_preparation(stop,"before PEFT attachment")
    validate_initialization(spec.mode,initialization)
    if initialization!="standard" and (packed_state is not None or getattr(model,"_nexus_verified_source",None)!=frozen.BASE_ID):
        raise ValueError("Residual SVD needs the checksum-verified original FP32 Pilot20, not a portable packed artifact")
    if getattr(model,"_nexus_peft",None) is not None or getattr(model,"_nexus_attach_incomplete",False):
        raise ValueError("PEFT is already attached or incomplete; reload original source")
    if model.base.embed.weight.device.type!="cpu" and spec.mode!="head":
        raise ValueError("Attach LoRA / NF4 on CPU before moving model to its device")
    site_manifest=_model_rank_map(model,spec)
    sites={} if site_manifest is None else {x["path"]:x for x in site_manifest["sites"]}
    if spec.mode=="head":
        model.requires_grad_(False)
        model._nexus_peft=spec
        model._nexus_quant_id=None
        model._nexus_residual_id=None
        return model
    # Prepare/verify packed matrices and residual identity before changing
    # the model. A cold cancellation leaves the untouched source retryable.
    residual=residual_fingerprint(model,stop=stop)
    state=None;cid=None
    if spec.mode=="qlora":
        if packed_state is not None:
            cid=check_cache(model,packed_state,stop=stop)
            if cid!=expected_content_id:
                raise ValueError("Compact NF4 content fingerprint mismatch")
            state=packed_state
        else:
            state,cid=quantized(model,persist_quant,stop=stop)
    elif packed_state is not None:
        raise ValueError("NF4 content given to a non-QLoRA profile")
    check_preparation(stop,"before materializing PEFT adapters")
    model.requires_grad_(False)
    model._nexus_peft=spec
    model._nexus_quant_id=cid
    model._nexus_residual_id=residual
    if site_manifest is not None:model._nexus_rank_map=site_manifest
    # Cancellation/failure mid-replacement leaves a poisoned deployment object,
    # never a silently usable partial QLoRA/LoRA. Reload the original model.
    model._nexus_attach_incomplete=True
    # Do not keep a list of all original module objects alive during replace.
    names=[(name,i,part) for name,i,part,_ in layers(model)]
    for name,i,part in names:
        check_preparation(stop,f"PEFT attachment ({name})")
        layer=original=model.get_submodule(name)
        if spec.mode=="qlora":
            item=state[name]
            layer=NF4Linear.from_linear(layer,item["packed"],item["scales"])
        allowed=spec.targets=="all" or (spec.targets=="attention" and part.startswith("attn.")) or (spec.targets=="qv" and part in ("attn.q_proj","attn.v_proj"))
        if i>=14-spec.last_layers and allowed:
            local=spec
            if site_manifest is not None:
                site=sites[name]
                local=Spec.create(spec.mode,site["rank"],site["alpha"],spec.dropout,spec.targets,spec.last_layers)
            layer=LoRALinear(layer,local)
            if initialization=="residual-svd-v1":
                stable_seed=int.from_bytes(hashlib.sha256(name.encode("ascii")).digest()[:8],"little")+init_seed
                initialize_residual(layer,original,stable_seed)
        check_preparation(stop,f"PEFT attachment ({name})")
        replace(model,name,layer)
    model.eval()
    check_preparation(stop,"after PEFT attachment")
    model._nexus_attach_incomplete=False
    try:require_rank_profile(model)
    except BaseException:
        model._nexus_attach_incomplete=True
        raise
    return model


def ensure_inference(model):
    require_complete(model)
    tied_w8.validate_model(model)
    if not getattr(model,"_nexus_merged",False):require_rank_profile(model)
    # The top-level model remains eval even during PEFT training. Never
    # silently disable an active adapter/dropout, including direct API reuse.
    if not isinstance(model,nn.Module) or model.training or getattr(model,"_nexus_merge_incomplete",False) or any(
        isinstance(m,LoRALinear) and (m.training or m.dropout.training) for m in model.modules()):
        raise ValueError("Inference requires eval backbone and inactive LoRA training/dropout")


def _touch(model):
    model._nexus_revision=getattr(model,"_nexus_revision",0)+1


def training(model,enabled):
    tied_w8.require_original(model)
    if enabled:require_training_source(model)
    require_complete(model)
    if not getattr(model,"_nexus_merged",False):require_rank_profile(model)
    # The reviewed backbone remains in eval; only explicit adapter dropout is toggled.
    if enabled and (getattr(model,"_nexus_merged",False) or getattr(model,"_nexus_merge_incomplete",False)):
        raise ValueError("Merged runtime is inference-only and cannot resume training")
    model.eval()
    for layer in model.modules():
        if isinstance(layer,LoRALinear):
            layer.train(enabled)
    _touch(model)


def state_dict(model):
    tied_w8.require_original(model)
    require_complete(model)
    if getattr(model,"_nexus_merged",False) or getattr(model,"_nexus_merge_incomplete",False):
        raise ValueError("Merged runtime has no separate LoRA adapter state")
    require_rank_profile(model)
    validate_adapter_leaves(model)
    return {name+"."+key:getattr(layer,key).detach() for name,layer in model.named_modules()
            if isinstance(layer,LoRALinear) for key in ("A","B")}


@torch.no_grad()
def load_state(model,adapter):
    expected=state_dict(model)
    validate_tensors(adapter,expected)
    for name,layer in model.named_modules():
        if isinstance(layer,LoRALinear):
            layer.A.copy_(adapter[name+".A"])
            layer.B.copy_(adapter[name+".B"])
    _touch(model)


def metadata(model):
    tied_w8.require_original(model)
    require_complete(model)
    if getattr(model,"_nexus_merged",False) or getattr(model,"_nexus_merge_incomplete",False):
        raise ValueError("Merged runtime has no intact PEFT checkpoint profile")
    spec=getattr(model,"_nexus_peft",Spec())
    require_rank_profile(model)
    return spec_metadata(spec),getattr(model,"_nexus_quant_id",None)


def trainable(model):
    tied_w8.require_original(model)
    require_training_source(model)
    require_complete(model)
    require_rank_profile(model)
    return [p for p in model.parameters() if p.requires_grad]


@torch.no_grad()
def merge_for_inference(model):
    """Optional ephemeral dense merge. Never writes or modifies source checkpoints."""
    tied_w8.require_original(model)
    if getattr(model,"_nexus_derived_inference_only",False):raise ValueError("Explicit derived portable source requires intact unmerged inference")
    ensure_inference(model)
    if getattr(model,"_nexus_merged",False):
        raise ValueError("PEFT runtime already merged")
    if getattr(model,"_nexus_peft",Spec()).mode=="head":
        raise ValueError("No PEFT adapter to merge")
    # A failed partial merge is not a valid inference or checkpoint model.
    model._nexus_merge_incomplete=True
    _touch(model)
    for name,_,_,layer in layers(model):
        low=layer if isinstance(layer,LoRALinear) else None
        src=low.base_layer if low else layer
        if low is None and not isinstance(src,NF4Linear):
            continue
        w=src.dense() if isinstance(src,NF4Linear) else src.weight.detach().float()
        merged=w+(low.B@low.A)*low.scale if low is not None else w
        dense=nn.Linear(src.in_features,src.out_features,bias=src.bias is not None,device=w.device,dtype=torch.float32)
        dense.weight.copy_(merged)
        if src.bias is not None:
            dense.bias.copy_(src.bias)
        replace(model,name,dense.requires_grad_(False).eval())
    model._nexus_merged=True
    model._nexus_merge_incomplete=False
    return model

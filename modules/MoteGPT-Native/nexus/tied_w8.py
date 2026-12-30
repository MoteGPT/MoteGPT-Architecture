"""Deployment-only symmetric row W8 for the *same* tied input/output matrix.

No dense fallback, int8 matmul claim, training path, or substitute source
checkpoint. Original verified Pilot20 source is needed for every conversion.
"""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import torch
from torch import nn
import torch.nn.functional as F
from .atomic import torch_state, json_state
from .runlock import acquire
from checkpoint_contract import checked_load

PROFILE = "pilot20-tied-w8-row-symmetric127-v1"
CANONICAL_SHAPE = (30003, 768)
TILES = (64,128,256,512)
CACHE = Path(__file__).resolve().parent/"w8_cache"


@dataclass(frozen=True)
class WeightMetadata:
    """Only metadata for reviewed incremental device checks, NOT a Tensor."""
    shape:tuple
    device:torch.device
    dtype:torch.dtype=torch.float32
    requires_grad:bool=False

    @property
    def is_cuda(self):
        return self.device.type=="cuda"


def _stamp(t):
    try:
        version=t._version
    except RuntimeError as exc:
        raise ValueError("W8 source must have tracked tensor versions") from exc
    return (id(t),t.data_ptr(),version,t.device,t.dtype,tuple(t.shape),t.requires_grad)


def _module_stamp(module,*,exclude_adapters=False):
    return tuple((kind,name,_stamp(t)) for kind,named in (("parameter",module.named_parameters()),("buffer",module.named_buffers()))
                 for name,t in named if not (exclude_adapters and kind=="parameter" and name.endswith((".A",".B"))))


def _digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def _bytes(t):
    return memoryview(t.detach().contiguous().cpu().numpy()).cast("B")


def source_sha(weight):
    if (not isinstance(weight,torch.Tensor) or weight.ndim!=2 or weight.device.type!="cpu" or
        weight.dtype!=torch.float32 or not weight.is_contiguous() or weight.requires_grad):
        raise ValueError("W8 requires contiguous frozen CPU FP32 source matrix")
    h=hashlib.sha256(("float32:"+str(tuple(weight.shape))+"\0").encode("ascii"))
    h.update(_bytes(weight))
    return h.hexdigest()


def _tile_shape(rows):
    if type(rows) is not int or rows not in TILES:
        raise ValueError("Unsupported W8 vocabulary tile rows")


def _quantize_rows(block):
    if not bool(torch.isfinite(block).all()):
        raise ValueError("Nonfinite tied W8 source")
    maximum=block.abs().amax(dim=1)
    scales=torch.where(maximum==0,torch.ones_like(maximum),maximum/127.)
    # Do not silently clamp a scale to a different quantizer or permit a
    # subnormal/zero scale whose behavior is hardware/flush-mode dependent.
    if not bool((scales>=torch.finfo(torch.float32).tiny).all()):
        raise ValueError("Unsupported underflowed W8 row scale")
    q=(block/scales[:,None]).round().clamp(-127,127).to(torch.int8)
    if not bool(torch.isfinite(q.float()*scales[:,None]).all()):
        raise ValueError("Nonfinite W8 dequantized row")
    return q,scales


def quantize(weight,*,tile_rows=256):
    _tile_shape(tile_rows)
    source_sha(weight)
    # Construct normal tracked tensors even if called in inference_mode.
    with torch.inference_mode(False),torch.no_grad(),torch.autocast("cpu",enabled=False):
        q=torch.empty(weight.shape,dtype=torch.int8,device="cpu")
        scales=torch.empty(weight.size(0),dtype=torch.float32,device="cpu")
        for lo in range(0,weight.size(0),tile_rows):
            hi=min(lo+tile_rows,weight.size(0))
            b,s=_quantize_rows(weight[lo:hi])
            q[lo:hi].copy_(b);scales[lo:hi].copy_(s)
    return q,scales


def validate(q,scales,shape,*,tile_rows=256):
    _tile_shape(tile_rows)
    if (type(q) is not torch.Tensor or type(scales) is not torch.Tensor or tuple(q.shape)!=tuple(shape) or
        q.ndim!=2 or min(q.shape)<1 or scales.shape!=(q.size(0),) or q.dtype!=torch.int8 or
        scales.dtype!=torch.float32 or q.device!=scales.device or q.device.type not in ("cpu","cuda") or
        not q.is_contiguous() or not scales.is_contiguous() or scales.requires_grad):
        raise ValueError("Invalid W8 packed tensor geometry/device/dtype")
    for lo in range(0,q.size(0),tile_rows):
        hi=min(lo+tile_rows,q.size(0));b=q[lo:hi];s=scales[lo:hi]
        if (bool((b==-128).any()) or not bool(torch.isfinite(s).all()) or
            not bool((s>=torch.finfo(torch.float32).tiny).all()) or
            not bool(torch.isfinite(b.float()*s[:,None]).all()) or
            bool(((b==0).all(1)&(s!=1)).any())):
            raise ValueError("Invalid W8 row values/scales")


def content_sha(q,scales):
    h=hashlib.sha256((PROFILE+":"+str(tuple(q.shape))+"\0").encode("ascii"))
    h.update(_bytes(q));h.update(_bytes(scales))
    return h.hexdigest()


class PackedTiedEmbedding(nn.Module):
    def __init__(self,q,scales,*,tile_rows=256):
        super().__init__()
        validate(q,scales,tuple(q.shape),tile_rows=tile_rows)
        self.num_embeddings,self.embedding_dim=map(int,q.shape)
        self.tile_rows=tile_rows
        self.register_buffer("codes",q,persistent=False)
        self.register_buffer("scales",scales,persistent=False)
        super().train(False)

    @property
    def weight(self):
        # The stable RequestKV/Request25 only inspect device/is_cuda before
        # calling embed(ids). Other raw .weight users fail, not materialize.
        return WeightMetadata((self.num_embeddings,self.embedding_dim),self.codes.device)

    @property
    def storage_bytes(self):
        return self.codes.numel()*self.codes.element_size()+self.scales.numel()*self.scales.element_size()

    def train(self,mode=True):
        if mode:raise ValueError("Tied W8 is deployment-only")
        return super().train(False)

    def _save_to_state_dict(self,*args,**kwargs):
        raise ValueError("W8 cannot masquerade as an original training checkpoint")

    def _load_from_state_dict(self,*args,**kwargs):
        raise ValueError("Load an original source and adapter before conversion, not into W8")

    def _apply(self,fn,recurse=True):
        q,s=fn(self.codes),fn(self.scales)
        if q.dtype!=torch.int8 or s.dtype!=torch.float32 or q.device!=s.device or q.device.type not in ("cpu","cuda"):
            raise ValueError("W8 only accepts device moves preserving int8/FP32 storage")
        self.codes=q;self.scales=s
        return self

    def _check(self):
        from . import peft
        if peft._TEACHER.get():raise ValueError("Tied W8 cannot be a frozen training teacher")
        if self.training or torch.is_grad_enabled():
            raise ValueError("Tied W8 requires eval and no_grad/inference_mode")
        _tile_shape(self.tile_rows)

    def forward(self,ids):
        self._check()
        if ids.dtype!=torch.long or ids.device!=self.codes.device:
            raise ValueError("Invalid W8 embedding IDs/device")
        # No all-vocab dense copy; only the observed input rows.
        flat=ids.reshape(-1)
        selected=self.codes.index_select(0,flat).float()
        selected.mul_(self.scales.index_select(0,flat)[:,None])
        return selected.reshape(*ids.shape,self.embedding_dim)

    def project(self,hidden):
        self._check()
        if hidden.ndim<1 or hidden.size(-1)!=self.embedding_dim or hidden.device!=self.codes.device or not hidden.is_floating_point():
            raise ValueError("Invalid W8 projection hidden geometry/device")
        # Match the explicit dense Nexus CUDA profile and normal CPU AMP.
        device=hidden.device.type
        dtype=torch.bfloat16 if device=="cuda" else (torch.get_autocast_dtype("cpu") if torch.is_autocast_enabled("cpu") else torch.float32)
        with torch.autocast(device,enabled=False):
            x=hidden.to(dtype)
            logits=torch.empty((*x.shape[:-1],self.num_embeddings),device=x.device,dtype=dtype)
            for lo in range(0,self.num_embeddings,self.tile_rows):
                hi=min(lo+self.tile_rows,self.num_embeddings)
                w=self.codes[lo:hi].float()
                w.mul_(self.scales[lo:hi,None])
                logits[...,lo:hi]=F.linear(x,w.to(dtype))
                del w
            # One global vocab output. The caller applies global normalization
            # and copy mixture; no per-tile softmax/candidate pruning.
            return logits


def _identity(weight,origin):
    from . import base
    return {"profile":PROFILE,"base":dict(base.BASE_ID),"origin":origin,
            "source_sha":source_sha(weight),"shape":list(weight.shape)}


def _verify_cache(q,s,weight,*,tile_rows):
    validate(q,s,weight.shape,tile_rows=tile_rows)
    if q.device.type!="cpu":raise ValueError("W8 cache must be CPU")
    # Local state and JSON are not a trusted proof of source. Check every
    # packed row against the currently verified original weight, bounded tile.
    with torch.no_grad(),torch.autocast("cpu",enabled=False):
        for lo in range(0,weight.size(0),tile_rows):
            hi=min(lo+tile_rows,weight.size(0));b,t=_quantize_rows(weight[lo:hi])
            if not torch.equal(q[lo:hi],b) or not torch.equal(s[lo:hi],t):
                raise ValueError("W8 cache is not canonical for verified tied source")


def _packed(weight,identity,*,tile_rows,persist=False):
    if not persist:return quantize(weight,tile_rows=tile_rows)
    if CACHE.resolve()!=CACHE:
        raise ValueError("Unsafe W8 cache root")
    CACHE.mkdir(exist_ok=True)
    tag=_digest(identity)
    state_path=CACHE/(tag+".pt");manifest_path=CACHE/(tag+".json")
    with acquire(CACHE/"prepare.lock"):
        if state_path.is_symlink() or manifest_path.is_symlink():
            raise ValueError("Unsafe W8 cache entries")
        if manifest_path.exists():
            if not manifest_path.is_file() or manifest_path.stat().st_size>64*1024:
                raise ValueError("Invalid W8 cache manifest")
            info=json.loads(manifest_path.read_text(encoding="utf-8"))
            if type(info) is not dict or set(info)!={"identity","content_sha","sha256"} or info["identity"]!=identity:
                raise ValueError("W8 cache source identity mismatch")
            ck=checked_load(state_path,root=CACHE,sha256=info["sha256"],max_bytes=32*1024**2)
            if set(ck)!={"identity","codes","scales"} or ck["identity"]!=identity:
                raise ValueError("W8 cache payload identity mismatch")
            q,s=ck["codes"],ck["scales"]
            _verify_cache(q,s,weight,tile_rows=tile_rows)
            if content_sha(q,s)!=info["content_sha"]:raise ValueError("W8 cache content mismatch")
            return q,s
        if state_path.exists():raise ValueError("Incomplete W8 cache; refusing to overwrite")
        q,s=quantize(weight,tile_rows=tile_rows)
        sha=torch_state(state_path,{"identity":identity,"codes":q,"scales":s})
        json_state(manifest_path,{"identity":identity,"content_sha":content_sha(q,s),"sha256":sha})
    return q,s


def _tied_source(model):
    embed=model.base.embed;cfg=model.base.cfg
    if (not isinstance(embed,nn.Embedding) or not cfg.tie_embeddings or tuple(embed.weight.shape)!=CANONICAL_SHAPE or
        (cfg.vocab_size,cfg.d_model)!=CANONICAL_SHAPE or embed.max_norm is not None or embed.padding_idx is not None or
        embed.weight.requires_grad):
        raise ValueError("W8 supports only the verified original tied FP32 embedding/projection")
    # The reviewed MoteGPT.head is exactly F.linear(x, base.embed.weight).
    from . import base
    if getattr(model.head,"__func__",None) is not base.MoteGPT.head:
        raise ValueError("Unknown effective tied vocabulary projection")
    return embed.weight


def mark_source(model):
    """Called only by verified load_for on CPU before adapter receipt load."""
    from . import base,portable
    if getattr(model,"_nexus_verified_source",None)==base.BASE_ID:
        origin="dense-pinned-pilot20"
    elif getattr(model,"_nexus_verified_portable",None)==portable.ARCHIVE_SHA:
        origin="nf4-portable:"+portable.ARCHIVE_SHA
    else:
        raise ValueError("W8 source lacks verified original or compact lineage")
    weight=_tied_source(model)
    if model.training or any(p.requires_grad and not n.endswith((".A",".B")) for n,p in model.named_parameters()):
        raise ValueError("W8 source must be frozen eval")
    identity=_identity(weight,origin)
    model._nexus_w8_source=(identity,_base_profile(model),_module_stamp(model,exclude_adapters=True))
    return model


def _check_source(model):
    saved=getattr(model,"_nexus_w8_source",None)
    if saved is None:raise ValueError("W8 conversion requires explicit verified CPU source")
    identity,profile,stamp=saved
    weight=_tied_source(model)
    if _base_profile(model)!=profile or _module_stamp(model,exclude_adapters=True)!=stamp or _identity(weight,identity["origin"])!=identity:
        raise ValueError("Verified original W8 source changed before conversion")
    return identity,weight


def _base_profile(model):
    # Source/deployment configuration and adapter operators are immutable,
    # including changes made between requests (not just across a yield).
    from . import peft
    cfg=tuple(sorted(vars(model.base.cfg).items()))
    switches=tuple(getattr(model,k,None) for k in ("window","memory","moe","fp8","_nexus_peft","_nexus_quant_id","_nexus_residual_id"))
    adapters=tuple((name,layer.scale,layer.dropout.p,id(layer.base_layer))
                   for name,layer in model.named_modules() if isinstance(layer,peft.LoRALinear))
    origin=(getattr(model,"_nexus_verified_source",None),getattr(model,"_nexus_verified_portable",None))
    return cfg,switches,id(getattr(model,"extended",None)),adapters,_digest(origin),_digest(getattr(model,"_nexus_rank_map",None))


def _head_profile(head,*,runtime=False):
    return (head.cfg,head.copy_policy,head.reader_policy,head.refine_limit,head.refine_steps if runtime else None)


def mark_adapter(model,head,info):
    """Record the selected, checksum-checked nonfixture adapter after load_state."""
    from . import peft,base
    identity,_=_check_source(model)
    peft.ensure_inference(model)
    training=info["training"]
    if (head.training or info.get("base")!=base.BASE_ID or training.get("fixture") or
        (training.get("curriculum") or {}).get("fixture") or type(info.get("step")) is not int or info["step"]<1 or
        not isinstance(info.get("sha256"),str) or not re.fullmatch(r"[a-f0-9]{64}",info["sha256"]) or
        peft.metadata(model)!=(peft.spec_metadata(peft.Spec(**training.get("peft",{}))),training.get("quantized")) or
        peft.residual_id(model)!=training.get("residual") or peft.rank_manifest(model)!=training.get("rank_map")):
        # Legacy head receipts may omit the zero-adapter PEFT profile; only
        # the exact default head spec and original source are accepted.
        raise ValueError("W8 needs a checked nonfixture, compatible adapter receipt")
    model._nexus_w8_adapter=(info["sha256"],info["step"],id(head),_head_profile(head),_module_stamp(head),_module_stamp(model),_digest(identity))


def prepare(model,head,device,*,tile_rows=256,persist=False):
    """One-way, request/deployment-local conversion after verified adapter load."""
    from . import peft
    _tile_shape(tile_rows);peft.ensure_inference(model)
    device=torch.device(device)
    if device.type not in ("cpu","cuda"):raise ValueError("Unsupported W8 deployment device")
    if device.type=="cuda" and device.index is None:device=torch.device("cuda",torch.cuda.current_device())
    identity,weight=_check_source(model)
    receipt=getattr(model,"_nexus_w8_adapter",None)
    if receipt is None or receipt[2:]!=(id(head),_head_profile(head),_module_stamp(head),_module_stamp(model),_digest(identity)):
        raise ValueError("W8 selected adapter changed or was not verified before conversion")
    if any(p.device!=device for p in head.parameters()):
        raise ValueError("W8 adapter head/device mismatch")
    with torch.inference_mode(False),torch.no_grad():
        q,s=_packed(weight,identity,tile_rows=tile_rows,persist=persist)
        packed=PackedTiedEmbedding(q,s,tile_rows=tile_rows)
        packed_id=content_sha(q,s)
        deployment_id=_digest({"identity":identity,"packed":packed_id,"adapter_sha":receipt[0],"step":receipt[1]})
        model.base.embed=packed
        # Drop old source and any dense CUDA projection cache first.
        for key in ("_nexus_vocab","_nexus_vocab_key","_nexus_w8_source","_nexus_w8_adapter"):
            if hasattr(model,key):delattr(model,key)
        del weight,q,s
        model._nexus_w8_id=deployment_id
        model._nexus_w8_profile=PROFILE
        model._nexus_w8_content=packed_id
        model._nexus_w8_origin=identity
        model._nexus_w8_adapter_sha=receipt[0]
        model._nexus_w8_adapter_step=receipt[1]
        model.to(device)
    model._nexus_w8_stamp=(id(head),_head_profile(head,runtime=True),_base_profile(model),_module_stamp(head),_module_stamp(model))
    model._nexus_w8_request_profile=request_profile(model)
    return model


def active(model):
    if model is None:return False
    return (isinstance(getattr(getattr(model,"base",None),"embed",None),PackedTiedEmbedding) or
            any(hasattr(model,key) for key in ("_nexus_w8_id","_nexus_w8_profile","_nexus_w8_stamp")))


def require_original(model):
    if active(model):raise ValueError("Tied W8 is deployment-only; reload original verified source for training, checkpoint or merge")


def validate_model(model):
    if not active(model):return
    embed=getattr(getattr(model,"base",None),"embed",None)
    if (not isinstance(embed,PackedTiedEmbedding) or getattr(model,"_nexus_w8_profile",None)!=PROFILE or
        not isinstance(getattr(model,"_nexus_w8_id",None),str) or getattr(model,"_nexus_w8_stamp",None) is None or
        hasattr(model,"_nexus_vocab") or getattr(model,"_nexus_merged",False) or embed.training or
        embed.codes.dtype!=torch.int8 or embed.scales.dtype!=torch.float32 or embed.codes.device!=embed.scales.device or
        tuple(embed.codes.shape)!=(embed.num_embeddings,embed.embedding_dim) or embed.scales.shape!=(embed.num_embeddings,)):
        raise ValueError("Invalid or unknown tied W8 deployment profile")
    origin=getattr(model,"_nexus_w8_origin",None)
    packed=getattr(model,"_nexus_w8_content",None)
    adapter=getattr(model,"_nexus_w8_adapter_sha",None)
    step=getattr(model,"_nexus_w8_adapter_step",None)
    if (type(origin) is not dict or origin.get("profile")!=PROFILE or origin.get("shape")!=[embed.num_embeddings,embed.embedding_dim] or
        any(not isinstance(x,str) or not re.fullmatch(r"[a-f0-9]{64}",x) for x in (packed,adapter,origin.get("source_sha"))) or
        type(step) is not int or step<1 or model._nexus_w8_id!=_digest({"identity":origin,"packed":packed,"adapter_sha":adapter,"step":step})):
        raise ValueError("Invalid tied W8 derived lineage")


def request_profile(model):
    if not active(model):return None
    validate_model(model)
    embed=model.base.embed
    return (model._nexus_w8_profile,model._nexus_w8_id,model._nexus_w8_content,_digest(model._nexus_w8_origin),
            model._nexus_w8_adapter_sha,embed.tile_rows,embed.num_embeddings,embed.embedding_dim,id(embed),_base_profile(model))


def validate_request(model,head):
    if not active(model):return
    validate_model(model)
    if head is None or (getattr(model,"_nexus_w8_request_profile",None)!=request_profile(model) or model._nexus_w8_stamp!=(id(head),_head_profile(head,runtime=True),_base_profile(model),_module_stamp(head),_module_stamp(model))):
        raise ValueError("W8 requires the unchanged selected adapter and original deployment device; reload for a new profile")

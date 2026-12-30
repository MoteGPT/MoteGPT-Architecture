"""Checked standalone compact Pilot20 NF4 loader, without source dense weights.

Only QLoRA is supported. A trusted source archive SHA binds the residual and
quantized files; local mutable manifests are not accepted as provenance.
"""
from pathlib import Path
import tempfile
import json
import hashlib
import zipfile
import torch
from torch import nn
from model import ModelConfig,Nano1M,precompute_rope
from checkpoint_contract import check_config,BASE_PROFILE,validate_tensors
from . import base as frozen
from . import peft

HOME=Path(__file__).resolve().parent/"portable"
ARCHIVE_NAME="MoteGPT-Nexus-Portable-NF4-20261223.zip"
# Independently computed on the authorized source Windows PC before transfer.
ARCHIVE_SHA="b205148d6107bde7dcd78504e2e523ebb1a45a1fb2d22af4b753c3e6cf3b5d01"
ARCHIVE_SIZE=176508226
ENTRIES={"nexus/quantized/pilot20-nf4-g64.pt","nexus/quantized/pilot20-nf4-g64.json",
         "nexus/portable/pilot20-residual.pt","nexus/portable/manifest.json"}


def template(config):
    if type(config) is not dict or config.get("d_ff")!=5120 or config.get("max_seq_len")!=2048 or config.get("smear") is not True:
        raise ValueError("Invalid compact Pilot20 configuration")
    base_config=check_config(dict(config,d_ff=2688,max_seq_len=512),{BASE_PROFILE})
    with torch.device("meta"):
        net=frozen.MoteGPT(Nano1M(ModelConfig(**dict(base_config,max_seq_len=2048)))).requires_grad_(False)
        for block in net.base.blocks:
            block.mlp.up=nn.Linear(768,5120,bias=False,device="meta")
            block.mlp.down=nn.Linear(5120,768,bias=False,device="meta")
        net.base.cfg.d_ff=5120
    return net


def heavy_keys(net):
    return {name+".weight" for name,_,_,_ in peft.layers(net)}


def install_residual(net,residual):
    heavy=heavy_keys(net)
    expected={name:value for name,value in net.state_dict().items() if name not in heavy}
    validate_tensors(residual,expected)
    # assign=True preserves source dtype, unlike ordinary load_state_dict;
    # strict canonical FP32 prevents silent mixed-dtype portable backbones.
    if any(t.dtype!=torch.float32 for t in residual.values()):
        raise ValueError("Compact residual must be canonical FP32")
    result=net.load_state_dict(residual,strict=False,assign=True)
    if set(result.missing_keys)!=heavy or result.unexpected_keys:
        raise ValueError("Unexpected missing/unexpected compact state tensors")
    b=net.base
    b.cos,b.sin=precompute_rope(b.cfg.max_seq_len,b.cfg.head_dim,b.cfg.rope_theta,device="cpu")
    return net.requires_grad_(False)


def assemble(config,residual,packed,spec,quant_id,*,stop=None):
    """Assemble from verified parts; useful for deterministic synthetic fixtures."""
    if spec.mode!="qlora":
        raise ValueError("Compact weights are QLoRA only, not exact dense Pilot20")
    peft.check_preparation(stop,"before compact residual installation")
    net=install_residual(template(config),residual)
    peft.check_preparation(stop,"after compact residual installation")
    peft.attach(net,spec,packed_state=packed,expected_content_id=quant_id,stop=stop)
    if any(t.is_meta for t in (*net.parameters(),*net.buffers())):
        raise ValueError("Incomplete compact model: unresolved meta tensor")
    peft.check_preparation(stop,"after compact model assembly")
    return net.eval()


def archive_path():
    for path in (HOME/ARCHIVE_NAME,frozen.ROOT/"nexus"/"transfer"/ARCHIVE_NAME,frozen.ROOT/ARCHIVE_NAME):
        if path.is_file() and path.resolve()==path:
            return path
    return None


def available():
    return archive_path() is not None


def _load_member(archive,name,digest,max_bytes,*,spool_mib=4,stop=None):
    """Stream/check one trusted member to bounded private temporary storage.

    Avoid z.read/BytesIO retaining an entire 70–110 MiB checkpoint copy.
    Large members spool to disk and are removed on success/failure. Tensor
    storage still materializes; this is not mmap or a total RAM bound.
    """
    peft.check_preparation(stop,"before compact member loading")
    info=archive.getinfo(name)
    if not 0<info.file_size<=max_bytes or spool_mib<0:
        raise ValueError("Compact member size mismatch")
    sha=hashlib.sha256();count=0
    with tempfile.SpooledTemporaryFile(max_size=spool_mib*1024**2,mode="w+b") as spool:
        if spool_mib==0:spool.rollover()
        with archive.open(info,"r") as source:
            while True:
                peft.check_preparation(stop,"compact member spool")
                block=source.read(1024**2)
                if not block:break
                count+=len(block)
                if count>max_bytes:raise ValueError("Compact member exceeds bound")
                sha.update(block);spool.write(block)
        if count!=info.file_size or sha.hexdigest()!=digest:
            raise ValueError("Compact member fingerprint/size mismatch")
        peft.check_preparation(stop,"before compact member deserialization")
        spool.seek(0)
        state=torch.load(spool,map_location="cpu",weights_only=True)
        peft.check_preparation(stop,"after compact member deserialization")
    if type(state) is not dict:
        raise ValueError("Invalid compact state")
    return state


def _json_member(archive,name):
    if not 0<archive.getinfo(name).file_size<=64*1024:
        raise ValueError("Invalid compact manifest size")
    return json.loads(archive.read(name))


def load(spec,*,stop=None):
    peft.check_preparation(stop,"before verified compact load")
    path=archive_path()
    if path is None:
        raise FileNotFoundError("Verified portable Pilot20 NF4 archive unavailable")
    with path.open("rb") as f:
        if path.stat().st_size!=ARCHIVE_SIZE:
            raise ValueError("Portable archive does not match the authorized source digest")
        digest=hashlib.sha256()
        while True:
            peft.check_preparation(stop,"portable archive checksum")
            piece=f.read(1024**2)
            if not piece:break
            digest.update(piece)
        if digest.hexdigest()!=ARCHIVE_SHA:
            raise ValueError("Portable archive does not match the authorized source digest")
        f.seek(0)
        with zipfile.ZipFile(f) as z:
            if set(z.namelist())!=ENTRIES or len(z.namelist())!=len(ENTRIES):
                raise ValueError("Unexpected portable archive members")
            info=_json_member(z,"nexus/portable/manifest.json")
            qi=_json_member(z,"nexus/quantized/pilot20-nf4-g64.json")
            if info["source"]!=frozen.BASE_ID or info["heavy_matrices"]!=84:
                raise ValueError("Wrong compact backbone lineage")
            if qi["base"]!=frozen.BASE_ID or qi["format"]!=peft.FORMAT or qi["sha256"]!=info["nf4_sha256"] or qi["content_id"]!=info["quantized"] or info["quantized"]!=peft.CANONICAL_NF4_ID:
                raise ValueError("Residual and NF4 manifests are not paired")
            q=_load_member(z,"nexus/quantized/pilot20-nf4-g64.pt",qi["sha256"],128*1024**2,stop=stop)
            small=_load_member(z,"nexus/portable/pilot20-residual.pt",info["residual_sha256"],128*1024**2,stop=stop)
    if q["base"]!=frozen.BASE_ID or q["format"]!=peft.FORMAT:
        raise ValueError("Wrong NF4 payload lineage")
    if small["base"]!=frozen.BASE_ID or small["config"]!=info["config"] or small["quant_id"]!=info["quantized"]:
        raise ValueError("Wrong residual payload lineage")
    if len(small["residual"])!=info["residual_tensors"]:
        raise ValueError("Residual count mismatch")
    peft.check_preparation(stop,"before compact assembly")
    model=assemble(small["config"],small["residual"],q["matrices"],spec,info["quantized"],stop=stop)
    peft.check_preparation(stop,"after verified compact source assembly")
    model._nexus_verified_portable=ARCHIVE_SHA
    return model

# New explicit derived deployment format. The old independently pinned archive
# above remains the only auto-discovered compact source for training.
DERIVED_SCHEMA="nexus-derived-portable-nf4-v1"
DERIVED_MAX_BYTES=256*1024**2
FIXTURE_SOURCE={"fixture":"DO_NOT_USE_SYNTHETIC_PORTABLE"}
DERIVED_MANIFEST_FIELDS={"schema","fixture","source","heavy_matrices","residual_tensors","config","quantized","nf4_sha256","residual_sha256","residual_id"}


def _sha64(value):
    import re
    return type(value) is str and re.fullmatch(r"[a-f0-9]{64}",value) is not None


def _derived_json(archive,name):
    def pairs(items):
        out={}
        for k,v in items:
            if k in out:raise ValueError("Duplicate derived manifest key")
            out[k]=v
        return out
    def malformed(_):raise ValueError("Nonfinite derived manifest value")
    info=archive.getinfo(name)
    if not 0<info.file_size<=64*1024:raise ValueError("Derived manifest byte limit")
    try:return json.loads(archive.read(info),object_pairs_hook=pairs,parse_constant=malformed)
    except (RecursionError,OverflowError) as exc:raise ValueError("Excess derived manifest nesting/number") from exc


def _derived_eocd(file,size):
    """Exact exporter has four members, no ZIP64/spanning/comment.

    Reject hostile central-directory cardinality before ZipFile builds an
    unbounded Python member list, even if a caller supplied its digest.
    """
    import struct
    if size<22:raise ValueError("Invalid derived ZIP end record")
    file.seek(size-22);raw=file.read(22)
    if len(raw)!=22:raise ValueError("Invalid derived ZIP end record")
    sig,disk,central_disk,on_disk,count,cd_size,cd_offset,comment=struct.unpack("<4s4H2LH",raw)
    if sig!=b"PK\x05\x06" or disk or central_disk or on_disk!=4 or count!=4 or comment or not 1<=cd_size<=64*1024 or cd_offset+cd_size!=size-22:
        raise ValueError("Unexpected derived ZIP members/central directory")
    file.seek(0)


def _derived_structure(archive):
    members=archive.infolist()
    if len(members)!=len(ENTRIES) or {i.filename for i in members}!=ENTRIES:
        raise ValueError("Unexpected/duplicate derived archive members")
    for info in members:
        limit=64*1024 if info.filename.endswith(".json") else 128*1024**2
        # Explicit exporter uses STORED members; no compressed expansion or
        # external extraction in this additional deployment profile.
        if (info.flag_bits&1 or info.compress_type!=zipfile.ZIP_STORED or info.file_size!=info.compress_size or
            not 0<info.file_size<=limit or info.is_dir()):
            raise ValueError("Derived member type/size differs from explicit format")


def _derived_manifests(info,qi,residual_id,quant_id,fixture):
    expected_source=FIXTURE_SOURCE if fixture else frozen.BASE_ID
    if (type(info) is not dict or set(info)!=DERIVED_MANIFEST_FIELDS or info["schema"]!=DERIVED_SCHEMA or
        type(info["fixture"]) is not bool or info["fixture"]!=fixture or info["source"]!=expected_source or
        type(info["heavy_matrices"]) is not int or info["heavy_matrices"]!=84 or type(info["residual_tensors"]) is not int or
        not 1<=info["residual_tensors"]<=512 or type(info["config"]) is not dict or info["quantized"]!=quant_id or
        info["residual_id"]!=residual_id or any(not _sha64(info[k]) for k in ("quantized","nf4_sha256","residual_sha256","residual_id"))):
        raise ValueError("Derived source receipt/independent residual ID differs (fixture not production)")
    if (type(qi) is not dict or set(qi)!={"base","format","sha256","content_id"} or qi["base"]!=expected_source or qi["format"]!=peft.FORMAT or
        qi["sha256"]!=info["nf4_sha256"] or qi["content_id"]!=quant_id):
        raise ValueError("Derived packed and residual manifests are not paired")
    return expected_source


def _ordinary_identity(st):
    import stat
    if not stat.S_ISREG(st.st_mode) or st.st_nlink!=1 or getattr(st,"st_file_attributes",0)&0x400:
        raise ValueError("Derived archive must be an ordinary, nonlinked local file")
    return st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns


def _load_explicit(spec,path,expected_sha,expected_residual_id,*,stop=None,fixture=False,fixture_quant_id=None):
    """Independent digest and residual receipt are mandatory, never autodiscovered.

    fixture=True is only for internal DO_NOT_USE unit tests; public load_explicit
    never sets it. An explicit receipt is a trust input from the checked source
    export, not a signature or proof from a user-edited archive manifest.
    """
    import os
    if spec.mode!="qlora" or not _sha64(expected_sha) or not _sha64(expected_residual_id) or type(fixture) is not bool:
        raise ValueError("Explicit derived deployment requires QLoRA and independent archive SHA/residual ID")
    quant_id=fixture_quant_id if fixture else peft.CANONICAL_NF4_ID
    if not _sha64(quant_id) or (not fixture and fixture_quant_id is not None):raise ValueError("Invalid derived quantized lineage")
    peft.check_preparation(stop,"before explicit derived archive access")
    path=Path(path).absolute()
    if path.resolve()!=path or path.suffix.lower()!=".zip" or path.name.casefold()==ARCHIVE_NAME.casefold():raise ValueError("Unsafe/reserved explicit derived archive path")
    initial=_ordinary_identity(path.lstat())
    if not 0<initial[2]<=DERIVED_MAX_BYTES:raise ValueError("Derived archive size bound")
    fd=os.open(path,os.O_RDONLY|getattr(os,"O_BINARY",0)|getattr(os,"O_NOFOLLOW",0)|getattr(os,"O_NONBLOCK",0))
    with os.fdopen(fd,"rb") as f:
        if _ordinary_identity(os.fstat(f.fileno()))!=initial:raise ValueError("Derived archive changed before read")
        digest=hashlib.sha256();seen=0
        while True:
            peft.check_preparation(stop,"explicit derived archive SHA")
            piece=f.read(1024**2)
            if not piece:break
            seen+=len(piece)
            if seen>DERIVED_MAX_BYTES:raise ValueError("Derived archive byte limit")
            digest.update(piece)
        if seen!=initial[2] or digest.hexdigest()!=expected_sha:
            raise ValueError("Explicit derived archive does not match independent SHA256")
        peft.check_preparation(stop,"before explicit derived manifests")
        _derived_eocd(f,seen)
        with zipfile.ZipFile(f) as z:
            _derived_structure(z)
            info=_derived_json(z,"nexus/portable/manifest.json");qi=_derived_json(z,"nexus/quantized/pilot20-nf4-g64.json")
            source=_derived_manifests(info,qi,expected_residual_id,quant_id,fixture)
            # Validate the exact geometry before loading any heavy tensor member.
            checked=template(info["config"])
            if len(heavy_keys(checked))!=84 or len(checked.state_dict())-84!=info["residual_tensors"]:
                raise ValueError("Derived manifest residual geometry differs")
            del checked
            q=_load_member(z,"nexus/quantized/pilot20-nf4-g64.pt",qi["sha256"],128*1024**2,stop=stop)
            small=_load_member(z,"nexus/portable/pilot20-residual.pt",info["residual_sha256"],128*1024**2,stop=stop)
        if _ordinary_identity(os.fstat(f.fileno()))!=initial or _ordinary_identity(path.lstat())!=initial:
            raise ValueError("Explicit derived archive changed during checked load")
    if (type(q) is not dict or set(q)!={"base","format","matrices"} or q["base"]!=source or q["format"]!=peft.FORMAT or
        type(small) is not dict or set(small)!={"base","config","quant_id","residual_id","residual"} or small["base"]!=source or
        small["config"]!=info["config"] or small["quant_id"]!=quant_id or small["residual_id"]!=expected_residual_id or
        type(small["residual"]) is not dict or len(small["residual"])!=info["residual_tensors"]):
        raise ValueError("Derived tensor payload lineage differs")
    peft.check_preparation(stop,"before explicit derived assembly")
    model=assemble(small["config"],small["residual"],q["matrices"],spec,quant_id,stop=stop)
    if peft.residual_id(model)!=expected_residual_id or peft.metadata(model)[1]!=quant_id:
        raise ValueError("Actual assembled derived residual/packed identity differs from independent receipt")
    model._nexus_verified_portable=expected_sha
    model._nexus_derived_inference_only=True
    model._nexus_derived_receipt=dict(archive_sha256=expected_sha,residual_id=expected_residual_id,quantized=quant_id,fixture=fixture)
    model._nexus_derived_source_stamp=_source_stamp(model)
    peft.check_preparation(stop,"after explicit derived verification")
    return model.eval()


def load_explicit(spec,path,expected_sha,expected_residual_id,*,stop=None):
    return _load_explicit(spec,path,expected_sha,expected_residual_id,stop=stop)


def derived_active(model):
    return bool(getattr(model,"_nexus_derived_inference_only",False) or getattr(model,"_nexus_derived_receipt",None) is not None or getattr(model,"_nexus_derived_source_stamp",None) is not None)


def _source_stamp(model):
    from . import tied_w8
    receipt=getattr(model,"_nexus_derived_receipt",None)
    if (getattr(model,"_nexus_derived_inference_only",False) is not True or type(receipt) is not dict or set(receipt)!={"archive_sha256","residual_id","quantized","fixture"} or
        any(not _sha64(receipt[k]) for k in ("archive_sha256","residual_id","quantized")) or type(receipt["fixture"]) is not bool or
        receipt["archive_sha256"]!=getattr(model,"_nexus_verified_portable",None) or receipt["residual_id"]!=peft.residual_id(model) or
        receipt["quantized"]!=peft.metadata(model)[1] or (not receipt["fixture"] and receipt["quantized"]!=peft.CANONICAL_NF4_ID)):
        raise ValueError("Invalid explicit derived source receipt/profile")
    return tied_w8._base_profile(model),tied_w8._module_stamp(model,exclude_adapters=True),tied_w8._digest(receipt)


def _check_source(model):
    if getattr(model,"_nexus_derived_source_stamp",None)!=_source_stamp(model):
        raise ValueError("Verified explicit derived source changed; reload original verified bundle")
    peft.ensure_inference(model)


def prepare_device(model,device):
    """Trusted one-way device transfer before checking/loading target adapter."""
    _check_source(model)
    if getattr(model,"_nexus_derived_adapter",None) is not None:raise ValueError("Reload derived source before changing deployment device")
    d=torch.device(device)
    if d.type not in ("cpu","cuda"):raise ValueError("Unsupported derived deployment device")
    if d.type=="cuda" and d.index is None:d=torch.device("cuda",torch.cuda.current_device())
    model.to(d);peft.training(model,False)
    model._nexus_derived_source_stamp=_source_stamp(model)
    return model


def before_adapter_load(model):
    if not derived_active(model):return
    _check_source(model)
    # Failed/rejected reload cannot retain the previous deployment receipt.
    model._nexus_derived_adapter=None


def _adapter_stamp(model,head):
    from . import tied_w8
    _check_source(model)
    if head is None or head.training:raise ValueError("Derived deployment needs checked eval Nexus head")
    return id(head),tied_w8._head_profile(head),tied_w8._module_stamp(head),tied_w8._module_stamp(model),_source_stamp(model)


def mark_adapter(model,head,info,*,allow_fixture=False):
    """Internal: only after train.load_state checked target receipt and bytes."""
    _check_source(model);receipt=model._nexus_derived_receipt;t=info["training"]
    fixture=bool(t.get("fixture") or (t.get("curriculum") or {}).get("fixture"))
    if (head.training or info.get("base")!=frozen.BASE_ID or fixture!=receipt["fixture"] or (fixture and not allow_fixture) or
        type(info.get("step")) is not int or info["step"]<1 or not _sha64(info.get("sha256")) or
        peft.metadata(model)!=(peft.spec_metadata(peft.Spec(**t.get("peft",{}))),receipt["quantized"]) or
        t.get("quantized")!=receipt["quantized"] or t.get("residual")!=receipt["residual_id"] or peft.rank_manifest(model)!=t.get("rank_map") or
        head.copy_policy!=t.get("copy_policy","all") or head.reader_policy!=t.get("reader_policy","mixed-v1") or head.refine_limit!=t.get("refine_steps",2)):
        raise ValueError("Derived inference requires checked compatible target adapter receipt/head")
    model._nexus_derived_adapter=dict(sha256=info["sha256"],step=info["step"],stamp=_adapter_stamp(model,head),depth=head.refine_steps)


def select_depth(model,head,depth):
    """Explicit inference-only depth choice after verified adapter load."""
    validate_request(model,head)
    head.set_refine_steps(depth)
    model._nexus_derived_adapter["depth"]=head.refine_steps


def validate_request(model,head):
    if not derived_active(model):return
    saved=getattr(model,"_nexus_derived_adapter",None)
    if (type(saved) is not dict or set(saved)!={"sha256","step","stamp","depth"} or not _sha64(saved["sha256"]) or
        type(saved["step"]) is not int or saved["step"]<1 or head is None or head.refine_steps!=saved["depth"] or saved["stamp"]!=_adapter_stamp(model,head)):
        raise ValueError("Explicit derived inference needs the unchanged checked selected adapter receipt/head; reload source and adapter")


def request_profile(model):
    """Cheap scalar/receipt revision stamp for a previously checked request.

    Fresh requests perform full immutable source+adapter tensor checks. During
    streaming RequestGuard already stamps every parameter/buffer; only add
    derived receipt and operator geometry here, not a duplicate tensor walk.
    """
    if not derived_active(model):return None
    from . import tied_w8
    saved=getattr(model,"_nexus_derived_adapter",None);receipt=getattr(model,"_nexus_derived_receipt",None)
    if (getattr(model,"_nexus_derived_inference_only",False) is not True or type(receipt) is not dict or
        type(saved) is not dict or getattr(model,"_nexus_derived_source_stamp",None) is None):
        raise ValueError("Explicit derived receipt changed during generation")
    return (tied_w8._digest(receipt),id(saved),id(saved.get("stamp")),saved.get("sha256"),saved.get("step"),saved.get("depth"),
            id(model._nexus_derived_source_stamp),tied_w8._base_profile(model))

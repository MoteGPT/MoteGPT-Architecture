"""Export only the verified original Pilot20 into explicit QLoRA deployment source.

CPU only. No original/checkpoint/data writes, no external upload, no training.
A separate trusted record of the printed archive SHA and residual ID is needed.
"""
import argparse
from dataclasses import asdict
from datetime import datetime,timedelta,timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import zipfile
import torch
from torch import nn
from . import base as frozen,peft,portable,tied_w8
from checkpoint_contract import validate_tensors

MIB=1024**2


def output_path(path):
    path=Path(path).absolute()
    if path.suffix.lower()!=".zip" or path.name.casefold()==portable.ARCHIVE_NAME.casefold() or not path.parent.is_dir() or path.parent.resolve()!=path.parent or path.resolve()!=path:
        raise ValueError("Select a new ordinary local .zip output, not the reserved legacy archive name, in an existing nonlinked directory")
    if path.exists() or path.is_symlink():raise ValueError("Derived archive output already exists; choose a different name")
    return path


def _hash_file(path,limit,stop):
    h=hashlib.sha256();seen=0
    with path.open("rb") as f:
        while True:
            peft.check_preparation(stop,"derived staged file SHA")
            block=f.read(MIB)
            if not block:break
            seen+=len(block)
            if seen>limit:raise ValueError("Derived staged artifact exceeds byte bound")
            h.update(block)
    if not 0<seen<=limit or path.stat().st_size!=seen:raise ValueError("Derived staged artifact size differs")
    return h.hexdigest(),seen


def _tensor_file(path,payload,stop):
    peft.check_preparation(stop,"before derived tensor serialization")
    with path.open("xb") as f:
        torch.save(payload,f);f.flush();os.fsync(f.fileno())
    peft.check_preparation(stop,"after derived tensor serialization")
    return _hash_file(path,128*MIB,stop)


def _json_file(path,payload,stop):
    peft.check_preparation(stop,"derived manifest staging")
    raw=json.dumps(payload,ensure_ascii=True,sort_keys=True,separators=(",",":"),allow_nan=False).encode("ascii")
    if not 0<len(raw)<=64*1024:raise ValueError("Derived manifest exceeds byte bound")
    with path.open("xb") as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return hashlib.sha256(raw).hexdigest(),len(raw)


def _source_parts(model,fixture,stop):
    tied_w8.require_original(model);peft.require_complete(model)
    peft.check_preparation(stop,"before explicit source validation")
    if (not fixture and getattr(model,"_nexus_verified_source",None)!=frozen.BASE_ID) or getattr(model,"_nexus_peft",None) is not None or model.training:
        raise ValueError("Export requires checksum-verified unmodified original CPU source, not a trained/portable adapter")
    if any(p.requires_grad or p.device.type!="cpu" or p.dtype!=torch.float32 for p in model.parameters()):
        raise ValueError("Export requires frozen CPU FP32 original")
    cfg=asdict(model.base.cfg)
    meta=portable.template(cfg);heavy=portable.heavy_keys(meta)
    if len(heavy)!=84:raise ValueError("Wrong derived original matrix count")
    actual=model.state_dict();expected=meta.state_dict()
    if set(actual)!=set(expected) or any(t.shape!=expected[k].shape or t.dtype!=expected[k].dtype for k,t in actual.items()):
        raise ValueError("Derived source topology differs from exact portable template")
    for left,right in zip(peft.layers(model),peft.layers(meta)):
        name,_,_,layer=left;other=right[3]
        if name!=right[0] or type(layer) is not nn.Linear or layer.bias is not None or (layer.in_features,layer.out_features)!=(other.in_features,other.out_features):
            raise ValueError("Derived original dense matrix geometry differs")
    residual={}
    for name,value in actual.items():
        peft.check_preparation(stop,"derived residual validation")
        if name in heavy:continue
        t=value.detach().cpu().contiguous()
        if t.dtype!=torch.float32:raise ValueError("Derived residual is not canonical FP32")
        # Avoid serializing a larger storage behind a sliced residual view.
        if t.storage_offset()!=0 or t.untyped_storage().nbytes()!=t.numel()*t.element_size():t=t.clone()
        residual[name]=t
    validate_tensors(residual,{k:v for k,v in expected.items() if k not in heavy})
    residual_id=peft.residual_fingerprint(model,stop=stop)
    del meta,expected,actual
    packed=peft.make_cache(model,stop=stop)
    cid=peft.check_cache(model,packed,stop=stop)
    if not fixture and cid!=peft.CANONICAL_NF4_ID:
        raise ValueError("Derived NF4 content differs from independently pinned original quantization")
    peft.check_preparation(stop,"after explicit source quantization")
    return cfg,residual,packed,residual_id,cid


def _copy_member(z,name,path,size,stop):
    peft.check_preparation(stop,"before derived ZIP member packing")
    copied=0
    with path.open("rb") as f,z.open(name,"w") as w:
        while True:
            peft.check_preparation(stop,"derived ZIP member packing")
            block=f.read(MIB)
            if not block:break
            copied+=len(block)
            if copied>size:raise ValueError("Derived staged member grew")
            w.write(block)
    if copied!=size:raise ValueError("Derived staged member size changed")


def _verify_zip(path,entries,stop):
    with path.open("rb") as f:
        portable._derived_eocd(f,path.stat().st_size)
    with zipfile.ZipFile(path) as z:
        portable._derived_structure(z)
        for name,(_,sha,size) in entries.items():
            peft.check_preparation(stop,"derived staged ZIP verification")
            h=hashlib.sha256();seen=0
            with z.open(name,"r") as f:
                while True:
                    peft.check_preparation(stop,"derived staged ZIP member SHA")
                    block=f.read(MIB)
                    if not block:break
                    seen+=len(block)
                    if seen>size:raise ValueError("Derived ZIP member exceeds staged size")
                    h.update(block)
            if seen!=size or h.hexdigest()!=sha:raise ValueError("Derived ZIP member differs from staged source")


def _publish(staged,dest,stop):
    peft.check_preparation(stop,"before derived exclusive archive publication")
    # Its staged inode is the only file allowed to appear at the final name.
    # Same-volume link is exclusive/no-clobber; never replace or auto-unlink
    # any final path, including external collisions or late IO failure.
    a=staged.stat();sid=(a.st_dev,a.st_ino,a.st_size,a.st_mtime_ns)
    if dest.exists() or dest.is_symlink():raise ValueError("Derived archive output appeared; refusing overwrite")
    try:
        os.link(staged,dest)
        b=dest.lstat()
        if dest.is_symlink() or (b.st_dev,b.st_ino,b.st_size,b.st_mtime_ns)!=sid:
            raise ValueError("Derived archive published identity changed; preserve and inspect")
        if os.name!="nt":
            fd=os.open(dest.parent,os.O_RDONLY)
            try:os.fsync(fd)
            finally:os.close(fd)
    except OSError as exc:raise ValueError("Exclusive derived archive publication refused; preserve any existing artifact") from exc
    # No STOP check inside/after this short publication transaction. A complete
    # artifact that was already committed receives its exact detached receipt.


def _export_model(model,output,*,stop=None,fixture=False):
    """Internal fixture path marks DO_NOT_USE and never public-production load."""
    if type(fixture) is not bool:raise ValueError("Invalid derived fixture profile")
    out=output_path(output);peft.check_preparation(stop,"before derived export staging")
    source=portable.FIXTURE_SOURCE if fixture else frozen.BASE_ID
    cfg,residual,packed,residual_id,cid=_source_parts(model,fixture,stop)
    with tempfile.TemporaryDirectory(prefix=".nexus-derived-stage-",dir=out.parent) as temp:
        stage=Path(temp).resolve()
        q=stage/"packed.pt";r=stage/"residual.pt";qi=stage/"packed.json";m=stage/"manifest.json"
        qsha,qsize=_tensor_file(q,dict(base=source,format=peft.FORMAT,matrices=packed),stop)
        rsha,rsize=_tensor_file(r,dict(base=source,config=cfg,quant_id=cid,residual_id=residual_id,residual=residual),stop)
        record=dict(schema=portable.DERIVED_SCHEMA,fixture=fixture,source=source,heavy_matrices=84,residual_tensors=len(residual),config=cfg,
                    quantized=cid,nf4_sha256=qsha,residual_sha256=rsha,residual_id=residual_id)
        packed_info=dict(base=source,format=peft.FORMAT,sha256=qsha,content_id=cid)
        portable._derived_manifests(record,packed_info,residual_id,cid,fixture)
        qisha,qisize=_json_file(qi,packed_info,stop);msha,msize=_json_file(m,record,stop)
        entries={"nexus/quantized/pilot20-nf4-g64.pt":(q,qsha,qsize),"nexus/quantized/pilot20-nf4-g64.json":(qi,qisha,qisize),
                 "nexus/portable/pilot20-residual.pt":(r,rsha,rsize),"nexus/portable/manifest.json":(m,msha,msize)}
        archive=stage/"derived.zip"
        with zipfile.ZipFile(archive,"x",compression=zipfile.ZIP_STORED,allowZip64=False) as z:
            for name,(p,_,size) in entries.items():_copy_member(z,name,p,size,stop)
        peft.check_preparation(stop,"after derived ZIP packing")
        with archive.open("rb+") as f:f.flush();os.fsync(f.fileno())
        _verify_zip(archive,entries,stop)
        archive_sha,archive_size=_hash_file(archive,portable.DERIVED_MAX_BYTES,stop)
        _publish(archive,out,stop)
    return dict(schema="nexus-explicit-deployment-receipt-v1",archive=str(out),bytes=archive_size,sha256=archive_sha,residual_id=residual_id,
                quantized=cid,source=source,fixture=fixture,inference_only=True,
                trust_note="Keep this independently observed SHA256/residual ID from the checked original export separately; do not infer trust from archive manifests.")


def export_original(output,*,stop=None):
    """Actual checked original source only. No public fixture flag or fallback."""
    import psutil
    out=output_path(output);peft.check_preparation(stop,"before derived resource check")
    if psutil.virtual_memory().available<4096*MIB or shutil.disk_usage(out.parent).free<512*MIB:
        raise ValueError("Derived export needs conservative available host RAM 4096 MiB and free disk 512 MiB; not a peak guarantee")
    model=frozen.load("cpu",stop=stop) # exact pinned original only
    peft.check_preparation(stop,"after verified original load")
    return _export_model(model,out,stop=stop)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,type=Path,help="New explicit local .zip path, never overwrite")
    p.add_argument("--deadline",required=True,help="Explicit timezone-aware ISO deadline; 2-minute reserve")
    p.add_argument("--stop-file",type=Path,help="Optional explicit local presence marker; never written or read")
    p.add_argument("--threads",type=int,default=2)
    a=p.parse_args()
    try:
        end=datetime.fromisoformat(a.deadline)
        if end.tzinfo is None or not 1<=a.threads<=8:raise ValueError("Invalid derived CPU/deadline options")
        marker=None if a.stop_file is None else a.stop_file.absolute()
        if marker is not None and (not marker.parent.is_dir() or marker.parent.resolve()!=marker.parent):raise ValueError("Unsafe explicit STOP marker parent")
        stop=lambda:datetime.now(timezone.utc)>=end-timedelta(minutes=2) or (marker is not None and (marker.exists() or marker.is_symlink()))
        peft.check_preparation(stop,"before explicit derived export")
        torch.set_num_threads(a.threads)
        result=export_original(a.output,stop=stop)
    except (ValueError,OSError,TimeoutError,TypeError) as exc:p.error(str(exc))
    print(json.dumps(result,ensure_ascii=True,indent=2,allow_nan=False),flush=True)


if __name__=="__main__":main()

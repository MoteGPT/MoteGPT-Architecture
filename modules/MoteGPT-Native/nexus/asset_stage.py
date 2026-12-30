"""Explicit pinned seven-asset transfer into a verified sibling experiment.

Default read-only dry-run; --copy additionally requires exact current plan SHA.
No external download, environment relocation, held-out read, overwrite,
launch or original change. Cancellation preserves complete published files
and refuses foreign/partial targets. Trusted ordinary local filesystem;
not a sandbox against hostile concurrent mutation or every power-loss case.
"""
import argparse
from contextlib import contextmanager
from datetime import datetime, timedelta
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import sys
import tempfile
import uuid

from . import preflight as p
from . import release_stage as release

SCHEMA="nexus-pinned-asset-stage-v1"
PLAN_SCHEMA="nexus-pinned-asset-plan-v1"
RECEIPT="ASSET_TRANSFER_RECEIPT.json"
STOP="ASSET_TRANSFER_STOP"
SCOPE="Verified independent ordinary byte copies of only four pinned source weights, two receipts and train split; no .win/val/test/raw corpus/launch; not model semantic acceptance"
MIB=1024**2
BLOCK=MIB
RESERVE=512*MIB
RECEIPT_LIMIT=256*1024
META_LIMIT=2*MIB


class Cancelled(TimeoutError):pass


def canonical(value):return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode("utf-8")


def digest(value):return hashlib.sha256(canonical(value)).hexdigest()


def specs(pins=p.PINS):
    out={name:{"sha256":pins.base[key],"max_bytes":cap*MIB,"kind":"weight"} for key,name,cap in p.ORIGINALS}
    out[p.NIGHT_RECEIPT]={"sha256":None,"max_bytes":META_LIMIT,"kind":"night-receipt"}
    out[p.TRAIN_FILE]={"sha256":pins.train_sha,"max_bytes":256*MIB,"kind":"train"}
    out[p.TRAIN_MANIFEST]={"sha256":None,"max_bytes":META_LIMIT,"kind":"train-manifest"}
    return out


def json_object(raw,limit=META_LIMIT):
    if not 0<len(raw)<=limit:raise ValueError("Invalid asset metadata byte length")
    def invalid(x):raise ValueError("Nonfinite JSON constant")
    try:value=json.loads(raw,object_pairs_hook=release.unique_object,parse_constant=invalid)
    except (RecursionError,UnicodeError) as exc:raise ValueError("Invalid asset metadata structure") from exc
    if type(value) is not dict:raise ValueError("Expected asset metadata object")
    return value


def validate_semantic(raw,kind,pins):
    value=json_object(raw)
    if kind=="night-receipt":
        progress=value.get("progress")
        if value.get("sha256")!=pins.base["night"] or type(value.get("slot")) is not int or value["slot"]!=1 or type(progress) is not dict or type(progress.get("step")) is not int or progress["step"]!=227130:
            raise ValueError("Original pinned night receipt/slot/step differs")
    elif kind=="train-manifest":
        token=value.get("tokenizer");outputs=value.get("outputs")
        train=outputs.get("train.jsonl") if type(outputs) is dict else None
        if type(token) is not dict or token.get("sha256")!=pins.base["tokenizer"] or type(train) is not dict or train.get("sha256")!=pins.train_sha or type(train.get("examples")) is not int or train["examples"]!=pins.train_count:
            raise ValueError("Original pinned train-only manifest differs")
    else:raise ValueError("Unknown semantic receipt kind")


def file_identity(st):
    if not stat.S_ISREG(st.st_mode) or st.st_nlink!=1 or getattr(st,"st_file_attributes",0)&release.REPARSE or st.st_ino<=0:
        raise ValueError("Asset verification requires ordinary independent file identity")
    return [int(st.st_dev),int(st.st_ino),int(st.st_size),int(st.st_mtime_ns),int(st.st_ctime_ns)]


def root_identity(path):
    st=release.ordinary(path,directory=True).lstat()
    if st.st_ino<=0:raise ValueError("Directory has no reliable ordinary file identity")
    return [int(st.st_dev),int(st.st_ino)]


def roots(experiment,original):
    experiment=release.ordinary(experiment,directory=True);original=release.ordinary(original,directory=True)
    if experiment.parent!=original.parent or experiment.name.casefold()==original.name.casefold() or root_identity(experiment)==root_identity(original):
        raise ValueError("Transfer requires distinct physical original and experimental sibling roots")
    return experiment,original


def asset_path(root,name,*,missing_ok=False):
    """Fixed allowlisted names/receipt. Never recursively scan."""
    if name not in set(specs())|{p.TOKENIZER_FILE,RECEIPT}:raise ValueError("Nonallowlisted asset path")
    current=root;parts=name.split("/")
    for i,part in enumerate(parts):
        current=current/part
        try:current.lstat()
        except FileNotFoundError:
            if not missing_ok:raise FileNotFoundError(f"Missing required asset: {name}")
            return root.joinpath(*parts),False
        release.ordinary(current,directory=i<len(parts)-1)
    return current,True


def check_stop(stop):
    if stop():raise Cancelled("Asset transfer STOP/deadline reserve reached")


def scan(path,spec,stop,*,pins=p.PINS,expected=None,identity=None,sink=None):
    """Hash bounded streaming bytes on one checked opened file. No model load."""
    check_stop(stop);path=release.ordinary(path,directory=False)
    observed=file_identity(path.lstat())
    if identity is not None and observed!=identity:raise ValueError(f"Source or target identity changed: {path.name}")
    if not 0<observed[2]<=spec["max_bytes"]:raise ValueError(f"Invalid pinned asset byte size: {path.name}")
    wanted=expected if expected is not None else spec["sha256"]
    if wanted is not None and not release.sha(wanted):raise ValueError("Expected asset SHA-256 is invalid")
    h=hashlib.sha256();seen=lines=0;last=b"";small=bytearray() if spec["kind"] in ("night-receipt","train-manifest") else None
    with path.open("rb") as f:
        if file_identity(os.fstat(f.fileno()))!=observed:raise ValueError(f"Asset changed before read: {path.name}")
        while True:
            check_stop(stop);chunk=f.read(BLOCK)
            if not chunk:break
            seen+=len(chunk)
            if seen>spec["max_bytes"] or seen>observed[2]:raise ValueError(f"Asset changed/exceeded cap: {path.name}")
            h.update(chunk)
            if spec["kind"]=="train":lines+=chunk.count(b"\n");last=chunk[-1:]
            if small is not None:small.extend(chunk)
            if sink is not None and sink.write(chunk)!=len(chunk):raise OSError("Short asset copy write")
        if seen!=observed[2] or file_identity(os.fstat(f.fileno()))!=observed:raise ValueError(f"Asset changed during read: {path.name}")
    check_stop(stop);release.ordinary(path,directory=False)
    if file_identity(path.lstat())!=observed:raise ValueError(f"Asset path changed during read: {path.name}")
    actual=h.hexdigest()
    if wanted is not None and actual!=wanted:raise ValueError(f"Pinned/selected asset SHA mismatch: {path.name}")
    if spec["kind"]=="train":
        lines+=int(last!=b"\n")
        if lines!=pins.train_count:raise ValueError("Pinned train line count differs")
    else:lines=None
    if small is not None:validate_semantic(bytes(small),spec["kind"],pins)
    return {"sha256":actual,"bytes":seen,"identity":observed,"lines":lines}


def verify_tokenizer(root,pins,stop):
    path,_=asset_path(root,p.TOKENIZER_FILE)
    return scan(path,{"sha256":pins.base["tokenizer"],"max_bytes":32*MIB,"kind":"tokenizer"},stop,pins=pins)["sha256"]


def release_binding(meta):
    return {"revision":meta["revision"],"release_manifest_sha256":meta["release_manifest_sha256"],"patch_manifest_sha256":meta["patch_manifest_sha256"],"patch_archive_sha256":meta["patch_archive_sha256"]}


def validate_binding(binding):
    if (type(binding) is not dict or set(binding)!={"revision","release_manifest_sha256","patch_manifest_sha256","patch_archive_sha256"} or type(binding["revision"]) is not str or not binding["revision"].startswith("N") or not all(release.sha(binding[k]) for k in ("release_manifest_sha256","patch_manifest_sha256","patch_archive_sha256"))):
        raise ValueError("Invalid transfer release binding")


def validate_entries(entries,pins):
    expected=specs(pins)
    if type(entries) is not dict or set(entries)!=set(expected):raise ValueError("Transfer inventory is not exact seven assets")
    for name,spec in expected.items():
        rec=entries[name]
        if (type(rec) is not dict or set(rec)!={"sha256","bytes","identity","lines"} or not release.sha(rec["sha256"]) or (spec["sha256"] is not None and rec["sha256"]!=spec["sha256"]) or
            type(rec["bytes"]) is not int or not 0<rec["bytes"]<=spec["max_bytes"] or type(rec["identity"]) is not list or len(rec["identity"])!=5 or any(type(x) is not int for x in rec["identity"]) or rec["identity"][1]<=0 or rec["identity"][2]!=rec["bytes"] or
            (spec["kind"]=="train" and (type(rec["lines"]) is not int or rec["lines"]!=pins.train_count)) or (spec["kind"]!="train" and rec["lines"] is not None)):
            raise ValueError(f"Invalid asset receipt record: {name}")


def valid_root_id(value):return type(value) is list and len(value)==2 and all(type(x) is int for x in value) and value[1]>0


def verify_receipt(root,binding,*,pins=p.PINS,source_snapshot=None,destinations=None,stop=lambda:False):
    """Optional metadata binding; independent actual pilot preflight mandatory.

    Doctor supplies no original source: verify current target identities and
    two small exact receipt hashes only, never follow recorded original path.
    Transfer supplies both full freshly hashed source/destination maps.
    """
    validate_binding(binding);path,exists=asset_path(root,RECEIPT,missing_ok=True)
    if not exists:return None
    check_stop(stop);raw=release.read_ordinary(path,RECEIPT_LIMIT);record=json_object(raw,RECEIPT_LIMIT)
    keys={"schema","release","source_snapshot","source_snapshot_sha256","destination_root","destination_identity","destinations","plan_sha256","completed_at","scope","sha256"}
    if set(record)!=keys or record["schema"]!=SCHEMA or record["release"]!=binding or record["scope"]!=SCOPE or not release.sha(record["sha256"]) or record["sha256"]!=digest({k:v for k,v in record.items() if k!="sha256"}) or not release.sha(record["plan_sha256"]):
        raise ValueError("Existing asset receipt has wrong release/profile/hash; preserve it")
    stamp=datetime.fromisoformat(record["completed_at"])
    if stamp.tzinfo is None:raise ValueError("Asset receipt has invalid completion timestamp")
    src=record["source_snapshot"]
    if type(src) is not dict or set(src)!={"root","root_identity","tokenizer_sha256","assets"} or type(src["root"]) is not str or not valid_root_id(src["root_identity"]) or src["tokenizer_sha256"]!=pins.base["tokenizer"] or record["source_snapshot_sha256"]!=digest(src):
        raise ValueError("Existing receipt source snapshot differs")
    source=Path(src["root"])
    if not source.is_absolute() or source.parent!=root.parent or source.name.casefold()==root.name.casefold() or record["destination_root"]!=str(root) or record["destination_identity"]!=root_identity(root) or src["root_identity"]==record["destination_identity"]:
        raise ValueError("Existing receipt is not for this distinct sibling experiment")
    validate_entries(src["assets"],pins);validate_entries(record["destinations"],pins)
    for name,spec in specs(pins).items():
        a,b=src["assets"][name],record["destinations"][name]
        if any(a[k]!=b[k] for k in ("sha256","bytes","lines")) or a["identity"][:2]==b["identity"][:2]:raise ValueError(f"Asset receipt source/destination mismatch: {name}")
        # Current identity recheck also after a full observed destination map:
        # a target can change between the receipt's precommit and publication.
        check_stop(stop);target,_=asset_path(root,name);actual=file_identity(target.lstat())
        if actual!=b["identity"]:raise ValueError(f"Recorded destination identity changed: {name}")
        if destinations is None and spec["kind"] in ("night-receipt","train-manifest"):
            if scan(target,spec,stop,pins=pins,expected=b["sha256"],identity=actual)!=b:raise ValueError(f"Recorded destination metadata bytes differ: {name}")
    if source_snapshot is not None and src!=source_snapshot:raise ValueError("Existing receipt source snapshot no longer matches current original")
    if destinations is not None and record["destinations"]!=destinations:raise ValueError("Existing receipt destinations no longer match current experiment")
    if release.read_ordinary(path,RECEIPT_LIMIT)!=raw:raise ValueError("Asset receipt changed during verification")
    return {"state":"RECEIPT_CONSISTENT","receipt_sha256":release.digest(raw),"source_snapshot_sha256":record["source_snapshot_sha256"],"bound_release":binding,"completed_at":record["completed_at"],"files":7,
            "evidence":"Bound receipt/current identities and two small metadata byte checks; actual pinned weight/train byte verification and semantic smoke remain mandatory" if destinations is None else "Current source and all seven destination bytes and identities verified"}


def clock_value(now):return datetime.now(p.MSK) if now is None else now() if callable(now) else now


def guard(root,deadline,now=None,stop_requested=lambda:False):
    end=datetime.fromisoformat(deadline);current=clock_value(now)
    if end.tzinfo is None or current.tzinfo is None:raise ValueError("Transfer deadline/current time must include timezone")
    if not p.WINDOW_START<=current<p.WINDOW_STOP or not current+timedelta(minutes=2)<end<=p.WINDOW_STOP:
        raise ValueError("Asset transfer outside authorized Dec24 08:40–14:45 MSK window/deadline reserve")
    marker=root/STOP
    def stopped():
        if stop_requested() or clock_value(now)>=end-timedelta(minutes=2):return True
        try:marker.lstat()
        except FileNotFoundError:return False
        return True
    return end.astimezone(p.MSK).isoformat(),stopped


def disk_free(root,disk_probe):return int(disk_probe(root).free)


def plan(experiment,original,release_sha,patch_sha,deadline,*,pins=p.PINS,now=None,disk_probe=shutil.disk_usage,stop_requested=lambda:False):
    """Read-only full source and existing destination digest plan."""
    experiment,original=roots(experiment,original);end,stop=guard(experiment,deadline,now,stop_requested)
    check_stop(stop)
    meta=release.verify_directory(experiment,release_sha,patch_sha,stop=stop);binding=release_binding(meta);validate_binding(binding)
    source_id=root_identity(original);dest_id=root_identity(experiment)
    if verify_tokenizer(original,pins,stop)!=verify_tokenizer(experiment,pins,stop):raise ValueError("Pinned tokenizer source/destination differ")
    source={};targets={}
    for name,spec in specs(pins).items():
        path,_=asset_path(original,name);source[name]=scan(path,spec,stop,pins=pins)
    source_snapshot={"root":str(original),"root_identity":source_id,"tokenizer_sha256":pins.base["tokenizer"],"assets":source}
    for name,spec in specs(pins).items():
        check_stop(stop);path,exists=asset_path(experiment,name,missing_ok=True)
        if not exists:targets[name]={"state":"absent","record":None};continue
        rec=scan(path,spec,stop,pins=pins,expected=source[name]["sha256"])
        if any(rec[k]!=source[name][k] for k in ("bytes","sha256","lines")) or rec["identity"][:2]==source[name]["identity"][:2]:raise ValueError(f"Existing destination asset is not an independent exact copy: {name}")
        targets[name]={"state":"identical","record":rec}
    current_dest={n:t["record"] for n,t in targets.items() if t["state"]=="identical"}
    receipt=verify_receipt(experiment,binding,pins=pins,source_snapshot=source_snapshot,destinations=current_dest,stop=stop)
    if receipt is not None and len(current_dest)!=7:raise ValueError("Existing asset receipt incomplete; preserve original and experiment")
    if root_identity(original)!=source_id or root_identity(experiment)!=dest_id:raise ValueError("Asset root changed during dry-run")
    # Detect earlier file changes during later large-file hashes. Copy will
    # recompute the full plan again before any write, even on exact identities.
    for name in source:
        check_stop(stop);src,_=asset_path(original,name);dst,exists=asset_path(experiment,name,missing_ok=True)
        if file_identity(src.lstat())!=source[name]["identity"]:raise ValueError(f"Original changed during dry-run: {name}")
        target=targets[name]
        if exists!=(target["state"]=="identical") or (exists and file_identity(dst.lstat())!=target["record"]["identity"]):raise ValueError(f"Destination changed during dry-run: {name}")
    check_stop(stop)
    core={"schema":PLAN_SCHEMA,"release":binding,"source_snapshot":source_snapshot,"source_snapshot_sha256":digest(source_snapshot),"destination_root":str(experiment),"destination_identity":dest_id,"targets":targets,"deadline":end}
    need=sum(source[n]["bytes"] for n,t in targets.items() if t["state"]=="absent")
    free=disk_free(experiment,disk_probe);reserve=RESERVE if need else (0 if receipt else 4*MIB)
    if free<need+reserve:raise ValueError(f"Insufficient destination free bytes for exact assets + conservative reserve ({free} < {need+reserve})")
    return {"schema":PLAN_SCHEMA,"state":"ALREADY_COMPLETE" if receipt else "READY_FOR_EXPLICIT_COPY","plan_sha256":digest(core),"plan":core,"checked_at":clock_value(now).isoformat(),"copy_bytes":need,"available_disk_bytes":free,"reserve_bytes":reserve,"receipt":receipt,"scope":SCOPE,"note":"Dry-run only; no file/dir creation, no launch. Explicit copy must supply the unchanged plan SHA and same deadline."}


def verify_roots(experiment,original,core):
    if root_identity(original)!=core["source_snapshot"]["root_identity"] or root_identity(experiment)!=core["destination_identity"]:
        raise ValueError("Asset original/experiment root changed")


@contextmanager
def _held_directory(path):
    """Retain ordinary parent during destination operations.

    POSIX uses no-follow directory FD and dir_fd create/link/unlink. Windows
    retains every ordinary ancestor via OPEN_REPARSE_POINT/BACKUP_SEMANTICS
    and read-only sharing (no write/delete sharing), as in verified PatchGuard.
    Busy/unsupported Windows layouts fail closed; actual Windows temp QA needed.
    """
    path=release.ordinary(path,directory=True);expected=root_identity(path)
    if os.name=="nt":
        import ctypes
        from ctypes import wintypes
        kernel=ctypes.WinDLL("kernel32",use_last_error=True)
        create=kernel.CreateFileW;create.argtypes=[wintypes.LPCWSTR,wintypes.DWORD,wintypes.DWORD,ctypes.c_void_p,wintypes.DWORD,wintypes.DWORD,wintypes.HANDLE];create.restype=wintypes.HANDLE
        close=kernel.CloseHandle;close.argtypes=[wintypes.HANDLE];close.restype=wintypes.BOOL
        attrs=kernel.GetFileInformationByHandleEx;attrs.argtypes=[wintypes.HANDLE,ctypes.c_int,ctypes.c_void_p,wintypes.DWORD];attrs.restype=wintypes.BOOL
        dtype=kernel.GetFileType;dtype.argtypes=[wintypes.HANDLE];dtype.restype=wintypes.DWORD
        class AttributeTag(ctypes.Structure):
            _fields_=[("FileAttributes",wintypes.DWORD),("ReparseTag",wintypes.DWORD)]
        handles=[]
        try:
            for ancestor in [*reversed(path.parents),path]:
                # 0x81 = FILE_LIST_DIRECTORY | FILE_READ_ATTRIBUTES.
                h=create(str(ancestor),0x81,1,None,3,0x00200000|0x02000000,None)
                if h==ctypes.c_void_p(-1).value or h is None:raise OSError(ctypes.get_last_error(),f"Cannot retain ordinary asset directory: {ancestor}")
                handles.append(h);tag=AttributeTag()
                if not attrs(h,9,ctypes.byref(tag),ctypes.sizeof(tag)):raise OSError(ctypes.get_last_error(),"Cannot inspect held asset directory")
                if dtype(h)!=1 or not tag.FileAttributes&0x10 or tag.FileAttributes&release.REPARSE:raise ValueError("Held asset directory is reparse or nonordinary")
            if root_identity(path)!=expected:raise ValueError("Destination parent changed while retaining ancestors")
            yield None,expected
        finally:
            for h in reversed(handles):close(h)
    else:
        if not hasattr(os,"O_NOFOLLOW") or not hasattr(os,"O_DIRECTORY"):raise OSError("Asset publication requires no-follow directory support")
        fd=os.open(path,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
        try:
            st=os.fstat(fd)
            if [st.st_dev,st.st_ino]!=expected or root_identity(path)!=expected:raise ValueError("Destination directory changed while opening")
            yield fd,expected
        finally:os.close(fd)


def _check_parent(parent,fd,expected):
    if root_identity(parent)!=expected:raise ValueError("Destination parent changed")
    if fd is not None:
        st=os.fstat(fd)
        if [st.st_dev,st.st_ino]!=expected:raise ValueError("Held destination directory identity differs")


def _stat_at(path,fd):return path.lstat() if fd is None else os.stat(path.name,dir_fd=fd,follow_symlinks=False)


def _prepare_parent(root,name):
    if name not in specs():raise ValueError("Nonallowlisted asset destination")
    parent=root
    for part in name.split("/")[:-1]:
        child=parent/part
        with _held_directory(parent) as (fd,key):
            _check_parent(parent,fd,key)
            try:_stat_at(child,fd)
            except FileNotFoundError:
                _check_parent(parent,fd,key)
                if fd is None:child.mkdir(exist_ok=False)
                else:os.mkdir(child.name,mode=0o700,dir_fd=fd)
            _check_parent(parent,fd,key);release.ordinary(child,directory=True)
        parent=child
    return parent/name.split("/")[-1]


def _temp_key(path,fd):
    st=_stat_at(path,fd)
    if not stat.S_ISREG(st.st_mode) or getattr(st,"st_file_attributes",0)&release.REPARSE:raise ValueError("Private transfer candidate changed type")
    return st.st_dev,st.st_ino


def _cleanup_private(path,key,fd):
    # Never remove a final or an unrelated changed private pathname.
    try:
        if _temp_key(path,fd)==key:
            if fd is None:path.unlink()
            else:os.unlink(path.name,dir_fd=fd)
    except FileNotFoundError:pass


def _publish(destination,writer,stop,*,precommit=lambda:None):
    """Private complete candidate then short exclusive same-volume link.

    No final replace/unlink. On unsupported link support fail closed; an
    interrupted transfer may retain a complete prior destination, never trust
    an unreceipted incomplete target. One IO syscall is not preemptible.
    """
    parent=destination.parent;check_stop(stop)
    with _held_directory(parent) as (parent_fd,parent_key):
        _check_parent(parent,parent_fd,parent_key)
        try:_stat_at(destination,parent_fd)
        except FileNotFoundError:pass
        else:raise FileExistsError(f"Destination already exists; preserve: {destination.name}")
        _check_parent(parent,parent_fd,parent_key);check_stop(stop)
        if parent_fd is None:
            fd,name=tempfile.mkstemp(prefix=".nexus-asset-",suffix=".pending",dir=parent);tmp=Path(name)
        else:
            tmp=parent/(".nexus-asset-"+uuid.uuid4().hex+".pending")
            fd=os.open(tmp.name,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,mode=0o600,dir_fd=parent_fd)
        st=os.fstat(fd);key=(st.st_dev,st.st_ino);linked=False
        try:
            with os.fdopen(fd,"wb") as f:
                # Refuse path changes BEFORE allowing any asset bytes into
                # the retained, exclusively created private candidate.
                _check_parent(parent,parent_fd,parent_key)
                if _temp_key(tmp,parent_fd)!=key or file_identity(os.fstat(f.fileno()))[:2]!=list(key):raise ValueError("Private candidate identity changed")
                result=writer(f);check_stop(stop);f.flush();os.fsync(f.fileno())
            _check_parent(parent,parent_fd,parent_key)
            if _temp_key(tmp,parent_fd)!=key or _stat_at(tmp,parent_fd).st_nlink!=1:raise ValueError("Private candidate identity changed")
            precommit();_check_parent(parent,parent_fd,parent_key);check_stop(stop)
            if parent_fd is None:os.link(tmp,destination)
            else:os.link(tmp.name,destination.name,src_dir_fd=parent_fd,dst_dir_fd=parent_fd,follow_symlinks=False)
            linked=True
            if _temp_key(destination,parent_fd)!=key:raise ValueError("Published destination identity differs")
        finally:_cleanup_private(tmp,key,parent_fd)
        if not linked:raise RuntimeError("Private transfer was not published")
        if parent_fd is not None:os.fsync(parent_fd)
        _check_parent(parent,parent_fd,parent_key);release.ordinary(destination,directory=False)
        if _temp_key(destination,parent_fd)!=key:raise ValueError("Published destination changed before verification")
        return result


def make_receipt(core,plan_sha,actual,completed):
    body={"schema":SCHEMA,"release":core["release"],"source_snapshot":core["source_snapshot"],"source_snapshot_sha256":core["source_snapshot_sha256"],"destination_root":core["destination_root"],"destination_identity":core["destination_identity"],"destinations":actual,"plan_sha256":plan_sha,"completed_at":completed.isoformat(),"scope":SCOPE}
    return {**body,"sha256":digest(body)}


def transfer(experiment,original,release_sha,patch_sha,deadline,expected_plan_sha,*,pins=p.PINS,now=None,disk_probe=shutil.disk_usage,stop_requested=lambda:False):
    """Explicit planned transfer; result never claims partial copy complete."""
    if not release.sha(expected_plan_sha):raise ValueError("Explicit copy needs independent exact dry-run plan SHA")
    initial=plan(experiment,original,release_sha,patch_sha,deadline,pins=pins,now=now,disk_probe=disk_probe,stop_requested=stop_requested)
    if initial["plan_sha256"]!=expected_plan_sha:raise ValueError("Current dry-run plan changed; no copy performed")
    if initial["state"]=="ALREADY_COMPLETE":return {**initial,"scope":SCOPE,"note":"Existing exact receipt and all seven assets verified. No writes."}
    core=initial["plan"];experiment,original=roots(experiment,original);_,stop=guard(experiment,deadline,now,stop_requested);published=[];remaining=initial["copy_bytes"]
    try:
        for name,spec in specs(pins).items():
            verify_roots(experiment,original,core);check_stop(stop)
            if core["targets"][name]["state"]=="identical":continue
            source=core["source_snapshot"]["assets"][name]
            if disk_free(experiment,disk_probe)<remaining+RESERVE:raise OSError("Destination disk reserve changed before copy")
            src,_=asset_path(original,name);dst,exists=asset_path(experiment,name,missing_ok=True)
            if exists:raise FileExistsError(f"Destination appeared after dry-run: {name}")
            dst=_prepare_parent(experiment,name)
            def writer(f):return scan(src,spec,stop,pins=pins,expected=source["sha256"],identity=source["identity"],sink=f)
            def precommit():
                verify_roots(experiment,original,core)
                checked,_=asset_path(original,name)
                if file_identity(checked.lstat())!=source["identity"]:raise ValueError(f"Original changed before publication: {name}")
            if _publish(dst,writer,stop,precommit=precommit)!=source:raise ValueError("Source copy evidence changed")
            published.append(name);remaining-=source["bytes"]
        actual={}
        for name,spec in specs(pins).items():
            verify_roots(experiment,original,core);check_stop(stop);source=core["source_snapshot"]["assets"][name]
            src,_=asset_path(original,name)
            if file_identity(src.lstat())!=source["identity"]:raise ValueError(f"Original asset changed after planning: {name}")
            target,_=asset_path(experiment,name)
            expected_identity=core["targets"][name]["record"]["identity"] if core["targets"][name]["state"]=="identical" else None
            record=scan(target,spec,stop,pins=pins,expected=source["sha256"],identity=expected_identity)
            if any(record[k]!=source[k] for k in ("sha256","bytes","lines")) or record["identity"][:2]==source["identity"][:2]:raise ValueError(f"Destination not independent exact planned bytes: {name}")
            actual[name]=record
        # All seven verified and full installed source release still exact.
        meta=release.verify_directory(experiment,release_sha,patch_sha,stop=stop)
        if release_binding(meta)!=core["release"]:raise ValueError("Release changed during transfer")
        verify_roots(experiment,original,core);check_stop(stop)
        receipt=make_receipt(core,expected_plan_sha,actual,clock_value(now));raw=(json.dumps(receipt,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode("utf-8")
        if len(raw)>RECEIPT_LIMIT:raise ValueError("Asset transfer receipt size cap")
        path,exists=asset_path(experiment,RECEIPT,missing_ok=True)
        if exists:raise FileExistsError("Asset transfer receipt appeared; preserve it")
        def writer_receipt(f):
            if f.write(raw)!=len(raw):raise OSError("Short receipt write")
            return len(raw)
        def precommit_receipt():
            verify_roots(experiment,original,core)
            for name in actual:
                src,_=asset_path(original,name);dst,_=asset_path(experiment,name)
                if file_identity(src.lstat())!=core["source_snapshot"]["assets"][name]["identity"] or file_identity(dst.lstat())!=actual[name]["identity"]:raise ValueError("Source/destination changed immediately before receipt")
        _publish(path,writer_receipt,stop,precommit=precommit_receipt)
        # Short complete commit may finish just after reserve. Report exact
        # completed receipt rather than hiding a successful publication.
        verified=verify_receipt(experiment,core["release"],pins=pins,source_snapshot=core["source_snapshot"],destinations=actual)
        return {"schema":SCHEMA,"state":"ASSETS_VERIFIED_AND_RECEIPTED","plan_sha256":expected_plan_sha,"published":published,"already_identical":[n for n,t in core["targets"].items() if t["state"]=="identical"],"receipt":verified,"scope":SCOPE,"note":"Read-only doctor and actual functional GPU smoke still required; no training was launched."}
    except (OSError,ValueError,TypeError,KeyError,RuntimeError) as exc:
        return {"schema":SCHEMA,"state":"CANCELLED_OR_BLOCKED_PARTIAL_PRESERVED","plan_sha256":expected_plan_sha,"published":published,"reason":str(exc),"receipt":None,"scope":SCOPE,"note":"Never overwrite/delete any final target or foreign file. A file may have appeared during a failed publication; preserve it. Rerun read-only plan; only already identical verified files can be reused. No training was launched."}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-root",type=Path,required=True,help="Distinct existing verified original sibling project")
    parser.add_argument("--release-manifest-sha",required=True)
    parser.add_argument("--manifest-sha",required=True)
    parser.add_argument("--deadline",required=True,help="Timezone-aware; within authorized Dec24 08:40–14:45 MSK, 2min reserve")
    parser.add_argument("--copy",action="store_true",help="EXPLICIT copy only the exact seven pinned assets, never overwrite")
    parser.add_argument("--plan-sha",help="Exact current read-only plan SHA, required with --copy")
    a=parser.parse_args()
    if not sys.flags.dont_write_bytecode:parser.error("Use -B under verified experimental cwd")
    if a.copy!=(a.plan_sha is not None):parser.error("--copy and --plan-sha must be supplied together; default read-only")
    if Path.cwd().resolve()!=p.ROOT:parser.error("Run from the verified experimental root")
    try:
        out=transfer(p.ROOT,a.original_root,a.release_manifest_sha,a.manifest_sha,a.deadline,a.plan_sha) if a.copy else plan(p.ROOT,a.original_root,a.release_manifest_sha,a.manifest_sha,a.deadline)
    except (OSError,ValueError,TypeError,KeyError,RuntimeError) as exc:out={"schema":SCHEMA,"state":"BLOCKED","reason":str(exc),"scope":SCOPE,"note":"No launch. Preserve original and existing targets."}
    print(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False))
    raise SystemExit(0 if out["state"] in ("READY_FOR_EXPLICIT_COPY","ALREADY_COMPLETE","ASSETS_VERIFIED_AND_RECEIPTED") else 2)


if __name__=="__main__":main()

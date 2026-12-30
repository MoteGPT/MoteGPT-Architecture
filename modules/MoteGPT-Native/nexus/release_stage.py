"""Standalone standard-library verifier/stager for a pinned source-only release.

Run a separately SHA-verified copy of this script, NOT code from an unchecked
ZIP. Default verification only. Explicit --stage requires an absent sibling
root and uses exclusive creation, no overwrite/delete/install or archive
extractall. A failed/interrupted stage stays incomplete for inspection; the
release manifest is written last and the doctor rechecks every expected byte.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import struct
import zipfile

ORIGINAL_ZIP_SHA="0136a0f41a3c203104f943b015895ff1189344b105851513dff7b03e45f2503e"
ORIGINAL_MANIFEST_SHA="4bc03cd7f2756e62e311049b35b2ea08c21d892b351f1a0132ecbb7396935806"
ORIGINAL_MANIFEST="TRANSFER_CODE_MANIFEST.json"
PATCH_MANIFEST="NEXUS_PATCH_MANIFEST.json"
RELEASE_MANIFEST="RELEASE_SOURCE_MANIFEST.json"
SCHEMA="nexus-source-release-v1"
MIB=1024**2
MAX_ARCHIVE=8*MIB
MAX_FILE=4*MIB
MAX_MANIFEST=512*1024
MAX_TOTAL=32*MIB
MAX_MEMBERS=512
EXTENSIONS={".py",".md",".yaml",".cmd",".ps1",".lock",".json"}
PREFIXES=("nexus/","nexus_state/")
REPARSE=0x400


def digest(raw):return hashlib.sha256(raw).hexdigest()


def sha(value):return type(value) is str and re.fullmatch(r"[a-f0-9]{64}",value) is not None


def unique_object(items):
    out={}
    for key,value in items:
        if key in out:raise ValueError("Duplicate JSON key")
        out[key]=value
    return out


def json_object(raw):
    if not 0<len(raw)<=MAX_MANIFEST:raise ValueError("Invalid manifest byte length")
    try:out=json.loads(raw,object_pairs_hook=unique_object,parse_constant=lambda x:(_ for _ in ()).throw(ValueError("Invalid JSON constant")))
    except (RecursionError,UnicodeError) as exc:raise ValueError("Invalid manifest encoding/structure") from exc
    if type(out) is not dict:raise ValueError("Expected manifest object")
    return out


def safe_name(name):
    if type(name) is not str or len(name)>240 or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*(?:/[A-Za-z0-9_][A-Za-z0-9_.-]*)*",name):
        raise ValueError("Unsafe source member path")
    parts=name.split("/")
    if any(p.endswith(".") or p.split(".",1)[0].upper() in {"CON","PRN","AUX","NUL",*(f"COM{i}" for i in range(1,10)),*(f"LPT{i}" for i in range(1,10))} for p in parts):
        raise ValueError("Reserved Windows source path component")
    if PurePosixPath(name).suffix not in EXTENSIONS:
        raise ValueError("Unexpected source member extension")
    if any(p.casefold() in {".win","runs","continuation_data","datasets","data","__pycache__","secrets",".env"} for p in parts[:-1]):
        raise ValueError("Non-source member directory")
    return name


def names_check(names):
    seen=set()
    for name in names:
        safe_name(name)
        key=name.casefold()
        if key in seen:raise ValueError("Duplicate/case-colliding source member")
        seen.add(key)
    # Windows path aliases: ancestor file, or same folder with different case.
    folders={}
    for name in names:
        parts=name.split("/")
        for i in range(1,len(parts)):
            folder="/".join(parts[:i]);key=folder.casefold()
            if key in seen or (key in folders and folders[key]!=folder):raise ValueError("Colliding source member ancestor")
            folders[key]=folder


def read_ordinary(path,limit,*,allow_empty=False):
    p=ordinary(path,directory=False);st=p.stat()
    if not (0 if allow_empty else 1)<=st.st_size<=limit:raise ValueError(f"Invalid byte size: {p.name}")
    with p.open("rb") as f:
        opened=os.fstat(f.fileno())
        keys=lambda x:(x.st_dev,x.st_ino,x.st_size,x.st_mtime_ns,x.st_ctime_ns)
        if keys(opened)!=keys(st):raise ValueError(f"File changed before read: {p.name}")
        raw=f.read(limit+1)
        if len(raw)!=st.st_size or keys(os.fstat(f.fileno()))!=keys(opened):raise ValueError(f"File changed during read: {p.name}")
    ordinary(p,directory=False)
    if keys(p.stat())!=keys(st):raise ValueError(f"File path changed during read: {p.name}")
    return raw


def ordinary(path,*,directory):
    p=Path(path)
    if not p.is_absolute() or p.resolve()!=p or any(x in (".","..") for x in p.parts):raise ValueError("Require absolute canonical nonlinked path")
    for child in [*reversed(p.parents),p]:
        st=child.lstat();want_dir=directory or child!=p
        if stat.S_ISLNK(st.st_mode) or getattr(st,"st_file_attributes",0)&REPARSE or (want_dir and not stat.S_ISDIR(st.st_mode)) or (not want_dir and (not stat.S_ISREG(st.st_mode) or st.st_nlink!=1)):
            raise ValueError(f"Linked/reparse or wrong path type: {child}")
    return p


def verify_manifests(original_raw,patch_raw,release_raw,expected_release,expected_patch):
    """Independent original baseline pin + trusted exact release/patch bytes."""
    if not sha(expected_release) or not sha(expected_patch):raise ValueError("Independent release/patch manifest SHA-256 required")
    if digest(original_raw)!=ORIGINAL_MANIFEST_SHA or digest(release_raw)!=expected_release or digest(patch_raw)!=expected_patch:
        raise ValueError("Independently pinned manifest SHA-256 mismatch")
    orig=json_object(original_raw);patch=json_object(patch_raw);release=json_object(release_raw)
    names_check(orig)
    if len(orig)!=285 or any(not sha(x) for x in orig.values()) or set(orig)&{ORIGINAL_MANIFEST,PATCH_MANIFEST,RELEASE_MANIFEST}:
        raise ValueError("Unexpected original source inventory")
    original_nexus={n for n in orig if n.startswith(PREFIXES)}
    stable={n:s for n,s in orig.items() if not n.startswith(PREFIXES)}
    if len(original_nexus)!=15 or len(stable)!=270:raise ValueError("Unexpected original source scope")
    if (patch.get("schema")!="nexus-patch-v1" or patch.get("source_archive_sha256")!=ORIGINAL_ZIP_SHA or patch.get("allowed_patch_prefixes")!=list(PREFIXES) or type(patch.get("revision")) is not str or not re.fullmatch(r"N[0-9]+(?:\.[0-9]+)?",patch["revision"])):
        raise ValueError("Unexpected patch source baseline/profile")
    files=patch.get("files")
    if type(files) is not dict or not 15<=len(files)<=128 or not original_nexus<=set(files):raise ValueError("Incomplete patch scope")
    names_check(files)
    for name,item in files.items():
        if not re.fullmatch(r"(?:nexus|nexus_state)/[A-Za-z0-9_][A-Za-z0-9_.-]*\.(?:py|md)",name) or type(item) is not dict or set(item)!={"before","after"} or item["before"]!=orig.get(name) or not sha(item["after"]):
            raise ValueError("Patch source path/before/after mismatch")
    expected={**stable,**{n:i["after"] for n,i in files.items()},ORIGINAL_MANIFEST:ORIGINAL_MANIFEST_SHA,PATCH_MANIFEST:expected_patch}
    names_check([*expected,RELEASE_MANIFEST])
    if (set(release)!={"schema","revision","original_archive_sha256","original_manifest_sha256","patch_archive_sha256","patch_manifest_sha256","stable_source_files","patched_source_files","files"} or release["schema"]!=SCHEMA or release["revision"]!=patch["revision"] or release["original_archive_sha256"]!=ORIGINAL_ZIP_SHA or release["original_manifest_sha256"]!=ORIGINAL_MANIFEST_SHA or release["patch_manifest_sha256"]!=expected_patch or not sha(release["patch_archive_sha256"]) or type(release["stable_source_files"]) is not int or release["stable_source_files"]!=len(stable) or type(release["patched_source_files"]) is not int or release["patched_source_files"]!=len(files) or release["files"]!=expected):
        raise ValueError("Combined manifest inventory differs from exact original + approved patch")
    return release


def archive_bytes(path,expected_zip,expected_release,expected_patch):
    """Verify entire bounded archive and every decompressed member before stage."""
    if not all(sha(s) for s in (expected_zip,expected_release,expected_patch)):raise ValueError("Three independent SHA-256 values required")
    raw=read_ordinary(Path(path),MAX_ARCHIVE)
    if digest(raw)!=expected_zip:raise ValueError("Combined source ZIP SHA-256 mismatch")
    if len(raw)<22:raise ValueError("Truncated source archive")
    magic,disk,cd_disk,on_disk,count,cd_size,cd_offset,comment=struct.unpack("<4s4H2LH",raw[-22:])
    if magic!=b"PK\x05\x06" or disk or cd_disk or on_disk!=count or not 1<=count<=MAX_MEMBERS or comment or cd_offset+cd_size!=len(raw)-22 or cd_size>512*1024:
        raise ValueError("Unexpected ZIP geometry (no spanning/ZIP64/comment)")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        infos=z.infolist()
        if len(infos)!=count:raise ValueError("ZIP central directory count differs")
        names=[i.filename for i in infos];names_check(names)
        if not {ORIGINAL_MANIFEST,PATCH_MANIFEST,RELEASE_MANIFEST}<=set(names):raise ValueError("Required source manifests absent")
        if sum(i.file_size for i in infos)>MAX_TOTAL:raise ValueError("Combined source total byte cap exceeded")
        for i in infos:
            mode=(i.external_attr>>16)&0xffff
            if i.orig_filename!=i.filename or i.is_dir() or stat.S_IFMT(mode) not in (0,stat.S_IFREG) or i.external_attr&0x10 or i.flag_bits&1 or i.compress_type not in (zipfile.ZIP_STORED,zipfile.ZIP_DEFLATED) or not (1 if i.filename in (ORIGINAL_MANIFEST,PATCH_MANIFEST,RELEASE_MANIFEST) else 0)<=i.file_size<=(MAX_MANIFEST if i.filename in (ORIGINAL_MANIFEST,PATCH_MANIFEST,RELEASE_MANIFEST) else MAX_FILE):
                raise ValueError("Unexpected source ZIP member type/size/compression")
        def member(name):
            info=z.getinfo(name)
            with z.open(info) as f:raw=f.read(info.file_size+1)
            if len(raw)!=info.file_size:raise ValueError("Source ZIP member size changed")
            return raw
        original=member(ORIGINAL_MANIFEST);patch=member(PATCH_MANIFEST);release=member(RELEASE_MANIFEST)
        meta=verify_manifests(original,patch,release,expected_release,expected_patch)
        if set(names)!=set(meta["files"])|{RELEASE_MANIFEST}:raise ValueError("Unexpected/missing source ZIP member")
        payload={ORIGINAL_MANIFEST:original,PATCH_MANIFEST:patch,RELEASE_MANIFEST:release}
        for name,expected in meta["files"].items():
            data=payload[name] if name in payload else member(name)
            if digest(data)!=expected:raise ValueError(f"Source member SHA mismatch: {name}")
            payload[name]=data
    return meta,payload


def exact_tree(root,names):
    expected={}
    for name in names:
        parts=name.split("/")
        for i in range(len(parts)):
            parent="/".join(parts[:i]);expected.setdefault(parent,set()).add(parts[i])
    for parent,children in expected.items():
        directory=ordinary(root.joinpath(*parent.split("/")) if parent else root,directory=True)
        seen=set()
        with os.scandir(directory) as entries:
            for entry in entries:
                if entry.name not in children:
                    raise ValueError(f"Source-only directory contains unlisted entry: {parent+'/'+entry.name if parent else entry.name}")
                seen.add(entry.name)
        if seen!=children:raise ValueError(f"Source-only directory missing listed entries: {parent or '.'}")
    # Bytes/path types checked separately. No recursion into unexpected data.


def verify_directory(root,expected_release,expected_patch,*,source_only=False,stop=lambda:False):
    root=ordinary(root,directory=True)
    if stop():raise TimeoutError("Release verification deadline reached")
    original=read_ordinary(root/ORIGINAL_MANIFEST,MAX_MANIFEST)
    patch=read_ordinary(root/PATCH_MANIFEST,MAX_MANIFEST)
    release=read_ordinary(root/RELEASE_MANIFEST,MAX_MANIFEST)
    meta=verify_manifests(original,patch,release,expected_release,expected_patch)
    names=set(meta["files"])|{RELEASE_MANIFEST}
    if source_only:exact_tree(root,names)
    all_bytes=0
    for name,expected in meta["files"].items():
        if stop():raise TimeoutError("Release verification deadline reached")
        raw=read_ordinary(root.joinpath(*name.split("/")),MAX_FILE,allow_empty=expected==digest(b""))
        all_bytes+=len(raw)
        if all_bytes>MAX_TOTAL or digest(raw)!=expected:raise ValueError(f"Installed source SHA mismatch: {name}")
    if stop():raise TimeoutError("Release verification deadline reached")
    if read_ordinary(root/RELEASE_MANIFEST,MAX_MANIFEST)!=release:raise ValueError("Release manifest changed during verification")
    if source_only:exact_tree(root,names)
    return {"revision":meta["revision"],"stable_source_files":meta["stable_source_files"],"patched_source_files":meta["patched_source_files"],"verified_members":len(names),"source_bytes_excluding_release_manifest":all_bytes,
            "release_manifest_sha256":expected_release,"patch_manifest_sha256":expected_patch,"patch_archive_sha256":meta["patch_archive_sha256"],"exact_source_only_tree":source_only}


def stage(target,payload,expected_release,expected_patch,*,original_root):
    # Direct callers cannot bypass the full manifest/path/byte contract.
    if type(payload) is not dict or not 1<=len(payload)<=MAX_MEMBERS:raise ValueError("Invalid source payload")
    names_check(payload)
    if not {ORIGINAL_MANIFEST,PATCH_MANIFEST,RELEASE_MANIFEST}<=set(payload) or any(type(raw) is not bytes or not 0<=len(raw)<=MAX_FILE for raw in payload.values()) or sum(map(len,payload.values()))>MAX_TOTAL:
        raise ValueError("Invalid source payload byte bounds")
    meta=verify_manifests(payload[ORIGINAL_MANIFEST],payload[PATCH_MANIFEST],payload[RELEASE_MANIFEST],expected_release,expected_patch)
    if set(payload)!=set(meta["files"])|{RELEASE_MANIFEST} or any(digest(payload[n])!=h for n,h in meta["files"].items()):
        raise ValueError("Source payload differs from independently verified inventory")
    target=Path(target)
    if not target.is_absolute() or target.resolve()!=target or target.exists() or target.is_symlink():raise ValueError("Stage requires a new absent absolute project directory")
    original=ordinary(original_root,directory=True)
    ordinary(target.parent,directory=True)
    if target.parent!=original.parent or target.name.casefold()==original.name.casefold():
        raise ValueError("Target must be a distinctly named new sibling of the explicit original project")
    # Exclusive directory creation. Never replace/remove an existing tree.
    target.mkdir(mode=0o700,exist_ok=False)
    def publish(name,raw):
        parts=name.split("/");parent=target
        for component in parts[:-1]:
            child=parent/component
            ordinary(parent,directory=True)
            if not child.exists() and not child.is_symlink():child.mkdir(exist_ok=False)
            ordinary(child,directory=True);parent=child
        p=parent/parts[-1]
        ordinary(parent,directory=True)
        with p.open("xb") as f:
            f.write(raw);f.flush();os.fsync(f.fileno())
    for name,raw in sorted(payload.items()):
        if name!=RELEASE_MANIFEST:publish(name,raw)
    # Manifest-last publication: incomplete/interrupted stage cannot pass doctor.
    publish(RELEASE_MANIFEST,payload[RELEASE_MANIFEST])
    return verify_directory(target,expected_release,expected_patch,source_only=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,required=True)
    parser.add_argument("--archive-sha",required=True)
    parser.add_argument("--release-manifest-sha",required=True)
    parser.add_argument("--patch-manifest-sha",required=True)
    parser.add_argument("--stage",type=Path,help="Explicit entirely new local source-only sibling project directory (never existing)")
    parser.add_argument("--original-root",type=Path,help="Explicit existing original project root; required only with --stage")
    args=parser.parse_args()
    try:
        if (args.stage is None)!=(args.original_root is None):raise ValueError("--stage and --original-root must be supplied together")
        meta,payload=archive_bytes(args.archive,args.archive_sha,args.release_manifest_sha,args.patch_manifest_sha)
        out={"state":"ARCHIVE_VERIFIED_ONLY","revision":meta["revision"],"archive_sha256":args.archive_sha,"release_manifest_sha256":args.release_manifest_sha,"patch_manifest_sha256":args.patch_manifest_sha,"members":len(payload),"stable_source_files":meta["stable_source_files"],"patched_source_files":meta["patched_source_files"],"stage":None,"scope":"Source only; no weights, datasets, venv, install, training, or original changes"}
        if args.stage is not None:
            out["verification"]=stage(args.stage,payload,args.release_manifest_sha,args.patch_manifest_sha,original_root=args.original_root)
            out.update(state="SOURCE_ONLY_STAGE_VERIFIED",stage=str(args.stage))
        print(json.dumps(out,ensure_ascii=False,indent=2))
    except (OSError,ValueError,TypeError,KeyError,zipfile.BadZipFile,RuntimeError) as exc:parser.error(str(exc))


if __name__=="__main__":main()

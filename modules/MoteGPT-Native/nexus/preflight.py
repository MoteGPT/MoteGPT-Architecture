"""Read-only morning readiness, not training, a benchmark, or an installer.

Checks actual source/manifest bytes, the installed experimental source patch,
available local resources and checkpoint receipts. Only prints proposed
commands. Production training still needs its separate real functional smoke.
"""
import argparse
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
import hashlib
import importlib.metadata
import json
import math
import os
import platform
from pathlib import Path
import re
import shutil
import stat
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
MIB=1024**2
MSK=timezone(timedelta(hours=3))
WINDOW_START=datetime(2026,12,24,8,40,tzinfo=MSK)
WINDOW_STOP=datetime(2026,12,24,14,45,tzinfo=MSK)
SOURCE_ARCHIVE_SHA="0136a0f41a3c203104f943b015895ff1189344b105851513dff7b03e45f2503e"
SEGMENTS="prefix2048-1024-256-v2"
ARCH="nexus-transition-refiner-v1"
NF4_FORMAT="nexus-nf4-g64-v1"
PORTABLE_NAME="MoteGPT-Nexus-Portable-NF4-20261223.zip"
PORTABLE_ENTRIES={"nexus/quantized/pilot20-nf4-g64.pt","nexus/quantized/pilot20-nf4-g64.json",
                  "nexus/portable/pilot20-residual.pt","nexus/portable/manifest.json"}
TRAIN_FILE="continuation_data/v2-sft/train.jsonl"
TRAIN_MANIFEST="continuation_data/v2-sft/manifest.json"
TOKENIZER_FILE="v2/tokenizer.json"
ORIGINALS=(("base","runs/expand100/chat100.pt",550),("delta","v2/selected.pt",550),
           ("night","runs/motegpt_sft/dec18_v2_night/resume-1.pt",1600),("pilot20","runs/p20/final.pt",550))
NIGHT_RECEIPT="runs/motegpt_sft/dec18_v2_night/resume.json"
NF4_STATE="nexus/quantized/pilot20-nf4-g64.pt"
NF4_RECEIPT="nexus/quantized/pilot20-nf4-g64.json"
STAGES={"head-256":("head",256),"head-512":("head",512),"head-1024":("head",1024),
        "head-3072":("head",3072),"lora-512":("lora",512),"qlora-512":("qlora",512)}
RECIPES={"grounded-budget-v2":"grounded-v2","grounded-budget-v3":"grounded-v3",
         "grounded-budget-v4-state-v1":"grounded-v4"}
STABLE_CODE_PINS={
    "checkpoint_contract.py": "49528f0b03a5c1b3cf8ac084e9ce56642b2d7265cbd26b4a10094e603066a5e9",
    "model.py": "cc7e85067a8101a28d683b9f9c6f629aa6d4418b695b11b05fa9b855d86553cb",
    "kernels100.py": "68f84410c98ce4723d0ecf940b5c1317e5dce0ce846df25dfa967cb72048ec34",
    "v2/architecture.py": "3c5a793fb427a50169361402906a11b3bea378ced727dbba21d78dd4226b1597",
    "v2/data_contract.py": "8b83c76395882ae819e4d95a7b877d8b565af7b00f179fefc9418d89c0be4ce0",
    "v2/tokenizer_v2.py": "a8c2191e8596a3b5abb6d8840818b2881589a9dca194860683790729b51c19c6",
    "v2/incremental.py": "9bdb42ed39e44998d06696e143544e620cdb9cad4f734c8cd2bf8b798efad2a2",
    "v25/architecture.py": "444e8e402b81f2c8fec3bd2ea23242aa0ae2989364ef999846d8cbcfdd1457cb",
    "v25/__init__.py": "25a100f7297aa5657904bb4f58e91af9f6fd6ab89d1e0a69947cfe9f527adc23",
    "MoteGPT-Nexus.cmd": "0144e642b69be5b716fc015881b4f0f1c34a9c31b9c142c0ed84c91c2386c9c4",
    "MoteGPT-Nexus-Train.cmd": "f8aa37498afa47bef313d251198a52c28747515e57a38d9bd16a9ab2de8f712f",
    "requirements-win.lock": "75bc648cba5546a9e42ed8985cd8d44cd5a0da6a7d5cdef882162428aeea0bf3"
}
AUX_FLAGS={"retrieval_supervision":("--retrieval-aux",.2),
           "teacher_retention":("--teacher-kl",.1),
           "answerability_supervision":("--status-aux",.1),
           "counterfactual_supervision":("--counterfactual-aux",.1),
           "depth_consistency":("--depth-kl",.1)}


# Next N25: missing training_backend is exactly historical dense. The striped
# profile is deliberately separate; no implicit fallback or mutable tile on resume.
DENSE_BACKEND="dense-n24"
STRIPE_BACKEND="stripe-target-kl-cpu-v1"
BANK_BACKEND="banktiles-cpu-fp32-v1"
BANK_AMBIGUITY=("reject","dense-fallback")
TRAIN_BACKENDS=(DENSE_BACKEND,STRIPE_BACKEND,BANK_BACKEND)
STRIPE_ORIGIN="ed2e42ee0e6d0facc0fccca68d54b902ed1684b5717ee120dba48e68d1a19898"
STRIPE_SOURCE_PINS={
    "nexus/stripe_ce.py":"448615d29fbe1b37398c15b2e4e681c2ca73d625ecae8b8cf0b849c33485d53b",
    "nexus/head.py":"55b3c999c50304f9856386b827a2722f0425ab118b345448463c278cedff3402",
    "nexus/engine.py":"56f2dc74617ac5592745e3c029e92d450fde9254bdd8b6bef3436bb09e30c7f8",
    "nexus/base.py":"0886e5da32a87988d7ca5f1e7fcb70a7180f928adfcdc0972b8b97c3d4ea62b1",
    "nexus/encoder.py":"c4d95f9f20a53d02d2bdf37cef7183b0f941a289cd09ddfddefa6c6dd3b7448a",
    "nexus/chunks.py":"1dcb36621d987fe95061df7461e0578d852772a532b7df0de02d7187326ef836",
    "nexus/peft.py":"7b23b395c40131706124362bbd55154f05958f6ec025fb9b663f6665b50b4f14",
    "nexus/nf4.py":"9691268e502db834b43043a20a6c701c9c016b1a7c330b5b57681a6cb69179e1",
    "nexus/tied_w8.py":"3ab09eaee8692c1cc4c2b49e91a7af1cd2b4e70d7b64f675a589aa7dcd99f13f",
    "nexus/portable.py":"38ba70f0e251bed015098fc655e9d62825dd7113eb60eaeffa50ab35c6600401",
    "v2/architecture.py":"3c5a793fb427a50169361402906a11b3bea378ced727dbba21d78dd4226b1597",
    "model.py":"cc7e85067a8101a28d683b9f9c6f629aa6d4418b695b11b05fa9b855d86553cb",
    "kernels100.py":"68f84410c98ce4723d0ecf940b5c1317e5dce0ce846df25dfa967cb72048ec34",
}
STRIPE_AUX=("retrieval_supervision","teacher_retention","answerability_supervision",
            "counterfactual_supervision","depth_consistency")
BANK_ORIGIN="f0a1ab7cdea844086a16d3ec64cb1d0f805aa18ff0ce6e0d176c6ef22df36e2c"
BANK_SOURCE_PINS={k:v for k,v in STRIPE_SOURCE_PINS.items() if k!="nexus/stripe_ce.py"}
BANK_SOURCE_PINS["nexus/bank_tiles.py"]="9e7eec75b44562d545585e0406a53de88a92172e61a38dc7e3bbc2949f0f5d5a"


class SingleBackend(argparse.Action):
    # Repeated flags (including conflicting Stripe/Bank) must never select
    # last-wins silently. One explicit backend is a checkpoint contract.
    def __call__(self,parser,namespace,values,option_string=None):
        if getattr(namespace,self.dest,None) is not None:
            parser.error("--train-backend may be specified once; combined backends are unsupported")
        setattr(namespace,self.dest,values)


def bank_ambiguity_option(value):
    value="reject" if value is None else value
    if value not in BANK_AMBIGUITY:raise ValueError("Invalid BankTiles ambiguity policy")
    return value


def training_backend_options(name,tile,device,precision,*,aux=False,prepare=False,bank_tile=None,bank_ambiguity=None):
    name=DENSE_BACKEND if name is None else name
    if name not in TRAIN_BACKENDS:raise ValueError("Unknown training backend")
    if name!=BANK_BACKEND and (bank_tile is not None or bank_ambiguity is not None):
        raise ValueError("--bank-tile/--bank-ambiguity require explicit BankTiles; combined backends unsupported")
    if name!=STRIPE_BACKEND and tile is not None:
        raise ValueError("--stripe-tile requires explicit StripeCE backend; combined backends unsupported")
    if name==DENSE_BACKEND:return None
    if device!="cpu" or precision not in ("auto","fp32") or aux or prepare:
        raise ValueError(f"{'StripeCE' if name==STRIPE_BACKEND else 'BankTiles'} v1 requires CPU FP32 training with all five optional objectives off (not standalone NF4 preparation)")
    if name==BANK_BACKEND:
        bank_ambiguity_option(bank_ambiguity)
        t=512 if bank_tile is None else bank_tile
        if type(t) is not int or not 1<=t<=4096:raise ValueError("BankTiles tile must be an integer 1..4096")
        return t
    t=512 if tile is None else tile
    if type(t) is not int or not 1<=t<=4096:raise ValueError("StripeCE tile must be an integer 1..4096")
    return t


def stripe_profile(tile,torch_version,threads):
    training_backend_options(STRIPE_BACKEND,tile,"cpu","fp32")
    if (type(torch_version) is not str or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.+_-]{0,127}",torch_version) is None
        or type(threads) is not int or not 1<=threads<=8):
        raise ValueError("Invalid StripeCE Torch/threads provenance")
    if tile is None:raise ValueError("Missing explicit StripeCE tile")
    return {"name":STRIPE_BACKEND,"tile":tile,"device":"cpu","dtype":"fp32","matmul_precision":"highest",
            "torch":torch_version,"threads":threads,"n24_source_release_sha256":STRIPE_ORIGIN,
            "implementation_sha256":STRIPE_SOURCE_PINS["nexus/stripe_ce.py"],
            "source_dependencies_sha256":hashlib.sha256(json.dumps(STRIPE_SOURCE_PINS,sort_keys=True,separators=(",",":")).encode("ascii")).hexdigest()}


def bank_runtime_identity(torch_module):
    # No Torch import at manifest/receipt parsing: caller already verified
    # installed code, or is the actual training process.
    return {"platform":sys.platform,"machine":platform.machine(),
            "cpu_capability":torch_module.backends.cpu.get_cpu_capability(),
            "mkldnn_enabled":bool(torch_module.backends.mkldnn.enabled),
            "mkldnn_available":bool(torch_module.backends.mkldnn.is_available()),
            "deterministic":bool(torch_module.are_deterministic_algorithms_enabled()),
            "interop_threads":torch_module.get_num_interop_threads(),
            "torch_build_sha256":hashlib.sha256(torch_module.__config__.show().encode("utf-8")).hexdigest()}


def bank_runtime_contract(runtime):
    if (type(runtime) is not dict or set(runtime)!={"platform","machine","cpu_capability","mkldnn_enabled","mkldnn_available","deterministic","interop_threads","torch_build_sha256"}
        or any(type(runtime[k]) is not str or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 ._+-]{0,79}",runtime[k]) is None for k in ("platform","machine","cpu_capability"))
        or any(type(runtime[k]) is not bool for k in ("mkldnn_enabled","mkldnn_available","deterministic"))
        or type(runtime["interop_threads"]) is not int or not 1<=runtime["interop_threads"]<=4096 or not _sha(runtime["torch_build_sha256"])):
        raise ValueError("Invalid BankTiles CPU runtime/build identity")
    return dict(runtime)


def bank_profile(tile,ambiguity,torch_version,threads,runtime):
    training_backend_options(BANK_BACKEND,None,"cpu","fp32",bank_tile=tile,bank_ambiguity=ambiguity)
    if (type(torch_version) is not str or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.+_-]{0,127}",torch_version) is None
        or type(threads) is not int or not 1<=threads<=8 or tile is None or ambiguity is None):
        raise ValueError("Invalid BankTiles tile/ambiguity/Torch/threads provenance")
    return {"name":BANK_BACKEND,"tile":tile,"ambiguity":ambiguity,"guard_profile":"peak-gap-and-visible-dot-domain-v1","score_error_budget":0.002,"device":"cpu","dtype":"fp32","matmul_precision":"highest",
            "torch":torch_version,"threads":threads,"cpu_runtime":bank_runtime_contract(runtime),"n26_source_release_sha256":BANK_ORIGIN,
            "implementation_sha256":BANK_SOURCE_PINS["nexus/bank_tiles.py"],
            "source_dependencies_sha256":hashlib.sha256(json.dumps(BANK_SOURCE_PINS,sort_keys=True,separators=(",",":")).encode("ascii")).hexdigest()}


def training_backend_contract(training):
    """Pure structural receipt check; absence is the only legacy-dense form."""
    if type(training) is not dict:raise ValueError("Malformed training config")
    if "training_backend" not in training:return None
    item=training["training_backend"]
    if type(item) is not dict:raise ValueError("Malformed training backend profile")
    if item.get("name")==STRIPE_BACKEND:
        expected=stripe_profile(item.get("tile"),item.get("torch"),item.get("threads"))
    elif item.get("name")==BANK_BACKEND:
        expected=bank_profile(item.get("tile"),item.get("ambiguity"),item.get("torch"),item.get("threads"),item.get("cpu_runtime"))
    else:raise ValueError("Unknown training backend profile")
    if item!=expected or training.get("head_precision")!="fp32" or any(k in training for k in STRIPE_AUX):
        raise ValueError("Training backend profile/source/auxiliary mismatch")
    return item


def has_bank_ancestry(training):
    # Direct BankTiles and explicitly recorded BankTiles warm-start ancestry
    # are not eligible for the separately verified N26 Tempo frozen anchor.
    backend=training_backend_contract(training)
    if backend is not None and backend["name"]==BANK_BACKEND:return True
    warm=training.get("warm_start")
    if type(warm) is dict:
        if warm.get("bank_ancestry") is True:return True
        prior=warm.get("backend_from")
        if type(prior) is dict and prior.get("name")==BANK_BACKEND:return True
    return False


def has_stripe_ancestry(training):
    # Preserve known lineage of future N28+ warm starts. Earlier releases
    # did not always retain all multi-hop ancestry, so absence is not a
    # claim about unknown historical model weights.
    backend=training_backend_contract(training)
    if backend is not None and backend["name"]==STRIPE_BACKEND:return True
    warm=training.get("warm_start")
    if type(warm) is dict:
        if warm.get("stripe_ancestry") is True:return True
        prior=warm.get("backend_from")
        if type(prior) is dict and prior.get("name")==STRIPE_BACKEND:return True
    return False


def verify_stripe_sources(root,stop=lambda:False):
    for name,pin in STRIPE_SOURCE_PINS.items():
        _hash_file(_safe_path(root,name),pin,4*MIB,stop)


def verify_bank_sources(root,stop=lambda:False):
    for name,pin in BANK_SOURCE_PINS.items():_hash_file(_safe_path(root,name),pin,4*MIB,stop)


def verify_backend_sources(root,backend,stop=lambda:False):
    if backend["name"]==STRIPE_BACKEND:verify_stripe_sources(root,stop)
    elif backend["name"]==BANK_BACKEND:verify_bank_sources(root,stop)
    else:raise ValueError("Unverified backend profile")


def backend_args(backend):
    if backend is None:return []
    if backend["name"]==STRIPE_BACKEND:return ["--train-backend",STRIPE_BACKEND,"--stripe-tile",str(backend["tile"])]
    if backend["name"]==BANK_BACKEND:return ["--train-backend",BANK_BACKEND,"--bank-tile",str(backend["tile"]),"--bank-ambiguity",backend["ambiguity"]]
    raise ValueError("Unknown backend command profile")


@dataclass(frozen=True)
class Pins:
    base:dict
    train_sha:str
    train_count:int
    portable_sha:str
    portable_size:int
    nf4_id:str


# Independent explicit transfer pins. Unit QA compares these to the original
# training and checked compact loaders; no import/loading of weights or
# tokenizer occurs until the read-only byte-level checks have run.
PINS=Pins({
    "base":"0a8d7676b6cac5f36e4e155da245876347403431909ff8aebfb82096ad2a5da5",
    "delta":"2f67a2f75a0428e9cb882f05e317008bcd1266078d89b87cf13e51e7c5246227",
    "night":"e3c5515796214d81d396c09d61988d61d09745a4944b644fd627329bb047e3a6",
    "pilot20":"48315cbe3fe2d381fa1e9ca50616a4675ae15cc3ae29a630fb0a8c077d601cd1",
    "tokenizer":"58c1e4ea3b27fbe66a2f2eabf72e77fad5257631780f6cd52543779fd0233389","passes":2},
    "97a0627104ea1917b5a01fe02f03c6af21ab6bd7243f3d044aa9c5d5d376792e",7950,
    "b205148d6107bde7dcd78504e2e523ebb1a45a1fb2d22af4b753c3e6cf3b5d01",176508226,
    "9ce574f3c85e0748c8a6c2300a360001c6a9ca53359b14b26b3add0a654b4723")


def _sha(s):
    return isinstance(s,str) and re.fullmatch(r"[a-f0-9]{64}",s) is not None


def _safe_path(root,relative,*,exists=True):
    path=root.joinpath(*relative.split("/"))
    if (path.resolve()!=path or not path.is_relative_to(root) or
        any(x in (".","..","") for x in relative.split("/"))):
        raise ValueError(f"{relative}: unsafe or linked path")
    # Local weights/data/receipts are independent copies, not aliases into
    # the original project. Refuse linked/reparse components and hardlinked
    # files even when their bytes otherwise match. Do not follow missing trees.
    current=root
    for part in (None,*relative.split("/")):
        if part is not None:current=current/part
        try:info=current.lstat()
        except FileNotFoundError:
            if exists:raise FileNotFoundError(f"{relative}: missing regular file")
            break
        if stat.S_ISLNK(info.st_mode) or getattr(info,"st_file_attributes",0)&0x400:
            raise ValueError(f"{relative}: linked/reparse path")
        if current!=path and not stat.S_ISDIR(info.st_mode):raise ValueError(f"{relative}: non-directory ancestor")
        if current==path and not (stat.S_ISDIR(info.st_mode) or (stat.S_ISREG(info.st_mode) and info.st_nlink==1)):
            raise ValueError(f"{relative}: linked or nonordinary file")
    if exists and not path.is_file():
        raise FileNotFoundError(f"{relative}: missing regular file")
    return path


def _read_file(path,limit):
    if path.resolve()!=path or not path.is_file():raise ValueError(f"{path.name}: unsafe or missing file")
    st=path.lstat()
    if not stat.S_ISREG(st.st_mode) or st.st_nlink!=1 or getattr(st,"st_file_attributes",0)&0x400 or not 0<st.st_size<=limit:raise ValueError(f"{path.name}: invalid byte size")
    with path.open("rb") as f:
        opened=os.fstat(f.fileno())
        if (opened.st_dev,opened.st_ino,opened.st_size)!=(st.st_dev,st.st_ino,st.st_size):
            raise ValueError(f"{path.name}: changed before read")
        raw=f.read(limit+1)
        if len(raw)!=st.st_size or os.fstat(f.fileno()).st_mtime_ns!=opened.st_mtime_ns:
            raise ValueError(f"{path.name}: changed during read")
    return raw


def _json_file(path,limit=1024**2):
    raw=_read_file(path,limit)
    data=json.loads(raw)
    if type(data) is not dict:raise ValueError(f"{path.name}: expected JSON object")
    return data,raw


def _hash_file(path,expected,limit,stop,*,size=None,count_lines=False):
    if not _sha(expected):raise ValueError(f"{path.name}: invalid expected digest")
    if path.resolve()!=path or not path.is_file():raise ValueError(f"{path.name}: unsafe or missing file")
    st=path.lstat()
    if not stat.S_ISREG(st.st_mode) or st.st_nlink!=1 or getattr(st,"st_file_attributes",0)&0x400 or not 0<st.st_size<=limit or (size is not None and st.st_size!=size):
        raise ValueError(f"{path.name}: invalid byte size")
    h=hashlib.sha256();seen=lines=0;last=b""
    with path.open("rb") as f:
        fs=os.fstat(f.fileno())
        if (fs.st_dev,fs.st_ino,fs.st_size)!=(st.st_dev,st.st_ino,st.st_size):
            raise ValueError(f"{path.name}: changed before hash")
        while True:
            if stop():raise TimeoutError("Read-only verification reached deadline")
            block=f.read(MIB)
            if not block:break
            seen+=len(block)
            if seen>limit:raise ValueError(f"{path.name}: byte limit exceeded")
            h.update(block)
            if count_lines:lines+=block.count(b"\n");last=block[-1:]
        if seen!=st.st_size or os.fstat(f.fileno()).st_mtime_ns!=fs.st_mtime_ns:
            raise ValueError(f"{path.name}: changed during hash")
    actual=h.hexdigest()
    if actual!=expected:raise ValueError(f"{path.name}: SHA-256 mismatch (observed {actual})")
    result={"bytes":seen,"sha256":actual}
    if count_lines:result["lines"]=lines+int(last!=b"\n")
    return result


def _attempt(fn):
    try:return {"ok":True,**fn()}
    except (OSError,ValueError,TypeError,KeyError,AttributeError,RuntimeError,zipfile.BadZipFile) as exc:
        return {"ok":False,"reason":str(exc)}
    except TimeoutError:
        return {"ok":False,"reason":"Read-only verification reached deadline"}


def _import_sibling(name,stem):
    name=name.casefold();stem=stem.casefold()
    return name in (stem+".py",stem+".pyc") or (name.startswith(stem+".") and name.endswith((".so",".pyd")))


def _no_shadow(folder,stem,expected=None,*,allow_package=False):
    """Reject local alternate import artifacts without importing their code."""
    if folder.resolve()!=folder or not folder.is_dir():raise ValueError(f"Unsafe module search directory {folder.name}")
    for child in folder.iterdir():
        if _import_sibling(child.name,stem) and child.name!=expected:
            raise ValueError(f"Unreviewed import shadow: {folder.name}/{child.name}")
        if child.name.casefold()==stem.casefold() and child.is_dir():
            if child.resolve()!=child:raise ValueError(f"Linked import shadow: {folder.name}/{child.name}")
            if not allow_package and any(_import_sibling(x.name,"__init__") for x in child.iterdir()):
                raise ValueError(f"Package shadows reviewed module: {folder.name}/{child.name}")


def code_check(root,manifest_path,manifest_sha,stop):
    if manifest_path is None or manifest_sha is None:
        raise ValueError("Trusted installed patch manifest and independent manifest SHA required")
    if not _sha(manifest_sha):raise ValueError("Invalid trusted manifest SHA")
    data,raw=_json_file(Path(manifest_path).absolute(),512*1024)
    if hashlib.sha256(raw).hexdigest()!=manifest_sha:
        raise ValueError("Trusted patch manifest bytes SHA mismatch")
    if (data.get("schema")!="nexus-patch-v1" or data.get("source_archive_sha256")!=SOURCE_ARCHIVE_SHA or
        data.get("allowed_patch_prefixes")!=["nexus/","nexus_state/"] or
        not isinstance(data.get("revision"),str) or not re.fullmatch(r"N[0-9]+(?:\.[0-9]+)?",data["revision"])):
        raise ValueError("Unexpected patch schema/source baseline/scope")
    files=data.get("files")
    if type(files) is not dict or not 1<=len(files)<=128:
        raise ValueError("Invalid patch file count")
    names=set()
    for name,item in files.items():
        if (type(name) is not str or not re.fullmatch(r"(?:nexus|nexus_state)/[A-Za-z0-9_][A-Za-z0-9_.-]*\.(?:py|md)",name)
            or name.casefold() in names or type(item) is not dict or set(item)!={"before","after"} or
            not _sha(item["after"]) or (item["before"] is not None and not _sha(item["before"]))):
            raise ValueError("Unsafe or malformed trusted manifest path/entry")
        names.add(name.casefold())
        _hash_file(_safe_path(root,name),item["after"],4*MIB,stop)
    if not {"nexus/__init__.py","nexus/base.py","nexus/train.py","nexus/chat.py","nexus/preflight.py","nexus/rank_profile.py","nexus/telemetry.py","nexus/status.py","nexus/doctor.py","nexus/asset_stage.py","nexus/release_stage.py","nexus/runtime_guard.py","nexus/portable_export.py","nexus/lexical_retrieval.py","nexus/lexical_files.py","nexus_state/__init__.py","nexus_state/rows.py"}<=set(files):
        raise ValueError("Installed patch lacks required operational source")
    # Live root may contain run weights/caches and additional documents; never
    # delete them to pass. Unexpected direct Python modules are not trusted.
    extras=[]
    for folder in ("nexus","nexus_state"):
        p=root/folder
        if p.resolve()!=p or not p.is_dir():raise ValueError(f"Unsafe installed {folder} root")
        extras.extend(f"{folder}/{x.name}" for x in p.iterdir() if x.suffix.lower()==".py" and f"{folder}/{x.name}" not in files)
    if extras:raise ValueError("Unreviewed direct Python source: "+", ".join(sorted(extras)))
    for name in files:
        if name.endswith(".py"):
            path=root/name
            _no_shadow(path.parent,path.stem,path.name)
    for package in ("nexus","nexus_state","v2","v25"):
        _no_shadow(root,package,allow_package=True)
    return {"revision":data["revision"],"manifest_sha256":manifest_sha,"verified_source_files":len(files),
            "scope":"installed experimental source only; stable originals independently protected by PatchGuard/review"}


def stable_code_check(root,stop):
    # These are the unchanged imported/reference and launcher components of
    # the authoritative source transfer, not all unrelated historical files.
    for name,digest in STABLE_CODE_PINS.items():
        path=_safe_path(root,name)
        _hash_file(path,digest,4*MIB,stop)
        if path.suffix==".py":_no_shadow(path.parent,path.stem,path.name)
    # v2 is a reviewed namespace package, with no executable initializer.
    _no_shadow(root/"v2","__init__")
    # base.py explicitly prioritizes project root, then v2. Block local
    # competing modules that would replace these exact imported sources.
    for stem in ("architecture","data_contract","tokenizer_v2","incremental"):
        _no_shadow(root,stem)
    for folder in (root,root/"v2"):
        for stem in ("torch","tokenizers","psutil","numpy"):
            _no_shadow(folder,stem)
    return {"verified_critical_stable_files":len(STABLE_CODE_PINS),"scope":"critical imported/reference code and launchers; unrelated user changes never overwritten"}


def tokenizer_check(root,pins,stop):
    return _hash_file(_safe_path(root,TOKENIZER_FILE),pins.base["tokenizer"],32*MIB,stop)


def train_check(root,pins,stop):
    manifest,_=_json_file(_safe_path(root,TRAIN_MANIFEST),2*MIB)
    expected=manifest["outputs"]["train.jsonl"]
    if (manifest["tokenizer"]["sha256"]!=pins.base["tokenizer"] or expected["sha256"]!=pins.train_sha or
        type(expected["examples"]) is not int or expected["examples"]!=pins.train_count):
        raise ValueError("Pinned train manifest/tokenizer/count differs")
    result=_hash_file(_safe_path(root,TRAIN_FILE),pins.train_sha,256*MIB,stop,count_lines=True)
    if result["lines"]!=pins.train_count:
        raise ValueError("Pinned train line count differs")
    return {**result,"split":"train","examples":pins.train_count,"other_splits_read":False}


def original_check(root,pins,stop):
    results={}
    # Match the actual load_for auto-selection predicate, independently of
    # whether the bytes later pass verification.
    present=all((root/path).is_file() for _,path,_ in ORIGINALS)
    for key,path,max_mib in ORIGINALS:
        results[key]=_attempt(lambda key=key,path=path,max_mib=max_mib:
            _hash_file(_safe_path(root,path),pins.base[key],max_mib*MIB,stop))
    def night():
        data,_=_json_file(_safe_path(root,NIGHT_RECEIPT),2*MIB)
        if data.get("sha256")!=pins.base["night"] or data.get("slot")!=1 or data.get("progress",{}).get("step")!=227130:
            raise ValueError("Pinned nightly receipt differs")
        return {"step":227130,"slot":1}
    results["night_receipt"]=_attempt(night)
    return {"ok":all(x["ok"] for x in results.values()),"original_files_present":present,"files":results}


def _portable_geometry(cfg):
    expected={"vocab_size":30003,"d_model":768,"n_layer":14,"n_head":12,"n_kv_head":2,
              "head_dim":64,"d_ff":5120,"max_seq_len":2048,"smear":True}
    return type(cfg) is dict and all(cfg.get(k)==v and type(cfg.get(k)) is type(v) for k,v in expected.items()) and cfg.get("tie_embeddings",True) is True


def portable_check(root,pins,stop):
    candidates=(f"nexus/portable/{PORTABLE_NAME}",f"nexus/transfer/{PORTABLE_NAME}",PORTABLE_NAME)
    found=None
    for name in candidates:
        p=root/name
        if p.is_file() and p.resolve()==p:found=_safe_path(root,name);break
    if found is None:raise FileNotFoundError("Verified portable NF4 archive unavailable")
    result=_hash_file(found,pins.portable_sha,pins.portable_size,stop,size=pins.portable_size)
    # Whole-archive SHA is the independent provenance. Manifest checks mirror
    # the real checked compact loader; actual smoke still deserializes and
    # validates member payload tensors. Never extract or load pickle here.
    with zipfile.ZipFile(found) as z:
        if set(z.namelist())!=PORTABLE_ENTRIES or len(z.namelist())!=len(PORTABLE_ENTRIES):
            raise ValueError("Unexpected portable archive entry set")
        def member(name):
            if not 0<z.getinfo(name).file_size<=64*1024:raise ValueError("Portable manifest size")
            d=json.loads(z.read(name))
            if type(d) is not dict:raise ValueError("Malformed portable manifest")
            return d
        info=member("nexus/portable/manifest.json");qi=member("nexus/quantized/pilot20-nf4-g64.json")
        if (info["source"]!=pins.base or info["heavy_matrices"]!=84 or not _portable_geometry(info["config"]) or
            type(info["residual_tensors"]) is not int or info["residual_tensors"]<1 or
            qi["base"]!=pins.base or qi["format"]!=NF4_FORMAT or qi["sha256"]!=info["nf4_sha256"] or
            qi["content_id"]!=info["quantized"] or info["quantized"]!=pins.nf4_id or
            not _sha(qi["sha256"]) or not _sha(info["residual_sha256"])):
            raise ValueError("Portable residual/NF4/config evidence differs")
        for entry in ("nexus/quantized/pilot20-nf4-g64.pt","nexus/portable/pilot20-residual.pt"):
            if not 0<z.getinfo(entry).file_size<=128*MIB:raise ValueError("Portable member size differs")
    return {**result,"file":found.relative_to(root).as_posix(),"content_id":pins.nf4_id,
            "evidence":"trusted whole-archive bytes and paired manifests; runtime tensor smoke still required"}


def nf4_cache_check(root,pins,stop):
    p=_safe_path(root,NF4_STATE,exists=False)
    m=_safe_path(root,NF4_RECEIPT,exists=False)
    if not p.exists() and not m.exists():
        return {"ok":True,"state":"not-created","note":"QLoRA would derive packed weights on CPU; additional load memory/time; no cache write in preflight"}
    def verify():
        if not p.is_file() or not m.is_file():raise ValueError("Partial local NF4 preparation; preserve and inspect, never overwrite")
        info,_=_json_file(m,64*1024)
        if info["base"]!=pins.base or info["format"]!=NF4_FORMAT or info["content_id"]!=pins.nf4_id:
            raise ValueError("Local NF4 manifest mismatches pinned source")
        result=_hash_file(p,info["sha256"],128*MIB,stop)
        return {**result,"state":"receipt-consistent","content_id_claim":pins.nf4_id,
                "evidence":"local receipt and file SHA agree, NOT independent canonical tensor proof; smoke checks packed matrices/content ID"}
    result=_attempt(verify)
    if not result["ok"]:result["state"]="invalid-or-incomplete"
    return result


def probe_resources(root,device,request_mib,*,runtime_root=None):
    executable=Path(sys.executable).absolute()
    expected=root/".win"/"Scripts"/"python.exe"
    matched=True
    if sys.platform=="win32":
        try:matched=(expected.is_file() and executable.resolve()==expected.resolve() and Path(sys.prefix).resolve()==(root/".win").resolve())
        except OSError:matched=False
    prefix=Path(sys.pycache_prefix).absolute() if sys.pycache_prefix else None
    cache_ok=bool(prefix is not None and prefix.is_relative_to(root) and prefix.resolve()==prefix and not prefix.exists() and not prefix.is_symlink())
    out={"python":".".join(map(str,sys.version_info[:3])),"platform":sys.platform,
         "interpreter":str(executable),"launcher_interpreter_matches":matched,
         "expected_windows_interpreter":str(expected),"cache_prefix":str(prefix) if prefix is not None else None,
         "runtime_mode":"project-local","runtime_root":str(root),"working_directory":str(root),
         "isolated_bytecode":bool(cache_ok and sys.flags.dont_write_bytecode and sys.flags.ignore_environment and sys.flags.no_user_site),
         "disk_free_mib":shutil.disk_usage(root).free//MIB}
    if runtime_root is not None:
        # Only after verified installed code (inspect). Never import optional
        # runtime packages on an invalid external interpreter/layout.
        try:
            from . import runtime_guard
            out.update(runtime_guard.validate(root,runtime_root))
            lock=runtime_guard.ordinary(Path(runtime_root)/"requirements-win.lock",directory=False)
            _hash_file(lock,STABLE_CODE_PINS["requirements-win.lock"],4*MIB,lambda:False)
            out["expected_windows_interpreter"]=out["interpreter"]
        except (OSError,ValueError,TypeError,AttributeError,ImportError) as exc:
            out.update(runtime_mode="external-original-win",runtime_root=str(runtime_root),launcher_interpreter_matches=False,runtime_error=str(exc))
            return out
    try:
        import psutil
        if runtime_root is not None:
            runtime_guard.imported_origin(psutil,out["package_origins"]["psutil"])
            if psutil.__version__!=runtime_guard.VERSIONS["psutil"]:raise ValueError("Imported psutil version differs")
        out["host_available_mib"]=psutil.virtual_memory().available//MIB
        out["psutil"]=psutil.__version__
    except (ImportError,OSError,ValueError) as exc:out["host_error"]=str(exc)
    try:out["tokenizers"]=importlib.metadata.version("tokenizers")
    except importlib.metadata.PackageNotFoundError:out["tokenizers"]="missing"
    try:
        import torch
        if runtime_root is not None:
            runtime_guard.imported_origin(torch,out["package_origins"]["torch"])
            if torch.__version__!=runtime_guard.VERSIONS["torch"] or torch.version.cuda!="12.8":raise ValueError("Imported external Torch build differs from pinned CUDA 12.8")
        out["torch"]=torch.__version__;out["torch_cuda_build"]=torch.version.cuda
        if device=="cpu":
            try:out["bank_cpu_runtime"]=bank_runtime_identity(torch)
            except (ValueError,TypeError,RuntimeError,AttributeError) as exc:out["bank_cpu_runtime_error"]=str(exc)
        if device=="cuda":
            available=torch.cuda.is_available()
            out["cuda"]={"available":available}
            if available:
                d=torch.cuda.current_device()
                capability=torch.cuda.get_device_capability(d)
                try:native=torch.cuda.is_bf16_supported(including_emulation=False)
                except TypeError:native=capability[0]>=8 and torch.cuda.is_bf16_supported()
                free,total=torch.cuda.mem_get_info(d)
                arch=torch.cuda.get_arch_list()
                # Exact same allocator arithmetic as configure_cuda; never
                # invoke set_per_process_memory_fraction or modify device.
                budget=min(request_mib*MIB,free-768*MIB,int(total*.88))//MIB
                out["cuda"].update(device=torch.cuda.get_device_name(d),index=d,capability=list(capability),
                    native_bf16=bool(native),free_mib=free//MIB,total_mib=total//MIB,
                    compiled_architectures=arch,exact_arch_listed=f"sm_{capability[0]}{capability[1]}" in arch or f"compute_{capability[0]}{capability[1]}" in arch,
                    estimated_allocator_cap_mib=max(0,budget))
    except (ImportError,OSError,RuntimeError,AttributeError,ValueError) as exc:out["torch_error"]=str(exc)
    return out


def _run_path(root,name):
    if type(name) is not str or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,47}",name) or name.lower().startswith(("qa_","do_not_use","fixture_")):
        raise ValueError("Invalid isolated Nexus run name")
    return _safe_path(root,"nexus/runs/"+name,exists=False)


def _receipt(root,name,pins,stop,*,exact_rank=False):
    run=_run_path(root,name)
    latest=_safe_path(root,f"nexus/runs/{name}/latest.json")
    info,raw=_json_file(latest,16*MIB)
    training=info["training"]
    if (info["arch"]!=ARCH or info["base"]!=pins.base or type(info["slot"]) is not int or info["slot"] not in (0,1) or
        type(info["step"]) is not int or info["step"]<1 or type(info["targets"]) is not int or info["targets"]<1 or
        type(training) is not dict or training.get("fixture") or (training.get("curriculum") or {}).get("fixture") or
        training.get("segments")!=SEGMENTS or training.get("dataset")!=pins.train_sha):
        raise ValueError("Unrelated/incompatible/QA checkpoint receipt")
    training_backend_contract(training)
    spec=training.get("peft")
    if type(spec) is not dict or spec.get("mode") not in ("head","lora","qlora"):
        raise ValueError("Malformed saved PEFT receipt")
    mode=spec["mode"]
    rank_profile=spec.get("rank_profile","uniform-v1")
    if rank_profile=="uniform-v1":
        if "rank_map" in training or "rank_optimizer_order" in training or "rank_profile" in spec:raise ValueError("Unexpected static rank map/profile field for uniform/head checkpoint")
    elif rank_profile=="balanced-qo-v1":
        rank_map=training.get("rank_map")
        if (mode not in ("lora","qlora") or spec.get("rank")!=8 or spec.get("alpha")!=16. or spec.get("targets")!="all" or
            type(rank_map) is not dict or rank_map.get("schema")!="nexus-static-lora-rank-map-v1" or rank_map.get("profile")!=rank_profile or
            rank_map.get("mode")!=mode or not _sha(rank_map.get("sha256")) or
            hashlib.sha256(json.dumps({k:v for k,v in rank_map.items() if k!="sha256"},sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()!=rank_map["sha256"]):
            raise ValueError("Malformed static rank map receipt")
        sites=rank_map.get("sites")
        order=training.get("rank_optimizer_order")
        if type(sites) is not list or not sites or any(type(site) is not dict or type(site.get("path")) is not str for site in sites):
            raise ValueError("Malformed static rank sites")
        tail=["backbone."+site["path"]+"."+factor for site in sites for factor in ("A","B")]
        if type(order) is not list or len(order)<=len(tail) or any(type(x) is not str for x in order) or len(set(order))!=len(order) or order[-len(tail):]!=tail or any(not x.startswith("head.") for x in order[:-len(tail)]):
            raise ValueError("Malformed static rank optimizer order receipt")
        if exact_rank:
            # Only import this verified pure source after installed code checks.
            from . import rank_profile as rp
            expected=rp.expected_manifest(rank_profile,mode,spec["rank"],spec["alpha"],spec["targets"],spec["last_layers"])
            rp.verify_manifest(rank_map,expected)
    else:raise ValueError("Unknown saved static rank profile")
    if (mode=="head" and (training.get("quantized") is not None or training.get("residual") is not None)) or (mode!="head" and not _sha(training.get("residual"))) or (mode=="qlora" and training.get("quantized")!=pins.nf4_id) or (mode=="lora" and training.get("quantized") is not None):
        raise ValueError("Saved PEFT source fingerprint differs")
    curriculum=training.get("curriculum")
    if curriculum is not None:
        sampler=info.get("sampler")
        if type(curriculum) is not dict or type(sampler) is not dict:
            raise ValueError("Malformed saved curriculum/sampler receipt")
        body={k:v for k,v in curriculum.items() if k!="sha256"}
        digest=hashlib.sha256(json.dumps(body,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode("utf-8")).hexdigest()
        share=curriculum.get("real_target_share")
        if (curriculum.get("recipe") not in RECIPES or curriculum.get("split")!="train" or
            curriculum.get("source_sha")!=pins.train_sha or curriculum.get("source_count")!=pins.train_count or
            curriculum.get("tokenizer_sha")!=pins.base["tokenizer"] or curriculum.get("sha256")!=digest or
            curriculum.get("seed")!=training.get("seed") or curriculum.get("context")!=training.get("context") or
            type(share) is not int or not 45<=share<=80 or training.get("recipe")!="sft-v2+"+curriculum["recipe"] or
            sampler.get("manifest_sha")!=digest or sampler.get("run_steps")!=info["step"] or sampler.get("run_targets")!=info["targets"]):
            raise ValueError("Saved curriculum provenance/counter receipt differs")
        disk_manifest,_=_json_file(_safe_path(root,f"nexus/runs/{name}/curriculum.json"),2*MIB)
        if disk_manifest!=curriculum:raise ValueError("Run's curriculum.json does not match checkpoint")
        widths=sampler.get("pair_widths");reasoning=sampler.get("reasoning",{})
        if type(widths) is not dict or type(reasoning) is not dict:
            raise ValueError("Malformed pending pair widths")
        pending=reasoning.get("pending_width")
        values=list(widths.values())+([] if pending is None else [pending])
        if any(type(w) is not int or not 256<=w<=training["context"] for w in values):
            raise ValueError("Malformed pending pair width")
        pending_max=max(values,default=0)
    else:
        if "sampler" in info or training.get("recipe")!="sft-v2+records-v3":
            raise ValueError("Unexpected noncurriculum receipt")
        pending_max=0
    state=_safe_path(root,f"nexus/runs/{name}/adapter-{info['slot']}.pt")
    verified=_hash_file(state,info["sha256"],256*MIB,stop)
    if _read_file(latest,16*MIB)!=raw:
        raise ValueError("Checkpoint changed during read-only verification; rerun on stopped process")
    return {"step":info["step"],"targets":info["targets"],"slot":info["slot"],"checkpoint":verified,
            "training":training,"pending_pair_max_width":pending_max,"stop_marker":((run/"STOP").exists() or (run/"STOP").is_symlink()),
            "lock_file_present":(run/"training.lock").exists(),
            "evidence":"durable checkpoint receipt and bytes only; a lock file alone does not establish process status; actual loader verifies optimizer/sampler"}


def _fresh_run(root,name):
    path=_run_path(root,name)
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise ValueError("Fresh run conflicts with saved/partial/stopped run; preserve it and select a new name")
    return {"run":name,"existing_empty_retry_dir":path.exists(),"lock_file_present":(path/"training.lock").exists()}


def _profile_args(stage,device,*,run,deadline,vram_mib,steps,objectives,rank_profile="uniform-v1",train_backend=None,stripe_tile=None,bank_tile=None,bank_ambiguity=None):
    mode,context=STAGES[stage]
    if rank_profile not in ("uniform-v1","balanced-qo-v1") or (rank_profile!="uniform-v1" and mode=="head"):
        raise ValueError("Static balanced rank profile requires explicit PEFT stage")
    args=["--device",device,"--mode",mode,"--context",str(context),"--microbatch","1",
          "--batch","3","--token-budget",str(min(1536,max(512,context))),
          "--query-chunk","16","--head-precision","bf16" if device=="cuda" else "fp32","--backbone-mode","grouped",
          "--curriculum","grounded-v4","--copy-policy","source","--reader-policy","source-first-v1",
          "--real-target-share","60","--refine-steps","2","--refine-schedule","mixed-v1" if objectives=="full-depth" else "fixed","--deadline",deadline,
          "--vram-budget-mib",str(vram_mib),"--hidden-cache-mib","0","--threads","3","--seed","20261224"]
    if objectives in ("full","full-depth"):args += ["--retrieval-aux","0.05","--teacher-kl","0.03","--status-aux","0.03","--counterfactual-aux","0.03"]
    if objectives=="full-depth":args += ["--depth-kl","0.03"]
    if mode!="head":
        args += ["--lora-rank","8","--lora-alpha","16","--lora-dropout","0","--lora-targets","all" if rank_profile=="balanced-qo-v1" else "qv","--lora-last-layers","8",
                 "--activation-checkpoint","--qlora-init","standard"]
        if rank_profile!="uniform-v1":args+=["--lora-rank-profile",rank_profile]
    tile=training_backend_options(train_backend,stripe_tile,device,"auto",aux=objectives!="minimal",bank_tile=bank_tile,bank_ambiguity=bank_ambiguity)
    if tile is not None:
        if train_backend==BANK_BACKEND:args+=["--train-backend",BANK_BACKEND,"--bank-tile",str(tile),"--bank-ambiguity",bank_ambiguity_option(bank_ambiguity)]
        else:args+=["--train-backend",STRIPE_BACKEND,"--stripe-tile",str(tile)]
    smoke=["--smoke","--smoke-stop-run",run,*args]
    train=["--run",run,"--max-steps",str(steps),*args]
    return smoke,train


def _resume_args(receipt,stage,device,run,deadline,vram_mib,steps):
    c=receipt["training"];mode,width=STAGES[stage];spec=c.get("peft",{});g=c.get("geometry",{})
    if (spec.get("mode")!=mode or c.get("context")!=width or c.get("head_precision") not in ("fp32","bf16") or
        (device=="cpu" and c.get("head_precision")!="fp32") or c.get("backbone") not in ("reference","grouped") or
        not isinstance(g,dict) or set(g)!={"microbatch","token_budget","query_chunk","activation_checkpoint"}):
        raise ValueError("Selected stage/device differs from saved mode/context/precision/geometry")
    def integer(key,value,low,high):
        if type(value) is not int or not low<=value<=high:raise ValueError(f"Invalid saved {key}")
        return str(value)
    def number(key,value,low,high):
        if type(value) not in (int,float) or not math.isfinite(value) or not low<=value<=high:raise ValueError(f"Invalid saved {key}")
        return str(value)
    recipe=c.get("curriculum")
    if recipe is not None:
        if recipe.get("recipe") not in RECIPES or recipe.get("split")!="train":
            raise ValueError("Unsupported saved curriculum")
        select=RECIPES[recipe["recipe"]]
    else:select="legacy"
    if c.get("copy_policy") not in ("source","all") or c.get("reader_policy","mixed-v1") not in ("mixed-v1","source-first-v1") or c.get("refine_schedule","fixed") not in ("fixed","mixed-v1"):
        raise ValueError("Unknown saved reader/refinement profile")
    if c.get("reader_policy","mixed-v1")=="source-first-v1" and c.get("copy_policy")!="source":
        raise ValueError("Saved source-first reader lacks source-copy policy")
    if c.get("refine_schedule","fixed")=="mixed-v1" and c.get("refine_steps",2)==0:
        raise ValueError("Saved mixed refinement has no valid depth")
    if c.get("retrieval_supervision") and (select=="legacy" or c.get("copy_policy")!="source"):
        raise ValueError("Saved retrieval objective incompatible with curriculum/copy policy")
    if c.get("answerability_supervision") and (select not in ("grounded-v3","grounded-v4") or c.get("copy_policy")!="source"):
        raise ValueError("Saved status objective incompatible with curriculum/copy policy")
    if c.get("counterfactual_supervision") and (select!="grounded-v4" or c.get("copy_policy")!="source"):
        raise ValueError("Saved counterfactual objective incompatible with curriculum/copy policy")
    if c.get("depth_consistency") and (c.get("refine_steps")!=2 or c.get("refine_schedule")!="mixed-v1"):
        raise ValueError("Saved depth consistency lacks mixed depth2 schedule")
    if type(g["activation_checkpoint"]) is not bool:raise ValueError("Invalid saved rematerialization flag")
    if c.get("qlora_init","standard") not in ("standard","residual-svd-v1") or (c.get("qlora_init","standard")!="standard" and mode!="qlora"):
        raise ValueError("Unknown saved QLoRA initialization")
    args=["--run",run,"--resume","--device",device,"--mode",mode,"--context",str(width),
        "--seed",integer("seed",c["seed"],-2**31,2**31-1),"--batch",integer("batch",c["batch"],1,16),
        "--lr",number("lr",c["lr"],1e-12,.01),"--microbatch",integer("microbatch",g["microbatch"],1,16),
        "--token-budget",integer("token_budget",g["token_budget"],128,8192),"--query-chunk",integer("query_chunk",g["query_chunk"],4,128),
        "--head-precision",c["head_precision"],"--backbone-mode",c["backbone"],"--curriculum",select,
        "--copy-policy",c["copy_policy"],"--reader-policy",c.get("reader_policy","mixed-v1"),"--refine-steps",integer("refine_steps",c.get("refine_steps",2),0,2),
        "--refine-schedule",c.get("refine_schedule","fixed"),"--qlora-init",c.get("qlora_init","standard"),
        "--deadline",deadline,"--vram-budget-mib",str(vram_mib),"--hidden-cache-mib","0","--threads","3",
        "--max-steps",integer("new total max_steps",receipt["step"]+steps,1,100000)]
    if recipe is not None:args+=["--real-target-share",integer("real_target_share",recipe["real_target_share"],45,80)]
    if g["activation_checkpoint"]:args+=["--activation-checkpoint"]
    if mode!="head":
        if spec.get("targets") not in ("qv","attention","all"):raise ValueError("Unknown saved LoRA target set")
        args += ["--lora-rank",integer("rank",spec["rank"],1,64),"--lora-alpha",number("alpha",spec["alpha"],1e-12,256),
                 "--lora-dropout",number("dropout",spec["dropout"],0,.499999999),"--lora-targets",spec["targets"],
                 "--lora-last-layers",integer("last_layers",spec["last_layers"],1,14)]
        static=spec.get("rank_profile","uniform-v1")
        if static not in ("uniform-v1","balanced-qo-v1"):raise ValueError("Unknown saved static rank profile")
        if static!="uniform-v1":args+=["--lora-rank-profile",static]
    for key,(flag,bound) in AUX_FLAGS.items():
        if c.get(key) is not None:args += [flag,number(key,c[key]["weight"],1e-12,bound)]
    backend=training_backend_contract(c)
    if backend is not None:
        training_backend_options(backend["name"],backend["tile"] if backend["name"]==STRIPE_BACKEND else None,
            device,c["head_precision"],bank_tile=backend["tile"] if backend["name"]==BANK_BACKEND else None,bank_ambiguity=backend.get("ambiguity"))
        args[args.index("--threads")+1]=str(backend["threads"])
        args+=backend_args(backend)
    if receipt["stop_marker"]:raise ValueError("Run has STOP marker; no resume command until separately reviewed")
    # For exact resume do not guess a different smoke objective. Use the same
    # options minus run/resume/max-steps, actual train loader validates payload.
    smoke=["--smoke","--smoke-stop-run",run]
    i=0
    while i<len(args):
        if args[i]=="--resume":i+=1
        elif args[i] in ("--run","--max-steps","--qlora-init"):i+=2
        else:smoke.append(args[i]);i+=1
    return smoke,args


def _mode_resources(resource,mode,source,cache_state,device,request_mib):
    blockers=[];warnings=[]
    if resource.get("runtime_error"):
        blockers.append("Explicit external .win verification failed: "+str(resource["runtime_error"]))
    if resource.get("platform")=="win32" and not resource.get("launcher_interpreter_matches"):
        blockers.append("Preflight did not run under the selected .win Python; rerun with exact interpreter")
    if not resource.get("isolated_bytecode"):
        blockers.append("Require -E -s -B and explicit nonexistent in-project -X pycache_prefix to ignore stale source caches")
    if not str(resource.get("torch","")).startswith("2.11."):blockers.append("Use validated local PyTorch 2.11.x; no package installation by preflight")
    if resource.get("tokenizers")!="0.23.3":blockers.append("Expected pinned tokenizers 0.23.3")
    if "host_error" in resource or "host_available_mib" not in resource or "psutil" not in resource:
        blockers.append("Cannot verify host memory; training also needs psutil")
    # Conservative operational floor, not a measured or guaranteed peak.
    floor=1536 if source=="trusted-portable-nf4" else 3072
    if resource.get("host_available_mib",0)<floor: 
        blockers.append(f"Available host RAM below conservative {floor} MiB floor")
    disk_floor=512 if mode=="qlora" and cache_state=="not-created" and source!="trusted-portable-nf4" else 256
    if resource.get("disk_free_mib",0)<disk_floor: 
        blockers.append(f"Available disk below conservative {disk_floor} MiB checkpoint/cache floor")
    if device=="cuda":
        gpu=resource.get("cuda",{})
        if not gpu.get("available"):blockers.append("CUDA unavailable; do not launch GPU training")
        elif not gpu.get("native_bf16"):blockers.append("Native CUDA BF16 unavailable")
        elif gpu.get("estimated_allocator_cap_mib",0)<1536: 
            blockers.append("Estimated app allocator cap below actual 1536 MiB minimum; do not launch GPU")
        else:
            if not gpu.get("exact_arch_listed"):warnings.append("Exact GPU architecture not listed by PyTorch; PTX support possible, real functional smoke required")
            cautious=3072 if mode=="head" else 4096
            if gpu.get("estimated_allocator_cap_mib",0)<cautious:
                warnings.append(f"Allocator cap below conservative {cautious} MiB initial {mode} guidance; prefer short head-only/CPU smoke; no peak guarantee")
    return blockers,warnings


def inspect(root,*,stage,device,run,deadline,manifest_path=None,manifest_sha=None,steps=4,
            resume=False,warm_start=None,health_run=None,objectives=None,rank_profile=None,telemetry=False,vram_mib=6144,runtime_root=None,pins=PINS,now=None,resource_probe=probe_resources,train_backend=None,stripe_tile=None,bank_tile=None,bank_ambiguity=None):
    root=Path(root).absolute()
    if root.resolve()!=root or not root.is_dir():raise ValueError("Unsafe or missing project root")
    if stage not in STAGES or device not in ("cpu","cuda") or type(steps) is not int or not 1<=steps<=1000 or not 1024<=vram_mib<=6144:
        raise ValueError("Invalid staged preflight options")
    live_clock=now is None
    now=now or datetime.now(MSK)
    if objectives not in (None,"minimal","full","full-depth"):raise ValueError("Unknown optional objective stage")
    if rank_profile not in (None,"uniform-v1","balanced-qo-v1"):raise ValueError("Unknown static rank profile")
    if type(telemetry) is not bool:raise ValueError("Invalid optional telemetry flag")
    end=datetime.fromisoformat(deadline)
    if end.tzinfo is None or now.tzinfo is None:raise ValueError("Deadline/current time must include timezone")
    # Stop reading large artifacts within the declared training stop reserve,
    # even if a static check runs into the time window. Synthetic unit clocks
    # use a fixed now and deadline to avoid depending on today's date.
    fixed_now=now
    current=lambda: datetime.now(MSK) if live_clock else fixed_now
    stop=lambda:current()>=min(end,WINDOW_STOP)-timedelta(minutes=2)
    mode,width=STAGES[stage]
    checks={}
    checks["patch"]=_attempt(lambda:code_check(root,manifest_path,manifest_sha,stop))
    checks["stable_code"]=_attempt(lambda:stable_code_check(root,stop))
    checks["tokenizer"]=_attempt(lambda:tokenizer_check(root,pins,stop))
    checks["train"]=_attempt(lambda:train_check(root,pins,stop))
    checks["original"]=original_check(root,pins,stop)
    checks["portable_nf4"]=_attempt(lambda:portable_check(root,pins,stop))
    checks["local_nf4_cache"]=_attempt(lambda:nf4_cache_check(root,pins,stop))
    # Flatten nested cache state while preserving error status.
    # Do not import Torch/PSUtil from a checkout already found to contain
    # unverified code or an import shadow; even a read-only probe executes
    # imported package initialization. Real source fixture is trusted first.
    if checks["patch"]["ok"] and checks["stable_code"]["ok"]:
        try:resources=resource_probe(root,device,vram_mib) if runtime_root is None else resource_probe(root,device,vram_mib,runtime_root=runtime_root)
        except (OSError,RuntimeError,ValueError) as exc:resources={"probe_error":str(exc)}
    else:resources={"probe_skipped":"Installed code verification failed; no runtime package imports attempted"}
    base_blockers=[]
    if runtime_root is not None and (resources.get("runtime_mode")!="external-original-win" or resources.get("runtime_root")!=str(Path(runtime_root)) or not resources.get("launcher_interpreter_matches")):
        base_blockers.append("Explicit external runtime could not be verified; no launcher commands")
    for key in ("patch","stable_code","tokenizer","train"):
        if not checks[key]["ok"]:base_blockers.append(f"{key}: {checks[key].get('reason','failed')}")
    if not WINDOW_START<=now<WINDOW_STOP:
        base_blockers.append("Outside the authorized Dec24 08:40–14:45 MSK launch window")
    if not now+timedelta(minutes=2)<end<=WINDOW_STOP:
        base_blockers.append("Deadline must be more than two minutes ahead and no later than Dec24 14:45 MSK")
    if stop():base_blockers.append("Read-only preflight reached deadline reserve")
    matrix={}
    dense=checks["original"];compact=checks["portable_nf4"];cache=checks["local_nf4_cache"]
    for candidate in ("head","lora","qlora"):
        blocked=list(base_blockers);warnings=[];source=None
        if dense["ok"]:
            source="pinned-original"
            if candidate=="qlora" and not cache["ok"]:blocked.append("Local NF4 cache invalid/incomplete; actual QLoRA loader would refuse; do not overwrite")
        elif candidate=="qlora" and not dense["original_files_present"] and compact["ok"]:
            source="trusted-portable-nf4"
        else:
            blocked.append("Exact original source unavailable/mismatched; head/LoRA require original; QLoRA auto compact only when an original file is absent")
        if candidate=="qlora" and source=="pinned-original" and cache.get("state")=="not-created":warnings.append("Clean local NF4 cache absent; smoke derives on CPU; prepare separately only if time/RAM available")
        rb,rw=_mode_resources(resources,candidate,source,cache.get("state"),device,vram_mib)
        blocked+=rb;warnings+=rw
        if candidate=="lora":warnings.append("Legacy CUDA LoRA smoke was observed; current revision real GPU smoke still required")
        elif candidate=="qlora":warnings.append("Current real QLoRA CUDA not verified; do not start until full functional smoke is finite")
        matrix[candidate]={"state":"BLOCKED" if blocked else "READY_FOR_FUNCTIONAL_SMOKE_ONLY",
                          "source":source,"blockers":blocked,"warnings":warnings}
    selected=matrix[mode]
    selected_rank=rank_profile or "uniform-v1"
    selected_backend=None
    trusted_code=checks["patch"]["ok"] and checks["stable_code"]["ok"]
    try:
        if resume and warm_start is not None:raise ValueError("Resume and warm-start are mutually exclusive")
        if warm_start==run:raise ValueError("Warm-start requires a separate target run")
        if resume:
            if objectives is not None or rank_profile is not None or train_backend is not None or stripe_tile is not None or bank_tile is not None or bank_ambiguity is not None:raise ValueError("Exact resume uses saved objectives, rank and training backend, not fresh choices")
            receipt=_receipt(root,run,pins,stop,exact_rank=trusted_code)
            selected_rank=receipt["training"]["peft"].get("rank_profile","uniform-v1")
            selected_backend=training_backend_contract(receipt["training"])
            smoke,commands=_resume_args(receipt,stage,device,run,deadline,vram_mib,steps)
            run_info={"ok":True,"resume":receipt}
        else:
            run_info={"ok":True,"fresh":_fresh_run(root,run)}
            tile=training_backend_options(train_backend,stripe_tile,device,"auto",aux=objectives not in ("minimal",None),bank_tile=bank_tile,bank_ambiguity=bank_ambiguity)
            if tile is not None:
                selected_backend=bank_profile(tile,bank_ambiguity_option(bank_ambiguity),str(resources.get("torch","missing")),3,resources.get("bank_cpu_runtime")) if train_backend==BANK_BACKEND else stripe_profile(tile,str(resources.get("torch","missing")),3)
            smoke,commands=_profile_args(stage,device,run=run,deadline=deadline,vram_mib=vram_mib,steps=steps,objectives=objectives or "minimal",rank_profile=selected_rank,train_backend=train_backend,stripe_tile=stripe_tile,bank_tile=bank_tile,bank_ambiguity=bank_ambiguity)
            if warm_start is not None:
                prior=_receipt(root,warm_start,pins,stop,exact_rank=trusted_code)
                c=prior["training"];oldmode=c.get("peft",{}).get("mode","head")
                prior_backend=training_backend_contract(c)
                if prior_backend is not None and selected_backend is not None and {prior_backend["name"],selected_backend["name"]}=={STRIPE_BACKEND,BANK_BACKEND}:
                    raise ValueError("Direct StripeCE/BankTiles warm-start combination is unverified")
                if selected_backend is not None and selected_backend["name"]==STRIPE_BACKEND and has_bank_ancestry(c):
                    raise ValueError("StripeCE warm-start from BankTiles ancestry is not verified")
                if selected_backend is not None and selected_backend["name"]==BANK_BACKEND and has_stripe_ancestry(c):
                    raise ValueError("BankTiles warm-start from StripeCE ancestry is not verified")
                if prior_backend is not None:
                    if train_backend is None:raise ValueError("StripeCE/BankTiles warm-start requires explicit target training backend")
                    if train_backend==DENSE_BACKEND:
                        # Dense defaults remain byte-identical except an explicit
                        # fresh transition from StripeCE must stay visibly explicit.
                        for options in (smoke,commands):options+=["--train-backend",DENSE_BACKEND]
                # The standard stage always starts a separate optimizer. A
                # supported head can warm-start PEFT; different PEFT never.
                if (oldmode!="head" and oldmode!=mode) or c.get("copy_policy")!="source" or c.get("reader_policy","mixed-v1")!="source-first-v1" or (c.get("curriculum") or {}).get("recipe")!="grounded-budget-v4-state-v1":
                    raise ValueError("Warm-start source profile differs from this experimental V4 stage")
                if oldmode!="head":
                    spec=c["peft"]
                    wanted_targets="all" if selected_rank=="balanced-qo-v1" else "qv"
                    if (spec.get("rank"),spec.get("alpha"),spec.get("dropout"),spec.get("targets"),spec.get("last_layers"),spec.get("rank_profile","uniform-v1"))!=(8,16.,0.,wanted_targets,8,selected_rank):
                        raise ValueError("Warm-start exact PEFT spec/rank profile differs from stage")
                if c.get("refine_steps",2)!=2:raise ValueError("Warm-start refinement limit differs")
                if c.get("answerability_supervision") and objectives not in ("full","full-depth"):raise ValueError("Warm-start cannot silently delete the trained status head")
                if prior["pending_pair_max_width"]>width:raise ValueError("Warm-start target context too small for a pending pair")
                seed=c["seed"];share=c["curriculum"]["real_target_share"]
                if type(seed) is not int or not -2**31<=seed<2**31:raise ValueError("Invalid inherited seed")
                # Preserve prior seed (strict sampler inheritance) and share
                # rather than silently selecting a different data schedule.
                for options in (smoke,commands):
                    options[options.index("--seed")+1]=str(seed)
                    options[options.index("--real-target-share")+1]=str(share)
                commands+=["--warm-start",warm_start]
                run_info["warm_source"]=prior
        if selected_backend is not None:
            if not trusted_code:raise ValueError("Experimental backend requires verified installed source")
            if not resources.get("torch") or str(resources["torch"])!=selected_backend["torch"] or str(resources["torch"])=="missing":
                raise ValueError("Exact experimental backend resume needs the saved Torch build")
            if selected_backend["name"]==BANK_BACKEND and resources.get("bank_cpu_runtime")!=selected_backend["cpu_runtime"]:
                raise ValueError("Exact BankTiles resume needs the saved CPU runtime/build identity")
            verify_backend_sources(root,selected_backend,stop)
            run_info["training_backend"]=selected_backend
            if selected_backend["name"]==STRIPE_BACKEND:
                selected["warnings"].append("Experimental StripeCE CPU FP32, local NLL/anchor only; tile bounds projection workspace, not total RAM or speed")
            else:
                selected["warnings"].append("Experimental BankTiles CPU FP32 baseline NLL/anchor; strict peak/score-domain refusal or explicit original dense fallback can require full native score/pointer storage; no total-RAM or speed claim")
        if telemetry:commands.append("--telemetry")
        checks["run"]=run_info
    except (OSError,ValueError,TypeError,KeyError) as exc:
        checks["run"]={"ok":False,"reason":str(exc)}
        selected["state"]="BLOCKED";selected["blockers"].append("run: "+str(exc))
        smoke=commands=None
    if health_run is not None:checks["health"]=_attempt(lambda:_receipt(root,health_run,pins,stop,exact_rank=trusted_code))
    if selected_rank=="balanced-qo-v1":selected["warnings"].append("Static all-target map is near iso-param only versus uniform all-target rank8 at same layers, NOT the morning qv-only profile; separate actual smoke required")
    if stop() and selected["state"]!="BLOCKED":
        selected["state"]="BLOCKED";selected["blockers"].append("Read-only preflight reached deadline reserve")
    allowed=selected["state"]=="READY_FOR_FUNCTIONAL_SMOKE_ONLY"
    prefix=[resources.get("interpreter"),"-E","-s","-B","-X","utf8","-X","pycache_prefix="+str(resources.get("cache_prefix")),"-m","nexus.train"] if allowed else None
    qualified={"python_argv_prefix":prefix,"working_directory":str(root),
               "legacy_launcher_unchanged":".\\MoteGPT-Nexus-Train.cmd" if runtime_root is None else None,
               "external_runtime_note":None if runtime_root is None else "Use direct verified Python argv and experimental cwd; copied .cmd expects an experiment-local .win.","smoke_args":smoke if allowed else None,
               "pilot_args_after_successful_smoke":commands if allowed else None,
               "note":"Commands only, never executed. First smoke must pass on actual machine; no claim fit/quality/speed. Pilot max-steps is bounded; exact resume preserves saved config and adds at most requested logical steps."}
    return {"schema":"nexus-morning-preflight-v1","stage":stage,"device":device,"context":width,"objectives":"saved" if resume else objectives or "minimal","rank_profile":selected_rank,"telemetry_requested":telemetry,
            "checked_at":now.isoformat(),"deadline":end.isoformat(),"window_stop":WINDOW_STOP.isoformat(),
            "checks":checks,"resources":resources,"mode_matrix":matrix,"selected_state":selected["state"],
            "commands":qualified,"fallback":"Prefer head-256 first; if blocked preserve artifacts and use only read-only review or separately authorized CPU functional smoke. Never silently substitute weights/data, change hardware, reboot, or promote checkpoints.",
            "scope":"read-only; no run/lock/cache creation, no training/inference/benchmark, no val/test read; hardware resource hints not peak measurements"}


def health_report(root,name,deadline,*,pins=PINS,now=None):
    """Fast read-only durable snapshot receipt, no source reload or commands."""
    root=Path(root).absolute()
    if root.resolve()!=root or not root.is_dir():raise ValueError("Unsafe or missing project root")
    fixed=now
    now=now or datetime.now(MSK)
    end=datetime.fromisoformat(deadline)
    if end.tzinfo is None or now.tzinfo is None:raise ValueError("Health deadline must include timezone")
    stop=lambda:(fixed or datetime.now(MSK))>=end
    if stop():raise ValueError("Health verification deadline reached")
    verified=_attempt(lambda:_receipt(root,name,pins,stop))
    return {"schema":"nexus-durable-health-v1","run":name,"checked_at":now.isoformat(),
            "deadline":end.isoformat(),"state":"RECEIPT_VERIFIED" if verified["ok"] else "BLOCKED",
            "checkpoint":verified,"scope":"Read-only current durable receipt and checkpoint bytes; not process state, model quality, or semantic clean reload. No commands."}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=STAGES,default="head-256")
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("--run",default="dec24_nexus_preflight_head256")
    parser.add_argument("--deadline",required=True,help="Explicit ISO timestamp with timezone, at most Dec24 14:45 MSK")
    parser.add_argument("--patch-manifest",type=Path,help="Trusted installed final patch manifest outside or inside project; exact expected SHA separately")
    parser.add_argument("--manifest-sha",help="Independent SHA-256 of exact manifest bytes")
    parser.add_argument("--steps",type=int,default=4,help="Proposed max fresh logical steps / additional exact resume steps; never launched")
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--objectives",choices=("minimal","full","full-depth"),help="Fresh only: minimal default, explicit full, or full-depth with mixed refinement consistency; resume saved profile")
    parser.add_argument("--rank-profile",choices=("uniform-v1","balanced-qo-v1"),help="Fresh PEFT only; explicit experimental all-target static rank map, default uniform qv stage")
    parser.add_argument("--warm-start")
    parser.add_argument("--train-backend",choices=TRAIN_BACKENDS,action=SingleBackend,help="Fresh only: explicit StripeCE OR BankTiles CPU FP32; historical dense default; resume uses saved profile")
    parser.add_argument("--stripe-tile",type=int,help="Only explicit StripeCE, 1..4096; default 512")
    parser.add_argument("--bank-tile",type=int,help="Only explicit BankTiles, 1..4096; default 512")
    parser.add_argument("--bank-ambiguity",choices=BANK_AMBIGUITY,help="Only BankTiles: reject default or explicit original dense fallback")
    parser.add_argument("--telemetry",action="store_true",help="Explicit optional progress observation flag in proposed actual train command only; never smoke")
    parser.add_argument("--health-run",help="Also verify durable saved run receipt, not process monitoring")
    parser.add_argument("--health-only",metavar="RUN",help="Fast durable receipt/bytes check only; no source/data/resource load or launch command")
    parser.add_argument("--runtime-root",type=Path,help="Explicit original Windows sibling project with verified existing .win; no install or relocation")
    parser.add_argument("--vram-budget-mib",type=int,default=6144)
    a=parser.parse_args()
    if not sys.flags.dont_write_bytecode:parser.error("Use the explicit -B read-only launch; no Python cache writes")
    try:
        if a.health_only is not None:
            if a.resume or a.warm_start or a.health_run or a.objectives is not None or a.rank_profile is not None or a.telemetry or a.runtime_root is not None or a.train_backend is not None or a.stripe_tile is not None or a.bank_tile is not None or a.bank_ambiguity is not None:
                raise ValueError("--health-only cannot be combined with run plan flags")
            result=health_report(ROOT,a.health_only,a.deadline)
            print(json.dumps(result,ensure_ascii=False,indent=2))
            raise SystemExit(0 if result["state"]=="RECEIPT_VERIFIED" else 2)
        result=inspect(ROOT,stage=a.stage,device=a.device,run=a.run,deadline=a.deadline,
                       manifest_path=a.patch_manifest,manifest_sha=a.manifest_sha,steps=a.steps,
                       resume=a.resume,warm_start=a.warm_start,health_run=a.health_run,objectives=a.objectives,rank_profile=a.rank_profile,telemetry=a.telemetry,vram_mib=a.vram_budget_mib,runtime_root=a.runtime_root,train_backend=a.train_backend,stripe_tile=a.stripe_tile,bank_tile=a.bank_tile,bank_ambiguity=a.bank_ambiguity)
    except (OSError,ValueError,TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result,ensure_ascii=False,indent=2))
    raise SystemExit(0 if result["selected_state"]=="READY_FOR_FUNCTIONAL_SMOKE_ONLY" else 2)


if __name__=="__main__":main()

"""Integrity verifier for additive RC: current release SHA supplied independently."""
import hashlib,json,re
from pathlib import Path
from .release_stage import read_ordinary,ordinary,names_check

BASELINE="5cbc0c65ae0d83b8a4dbb5ed70b15f1e56e06b15ecff807efd80d3cdbc9a587d"
BASELINE_MANIFEST="2be48212be10718fdcea7199a8180a98285e1443ffd834424ad72c75b3ff5d7b"
BASELINE_RELEASE_MANIFEST="9b4a0d572b35b7aa28b1105503406e9b697abd5522dd486ec3f3d462e26362e4"
ROOT=Path(__file__).resolve().parents[1]
def sha64(s):return type(s) is str and re.fullmatch(r"[0-9a-f]{64}",s) is not None
def unique(items):
    result={}
    for k,v in items:
        if k in result:raise ValueError("Duplicate manifest key")
        result[k]=v
    return result
def hash_bytes(raw):return hashlib.sha256(raw).hexdigest()
def verify_source(expected):
    if not sha64(expected):
        raise ValueError("Independently supplied lowercase SHA-256 is required")
    raw=read_ordinary(ROOT/"PRODUCTION_RC_MANIFEST.json",1024**2)
    if hash_bytes(raw)!=expected:raise ValueError("RC manifest SHA mismatch")
    data=json.loads(raw,object_pairs_hook=unique)
    if type(data) is not dict or set(data)!={"schema","baseline_zip_sha256","baseline_files","files"} or data["schema"]!="motegpt-production-rc-v1" or data["baseline_zip_sha256"]!=BASELINE:
        raise ValueError("Unexpected RC manifest contract")
    base=data["baseline_files"];files=data["files"]
    if type(base) is not dict or type(files) is not dict or len(base)!=370 or not 370<len(files)<=430 or any(not sha64(x) for x in files.values()):
        raise ValueError("Incomplete RC source manifest")
    names_check(list(files)+["PRODUCTION_RC_MANIFEST.json"])
    if any(files.get(k)!=v for k,v in base.items()) or (base.get("NEXUS_PATCH_MANIFEST.json")!=BASELINE_MANIFEST or base.get("RELEASE_SOURCE_MANIFEST.json")!=BASELINE_RELEASE_MANIFEST):
        raise ValueError("RC changed an archived source")
    for name,pin in files.items():
        path=ROOT/name
        if hash_bytes(read_ordinary(path,4*1024**2,allow_empty=True))!=pin:
            raise ValueError("Source file hash mismatch: "+name)
    # Reject injected Python code alongside trusted imports. Non-source local
    # run assets can exist in the known weight/data/output directories.
    permitted=set(files)|{"PRODUCTION_RC_MANIFEST.json"}
    for dirname in (ROOT,ROOT/"nexus",ROOT/"nexus_state",ROOT/"v2",ROOT/"v25",ROOT/"v3",ROOT/"motegpt_micro",ROOT/"motegpt_bridge"):
        ordinary(dirname,directory=True)
        for p in dirname.iterdir():
            if p.suffix.lower() in {".py",".pyd",".so",".pyc"} and p.relative_to(ROOT).as_posix() not in permitted:
                raise ValueError("Unexpected executable source: "+p.name)
    return {"state":"RC_SOURCE_VERIFIED","files":len(files),"archive_files":len(base),"manifest":expected}
if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--manifest-sha",required=True)
    arg=parser.parse_args()
    print(json.dumps(verify_source(arg.manifest_sha),sort_keys=True))

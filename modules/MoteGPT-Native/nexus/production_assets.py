"""RC-local verified asset plan/copy; no inference/training and no old run reads."""
from pathlib import Path
from datetime import datetime,timedelta,timezone
import argparse,json,shutil
from . import asset_stage as assets
from .production_source import ROOT,verify_source
from . import preflight as pre

def stop_guard(root,deadline):
    end=datetime.fromisoformat(deadline)
    if end.tzinfo is None or end<=datetime.now(timezone.utc)+timedelta(minutes=2):
        raise ValueError("Require a future ISO deadline including timezone, with at least two minutes reserve")
    def stop():
        if datetime.now(timezone.utc)>=end-timedelta(minutes=2):return True
        for name in ("RC_ASSET_STOP","ASSET_TRANSFER_STOP"):
            try:(root/name).lstat()
            except FileNotFoundError:continue
            return True
        return False
    return stop

def plan(root,original,manifest_sha,deadline):
    root,original=assets.roots(root,original)
    verify_source(manifest_sha)
    stop=stop_guard(root,deadline)
    assets.check_stop(stop)
    assets.verify_tokenizer(root,pre.PINS,stop)
    source={}; targets={}; missing=0
    for name,spec in assets.specs().items():
        src,_=assets.asset_path(original,name)
        record=assets.scan(src,spec,stop)
        source[name]=record
        dst,exists=assets.asset_path(root,name,missing_ok=True)
        if exists:
            result=assets.scan(dst,spec,stop,expected=record["sha256"])
            if result["identity"][:2]==record["identity"][:2]:
                raise ValueError("Destination is not independent: "+name)
            targets[name]={"state":"identical","record":result}
        else:
            targets[name]={"state":"missing"}
            missing+=record["bytes"]
    if shutil.disk_usage(root).free<missing+assets.RESERVE:raise OSError("Insufficient independent staging disk reserve")
    core={"schema":"motegpt-rc-assets-v1","manifest_sha":manifest_sha,"deadline":deadline,
          "source_root":str(original),"dest_root":str(root),
          "source_identity":assets.root_identity(original),"dest_identity":assets.root_identity(root),
          "source":source,"targets":targets}
    return {"state":"COPY_PLAN" if missing else "ASSETS_VERIFIED","copy_bytes":missing,
            "plan_sha":assets.digest(core),"plan":core}

def apply(root,original,manifest_sha,deadline,plan_sha):
    initial=plan(root,original,manifest_sha,deadline)
    if initial["plan_sha"]!=plan_sha:raise ValueError("Current plan differs; no writes")
    core=initial["plan"]
    stop=stop_guard(root,deadline)
    root,original=assets.roots(root,original)
    def verify():
        assets.check_stop(stop)
        if (assets.root_identity(original)!=core["source_identity"] or assets.root_identity(root)!=core["dest_identity"]):
            raise ValueError("Source/destination root changed")
    published=[]
    for name,spec in assets.specs().items():
        verify()
        if core["targets"][name]["state"]=="identical":continue
        record=core["source"][name]
        src,_=assets.asset_path(original,name)
        dst,exists=assets.asset_path(root,name,missing_ok=True)
        if exists:raise FileExistsError("Destination appeared; preserve "+name)
        if shutil.disk_usage(root).free<record["bytes"]+assets.RESERVE:raise OSError("Disk reserve changed")
        dst=assets._prepare_parent(root,name)
        def writer(f):return assets.scan(src,spec,stop,expected=record["sha256"],identity=record["identity"],sink=f)
        def precommit():
            verify()
            if assets.file_identity(src.lstat())!=record["identity"]:
                raise ValueError("Source changed immediately before publication")
        if assets._publish(dst,writer,stop,precommit=precommit)!=record:raise ValueError("Source evidence changed")
        published.append(name)
    final=plan(root,original,manifest_sha,deadline)
    if final["state"]!="ASSETS_VERIFIED" or final["plan"]["source"]!=core["source"]:
        raise ValueError("Final verification differs; preserve independent files, rerun plan")
    return {"state":"ASSETS_VERIFIED","published":published,"copy_bytes":initial["copy_bytes"],"scope":"No training launched"}

def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--original",required=True,type=Path,help="Existing canonical MoteGPT sibling directory")
    p.add_argument("--manifest-sha",required=True)
    p.add_argument("--deadline",required=True)
    p.add_argument("--copy",action="store_true")
    p.add_argument("--plan-sha")
    a=p.parse_args()
    if a.copy!=bool(a.plan_sha):p.error("--copy and exact --plan-sha must accompany each other")
    try:
        result=apply(ROOT,a.original,a.manifest_sha,a.deadline,a.plan_sha) if a.copy else plan(ROOT,a.original,a.manifest_sha,a.deadline)
    except (OSError,ValueError,TypeError,KeyError,RuntimeError) as exc:p.error(str(exc))
    print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
if __name__=="__main__":main()

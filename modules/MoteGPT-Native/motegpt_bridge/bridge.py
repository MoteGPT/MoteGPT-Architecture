"""MoteGPT local control plane. Launch a verified script with Python -I -B."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import secrets
import signal
import stat
import subprocess
import sys
import threading
import time

HERE = Path(__file__).resolve()
ROOT = HERE.parent.parent
VERSION = "2026-07-28"
PREFIX = "io.modelcontextprotocol/"
LINE = 65536
OUTPUT = 32768
PIN = re.compile(r"[0-9a-f]{64}\Z")
RUN = re.compile(r"mcp_[0-9a-f]{16}\Z")
NATIVE_RUN = re.compile(r"mcp_native_[0-9a-f]{16}\Z")
B = "5cbc0c65ae0d83b8a4dbb5ed70b15f1e56e06b15ecff807efd80d3cdbc9a587d"
IDENTITY = {"name":"MoteGPT-local","version":"1.0.0"}
VARIANTS = ("transformer","mote-hybrid")
MODES = ("head","lora","qlora")
class Refused(ValueError):
    """Expected local operational refusal, not RPC syntax failure."""

def unique(pairs):
    out = {}
    for k,v in pairs:
        if k in out: raise ValueError("duplicate JSON key")
        out[k]=v
    return out

def decode(raw):
    def bad(_): raise ValueError("invalid number")
    return json.loads(raw, object_pairs_hook=unique, parse_constant=bad)

def compact(obj):
    return json.dumps(obj, separators=(",",":"), ensure_ascii=True, allow_nan=False)

def regular(path, directory=False):
    st = path.lstat()
    if getattr(st,"st_file_attributes",0)&0x400 or not (stat.S_ISDIR(st.st_mode) if directory else stat.S_ISREG(st.st_mode) and st.st_nlink==1):
        raise Refused("non-ordinary release path")
    return st

def relative(name):
    if not isinstance(name,str) or not re.fullmatch(r"[a-zA-Z0-9_.\-/]+",name) or not name:
        raise Refused("invalid manifest path")
    p=PurePosixPath(name)
    if p.is_absolute() or any(piece in {"",".",".."} for piece in name.split("/")): raise Refused("invalid manifest path")
    out=ROOT
    for piece in p.parts[:-1]:
        out=out/piece
        regular(out,True)
    return out/p.parts[-1]

def read_file(path, cap):
    st=regular(path)
    if st.st_size>cap: raise Refused("release file too large")
    with path.open("rb") as f:
        opened=os.fstat(f.fileno())
        if not os.path.samestat(st, opened): raise Refused("release file changed")
        raw=f.read(cap+1)
        if len(raw)!=st.st_size or len(raw)>cap or (os.fstat(f.fileno()).st_size,os.fstat(f.fileno()).st_mtime_ns,os.fstat(f.fileno()).st_ctime_ns)!=(opened.st_size,opened.st_mtime_ns,opened.st_ctime_ns): raise Refused("release file changed")
    return raw

def source(pin):
    if not isinstance(pin,str) or not PIN.fullmatch(pin): raise Refused("expected independent SHA-256")
    raw=read_file(ROOT/"PRODUCTION_RC_MANIFEST.json",1024*1024)
    if hashlib.sha256(raw).hexdigest()!=pin: raise Refused("wrong release manifest SHA-256")
    m=decode(raw)
    if type(m) is not dict or set(m)!={"schema","baseline_zip_sha256","baseline_files","files"} or m["schema"]!="motegpt-production-rc-v1" or m["baseline_zip_sha256"]!=B: raise Refused("unexpected manifest")
    files=m["files"]; old=m["baseline_files"]
    if type(files) is not dict or not 383<=len(files)<=430 or type(old) is not dict or len(old)!=370 or any(files.get(k)!=v for k,v in old.items()): raise Refused("incomplete or inconsistent source manifest")
    if files.get("motegpt_bridge/bridge.py") is None: raise Refused("integrated manifest does not cover this bridge")
    if any(not isinstance(d,str) or not PIN.fullmatch(d) for d in files.values()): raise Refused("invalid manifest digest")
    for name,digest in files.items():
        data=read_file(relative(name),4*1024*1024)
        if hashlib.sha256(data).hexdigest()!=digest: raise Refused("source hash mismatch: "+name)
    # Match the native flat import-directory checks; extra modules may shadow expected code.
    for folder in ("","nexus","nexus_state","v2","v25","v3","motegpt_micro","motegpt_bridge"):
        base=ROOT/folder
        if folder=="motegpt_micro" and not any(k.startswith(folder+"/") for k in files): continue
        regular(base,True)
        for ent in base.iterdir():
            if ent.suffix.lower() in {".py",".pyc",".pyd",".so"} and ent.relative_to(ROOT).as_posix() not in files: raise Refused("extra source in import directory")
    return {"state":"verified","files":len(files),"archived_files":len(old),"manifest_sha256":pin}

def schema(**fields):
    return {"type":"object","properties":fields,"required":list(fields),"additionalProperties":False}
def enum(values): return {"type":"string","enum":list(values)}
TOOLS = {
    "verify":("Hash every source listed in the independently pinned integrated manifest.",schema()),
    "status":("Report local control-plane state and available execution policy; not GPU telemetry.",schema()),
    "plan_native":("Create a manual Pilot20 command only; never launches training, resumes or writes STOP.",schema(action=enum(("smoke","train","resume","stop")),mode=enum(MODES),device=enum(("cpu","cuda")))),
    "test":("Run the fixed CPU-only RC corpus-admission regression suite on synthetic inputs.",schema()),
    "train_micro":("Opt-in: train one isolated quick CPU model on a fixed bounded profile; never overwrites.",schema(variant=enum(VARIANTS),seed={"type":"integer","minimum":1,"maximum":999999},threads={"type":"integer","minimum":1,"maximum":4})),
    "inspect_micro":("Inspect a bridge-created micro run by opaque ID, without accepting a path.",schema(run={"type":"string","pattern":"^mcp_[0-9a-f]{16}$"})),
    "native_status":("Read the one native CPU run owned by this server; report durable progress separately from active state.",schema()),
    "train_native_cpu":("Explicit opt-in: start one new real pinned native CPU run, at most two steps, no GPU or fixture fallback.",schema(mode=enum(MODES))),
    "resume_native_cpu":("Explicit opt-in: resume this server's completed two-step run to four steps; no setting or run substitution.",schema(run={"type":"string","pattern":"^mcp_native_[0-9a-f]{16}$"})),
    "stop_native_cpu":("Ask only this server's active native CPU run to stop; no arbitrary process/path.",schema(run={"type":"string","pattern":"^mcp_native_[0-9a-f]{16}$"})),

}

def validate(name,args):
    if type(name) is not str or name not in TOOLS or type(args) is not dict: raise ValueError("unknown tool or invalid arguments")
    props=TOOLS[name][1]["properties"]
    if set(args)!=set(props): raise ValueError("arguments must match input schema")
    for k,s in props.items():
        v=args[k]
        if s["type"]=="string":
            if type(v) is not str or ("enum" in s and v not in s["enum"]) or ("pattern" in s and not re.fullmatch(s["pattern"],v)): raise ValueError("invalid "+k)
        elif type(v) is not int or not s["minimum"]<=v<=s["maximum"]: raise ValueError("invalid "+k)

def plan(pin,action,mode,device):
    run="rc_"+mode+"_"+("smoke" if action=="smoke" else "01")
    stop="nexus/production_rc_v2/runs/"+run+"/STOP"
    if action=="stop": return {"executed":False,"action":"create_empty_STOP_if_run_exists","relative_path":stop,"powershell":"if ((Test-Path -LiteralPath '"+stop.rsplit("/",1)[0]+"' -PathType Container) -and !(Test-Path -LiteralPath '"+stop+"')) { New-Item -ItemType File -Path '"+stop+"' -ErrorAction Stop }","note":"Use only after confirming the run's identity; no process is killed."}
    from datetime import datetime,timezone,timedelta
    end=(datetime.now(timezone.utc)+timedelta(minutes=15)).isoformat(timespec="seconds")
    cmd=[sys.executable,"-E","-s","-B","-X","utf8","-m","nexus.train_rc","--manifest-sha",pin,"--run",run,"--mode",mode,"--device",device,"--threads","2","--batch","1","--microbatch","1","--context","256","--query-chunk","16","--token-budget","256","--vram-budget-mib","4096","--hidden-cache-mib","0","--deadline",end]
    cmd += ["--smoke"] if action=="smoke" else ["--max-steps","2"] if action=="train" else ["--max-steps","4","--resume"]
    return {"executed":False,"cwd":str(ROOT),"argv":cmd,"preconditions":["Verify pinned assets and device separately.","Use a fresh run for train, or its verified checkpoint for resume.","Check the GPU is idle and the quiet-hours limit before any CUDA command."],"stop_path":None if action=="smoke" else stop}

def child_guard():
    # A dedicated pipe, not OpenCode stdin: EOF means ONLY our supervisor is gone.
    def watch():
        os.read(0,1)
        os._exit(79)
    threading.Thread(target=watch,daemon=True).start()
    # Workers run known single-process Python/Torch profiles; no descendants.
    def audit(event,_args):
        if event in {"subprocess.Popen","os.system","os.fork","os.forkpty","os.posix_spawn","os.spawn","os.exec","socket.connect","socket.bind"}: raise PermissionError("worker requested a disallowed operation")
    sys.addaudithook(audit)

def work(pin, name,args):
    child_guard()
    source(pin)
    os.chdir(ROOT)
    # Do not place an entire project at the head of sys.path. Load only the named
    # package from its verified tree; torch/numpy come from the chosen interpreter.
    import importlib.util
    pkg="nexus" if name in ("test","train_native_cpu","resume_native_cpu") else "motegpt_micro"
    metadata=decode(read_file(ROOT/"PRODUCTION_RC_MANIFEST.json",1024*1024))
    if pkg+"/__init__.py" not in metadata["files"]: raise Refused("package outside release manifest")
    directory=ROOT/pkg
    spec=importlib.util.spec_from_file_location(pkg,directory/"__init__.py",submodule_search_locations=[str(directory)])
    mod=importlib.util.module_from_spec(spec);sys.modules[pkg]=mod;spec.loader.exec_module(mod)
    if name=="test":
        import unittest
        suite=unittest.defaultTestLoader.loadTestsFromName("nexus.test_production_data")
        result=unittest.TextTestRunner(verbosity=1,stream=sys.stderr).run(suite)
        if not result.wasSuccessful(): raise Refused("RC corpus regression suite failed")
        print(compact({"suite":"nexus.test_production_data","tests":result.testsRun,"passed":True}))
        return
    if name in ("train_native_cpu","resume_native_cpu"):
        mode,run=args
        if mode not in MODES or not NATIVE_RUN.fullmatch(run):raise Refused("bad native mode/run")
        if "nexus/train_rc.py" not in metadata["files"]:raise Refused("native trainer not covered by manifest")
        path=native_path(run,exists=(name=="resume_native_cpu"))
        if name=="train_native_cpu" and (path.exists() or path.is_symlink()):raise Refused("native run collision")
        if name=="resume_native_cpu":
            receipt=native_receipt(pin,run,verify=True)
            if receipt.get("step")!=2 or receipt.get("mode")!=mode or receipt.get("stop_requested"):
                raise Refused("native resume requires exact verified two-step checkpoint and no STOP")
        from datetime import datetime,timezone,timedelta
        end=(datetime.now(timezone.utc)+timedelta(minutes=5)).isoformat(timespec="seconds")
        command=["--manifest-sha",pin,"--run",run,"--mode",mode,"--device","cpu","--threads","2","--batch","1","--microbatch","1","--context","256","--query-chunk","16","--token-budget","256","--hidden-cache-mib","0","--deadline",end,"--max-steps","2" if name=="train_native_cpu" else "4"]
        if name=="resume_native_cpu":command+=["--resume"]
        import runpy
        sys.argv=["nexus.train_rc",*command]
        runpy.run_module("nexus.train_rc",run_name="__main__")
        return
    if not {"motegpt_micro/__init__.py","motegpt_micro/cli.py"}.issubset(metadata["files"]): raise Refused("micro CLI not covered by manifest")
    if name=="train_micro":
        variant,seed,threads,run=args
        validate(name,{"variant":variant,"seed":int(seed),"threads":int(threads)})
        if not RUN.fullmatch(run): raise Refused("bad generated run ID")
        command=["train","--preset","quick","--run",run,"--variant",variant,"--seed",seed,"--threads",threads]
    else:
        run=args[0];validate("inspect_micro",{"run":run})
        command=["inspect","--run",run]
    # Bind run IDs to this package's ordinary fixed output root, no symlinks/reparse.
    base=ROOT/"micro_runs"
    if base.exists() or base.is_symlink(): regular(base,True)
    if name=="train_micro":
        if (base/run).exists() or (base/run).is_symlink(): raise Refused("run exists")
    else:
        regular(base/run,True)
        # Inspect reads a fixed metadata file only, not a user-selected checkpoint.
        for entry in (base/run).iterdir(): regular(entry)
    import runpy
    sys.argv=["motegpt_micro.cli",*command]
    runpy.run_module("motegpt_micro.cli",run_name="__main__")

def worker(pin,name,args,timeout,cancel=None):
    flags={"start_new_session":True} if os.name=="posix" else {}
    env=os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",TOKENIZERS_PARALLELISM="false",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    p=subprocess.Popen([sys.executable,"-I","-B",str(HERE),"--manifest-sha",pin,"_worker",name,*args],cwd=ROOT,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,**flags)
    failed=threading.Event()
    streams=[bytearray(),bytearray()]
    def drain(fd,out):
        try:
            while True:
                b=os.read(fd.fileno(),4096)
                if not b: return
                if len(out)+len(b)>OUTPUT:
                    failed.set()
                    return
                out.extend(b)
        except OSError: return
    readers=[threading.Thread(target=drain,args=(fd,out),daemon=True) for fd,out in zip((p.stdout,p.stderr),streams)]
    try:
        for t in readers:t.start()
        until=time.monotonic()+timeout
        while p.poll() is None:
            if cancel is not None and cancel.is_set(): raise Refused("request cancelled")
            if failed.is_set(): raise Refused("worker output exceeded cap")
            if time.monotonic()>until: raise Refused("worker deadline reached")
            time.sleep(.025)
        for t in readers:t.join(1)
        if failed.is_set(): raise Refused("worker output exceeded cap")
        if p.returncode!=0: raise Refused("fixed worker failed (exit %d): %s"%(p.returncode,streams[1].decode("utf-8","replace")[-512:].strip()))
        return streams[0].decode("utf-8","strict").strip()
    finally:
        if p.poll() is None:
            if os.name=="posix":
                try: os.killpg(p.pid,signal.SIGKILL)
                except ProcessLookupError: pass
            else: p.kill()
        p.wait()
        for fd in (p.stdin,p.stdout,p.stderr): fd.close()
        for t in readers:
            if t.ident is not None:t.join(1)

def native_path(run,exists=False):
    if type(run) is not str or not NATIVE_RUN.fullmatch(run):raise Refused("invalid owned native run")
    base=ROOT
    for part in ("nexus","production_rc_v2","runs",run):
        base=base/part
        try:regular(base,True)
        except FileNotFoundError:
            if exists:raise Refused("native run directory absent")
    if base.resolve()!=base:raise Refused("linked native run")
    return base

def native_receipt(pin,run,verify=False):
    path=native_path(run)
    out={"run":run,"durable_step":None,"step":None,"targets":None,"checkpoint_verified":False,"stop_requested":False}
    st=path/"STOP"
    if st.exists() or st.is_symlink():
        regular(st);out["stop_requested"]=True
    q=path/"latest.json"
    if not q.exists() and not q.is_symlink():return out
    data=decode(read_file(q,1024*1024))
    cfg=data.get("training") if type(data) is dict else None
    if type(cfg) is not dict or cfg.get("rc_manifest")!=pin or cfg.get("checkpoint_contract")!="motegpt-rc-adamw-v2" or type(data.get("step")) is not int or data["step"]<1 or type(data.get("targets")) is not int or data["targets"]<1 or type(data.get("slot")) is not int or data["slot"] not in (0,1) or type(data.get("sha256")) is not str or not PIN.fullmatch(data["sha256"]):
        raise Refused("native receipt invalid/foreign")
    mode=cfg.get("peft",{}).get("mode")
    if mode not in MODES:raise Refused("native receipt mode invalid")
    out.update(step=data["step"],targets=data["targets"],mode=mode,sha256=data["sha256"])
    if verify:
        weight=path/("adapter-%d.pt"%data["slot"]);before=regular(weight)
        if not 0<before.st_size<=256*1024**2:raise Refused("native checkpoint size invalid")
        h=hashlib.sha256()
        with weight.open("rb") as f:
            opened=os.fstat(f.fileno())
            if not os.path.samestat(opened,before):raise Refused("native checkpoint changed")
            while chunk:=f.read(1024*1024):h.update(chunk)
            after=os.fstat(f.fileno())
            if (opened.st_size,opened.st_mtime_ns,opened.st_ctime_ns)!=(after.st_size,after.st_mtime_ns,after.st_ctime_ns):raise Refused("native checkpoint changed")
        if h.hexdigest()!=data["sha256"]:raise Refused("native checkpoint hash mismatch")
        if decode(read_file(q,1024*1024))!=data:raise Refused("native receipt changed during hash")
        out.update(checkpoint_verified=True,durable_step=data["step"])
    return out

class Service:
    def __init__(self,pin,enable,enable_native=False):
        self.pin=pin; self.enable=enable; self.trained=False
        self.enable_native=enable_native; self.native_used=False;self.native_resumed=False
        self.native=None; self.native_cancel=None;self.native_lock=threading.RLock()
    def native_status(self):
        with self.native_lock:
            cur=dict(self.native) if self.native else None
        if cur is None:return {"state":"no_owned_run","enabled":self.enable_native}
        receipt=native_receipt(self.pin,cur["run"],verify=False)
        return {**cur,**receipt,"enabled":self.enable_native,
                "last_verified_matches_observed":bool(cur.get("verified_step") is not None and
                     receipt.get("step")==cur.get("verified_step") and receipt.get("sha256")==cur.get("verified_sha")),
                "note":"Receipt fields are observed. last_verified_matches_observed identifies a previous full SHA verification, not a fresh hash."}
    def native_action(self,name,args,cancel):
        if not self.enable_native:raise Refused("native CPU training is disabled; opt in at server startup")
        with self.native_lock:
            if name=="train_native_cpu":
                if self.native_used:raise Refused("one native start per server lifetime")
                run="mcp_native_"+secrets.token_hex(8);mode=args["mode"]
                if native_path(run).exists():raise Refused("native run collision")
                self.native_used=True
            else:
                run=args["run"]
                if self.native_resumed or not self.native or self.native["run"]!=run or self.native["state"]!="completed":
                    raise Refused("resume only owned completed run, once per server")
                receipt=native_receipt(self.pin,run,verify=True)
                if receipt["step"]!=2 or receipt["stop_requested"]:raise Refused("expected verified two-step checkpoint without STOP")
                mode=receipt["mode"];self.native_resumed=True
            ev=cancel if cancel is not None else threading.Event()
            self.native_cancel=ev
            self.native={"run":run,"mode":mode,"state":"running","requested_steps":2 if name=="train_native_cpu" else 4}
        try:
            # 180 s wall cap; real assets are admitted by the unchanged native trainer.
            worker(self.pin,name,[mode,run],180,ev)
            receipt=native_receipt(self.pin,run,verify=True)
            if receipt.get("step")!=self.native["requested_steps"] or not receipt["checkpoint_verified"]:
                raise Refused("native worker did not reach a verified requested checkpoint")
            with self.native_lock:self.native.update(state="completed",verified_step=receipt["step"],verified_sha=receipt["sha256"])
            return {"state":"completed",**receipt}
        except (ValueError,OSError,RuntimeError) as exc:
            with self.native_lock:self.native.update(state="stopped_or_refused",reason=str(exc)[:512])
            raise
        finally:
            with self.native_lock:self.native_cancel=None
    def native_stop(self,run):
        if not self.enable_native:raise Refused("native management is disabled")
        with self.native_lock:
            if not self.native or self.native["run"]!=run or self.native["state"]!="running":raise Refused("not an active owned native run")
            path=native_path(run)
            if not path.exists():
                self.native_cancel.set()
                return {"run":run,"state":"cancellation_requested_before_run_directory"}
            path=native_path(run,exists=True);stop=path/"STOP"
            if stop.exists() or stop.is_symlink():
                regular(stop)
                return {"run":run,"state":"already_requested"}
            fd=os.open(stop,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
            os.close(fd)
            return {"run":run,"state":"stop_requested"}

    def call(self,name,args,cancel=None):
        validate(name,args)
        if name=="status": return {"protocol":VERSION,"native":"cpu_opt_in" if self.enable_native else "manual_plan_only","micro_training":"quick_once_per_server_process" if self.enable else "disabled","cpu_gpu_policy":"CPU-only worker; user GPU never launches through MCP","run_id_is_path":False}
        verified=source(self.pin)
        if name=="verify": return verified
        if name=="plan_native": return plan(self.pin,**args)
        if name=="test": return decode(worker(self.pin,name,[],60,cancel))
        if name=="native_status":return self.native_status()
        if name in ("train_native_cpu","resume_native_cpu"):return self.native_action(name,args,cancel)
        if name=="stop_native_cpu":return self.native_stop(args["run"])
        if name=="train_micro":
            if not self.enable or self.trained: raise Refused("micro training disabled or per-process budget consumed")
            self.trained=True
            run="mcp_"+secrets.token_hex(8)
            try: out=worker(self.pin,name,[args["variant"],str(args["seed"]),str(args["threads"]),run],120,cancel)
            except Refused as e: raise Refused("run "+run+": "+str(e)) from e
            return {"run":run,"preset":"quick","variant":args["variant"],"seed":args["seed"],"threads":args["threads"],"receipt":decode(out.splitlines()[-1])}
        return {"run":args["run"],"receipt":decode(worker(self.pin,name,[args["run"]],30,cancel))}

def rpc(service,message,cancel=None):
    def error(code,txt,data=None):
        e={"code":code,"message":txt}
        if data is not None:e["data"]=data
        return {"jsonrpc":"2.0","id":ident,"error":e}
    ident=None
    if type(message) is not dict or message.get("jsonrpc")!="2.0" or type(message.get("method")) is not str: return error(-32600,"Invalid request")
    if "id" not in message: return None  # JSON-RPC notifications do not receive responses or execute calls.
    if type(message["id"]) not in (str,int): return error(-32600,"Invalid request id")
    ident=message["id"];method=message["method"];p=message.get("params",{})
    if method=="initialize": return error(-32601,"Legacy initialize is not supported; use server/discover and MCP "+VERSION)
    if type(p) is not dict:return error(-32602,"Invalid params")
    meta=p.get("_meta",{})
    if type(meta) is not dict:return error(-32602,"Invalid request metadata")
    v=meta.get(PREFIX+"protocolVersion")
    if not isinstance(v,str):return error(-32602,"Missing protocol version")
    if v!=VERSION:return error(-32022,"Unsupported protocol version",{"supported":[VERSION],"requested":v})
    info=meta.get(PREFIX+"clientInfo")
    if PREFIX+"clientInfo" in meta and (type(info) is not dict or not all(type(info.get(k)) is str and info[k] for k in ("name","version"))):return error(-32602,"Invalid clientInfo")
    if type(meta.get(PREFIX+"clientCapabilities")) is not dict:return error(-32602,"Missing clientCapabilities")
    body={k:v for k,v in p.items() if k!="_meta"}
    def result(**fields):return {"jsonrpc":"2.0","id":ident,"result":{"resultType":"complete","_meta":{PREFIX+"serverInfo":IDENTITY},**fields}}
    if method=="server/discover":
        if body:return error(-32602,"Unexpected discovery parameters")
        return result(supportedVersions=[VERSION],capabilities={"tools":{}},ttlMs=0,cacheScope="private")
    if method=="tools/list":
        if body:return error(-32602,"No continuation cursor is available")
        return result(tools=[{"name":n,"description":d,"inputSchema":s} for n,(d,s) in sorted(TOOLS.items())],ttlMs=0,cacheScope="private")
    if method!="tools/call":return error(-32601,"Method not found")
    if set(body)-{"name","arguments"} or "name" not in body:return error(-32602,"Invalid tool request")
    name=body["name"];args=body.get("arguments",{})
    if type(name) is not str or name not in TOOLS:return error(-32602,"Unknown tool")
    try:
        answer=service.call(name,args,cancel)
        return result(content=[{"type":"text","text":compact(answer)}],isError=False)
    except (ValueError,OSError,RuntimeError) as e:
        return result(content=[{"type":"text","text":str(e)[:1000]}],isError=True)

class LegacyWire:
    """Explicit handshake-era adapter. Modern 2026-07-28 path remains separate."""
    VERSION="2025-11-25"
    def __init__(self,service):
        self.service=service;self.pending=False;self.ready=False
    def rpc(self,message,cancel=None):
        ident=message.get("id") if type(message) is dict else None
        def error(code,txt):
            return {"jsonrpc":"2.0","id":ident,"error":{"code":code,"message":txt}}
        def answer(value):
            return {"jsonrpc":"2.0","id":ident,"result":value}
        if type(message) is not dict or message.get("jsonrpc")!="2.0" or type(message.get("method")) is not str:
            return error(-32600,"Invalid request")
        method=message["method"];p=message.get("params",{})
        if "id" not in message:
            if method=="notifications/initialized" and self.pending:self.ready=True
            return None
        if type(ident) not in (str,int) or type(p) is not dict:return error(-32602,"Invalid request/parameters")
        if method=="initialize":
            if self.pending:return error(-32600,"Already initialized")
            info=p.get("clientInfo")
            if type(p.get("protocolVersion")) is not str or type(p.get("capabilities")) is not dict or type(info) is not dict or not all(type(info.get(k)) is str and info[k] for k in ("name","version")):
                return error(-32602,"Invalid initialize parameters")
            self.pending=True
            return answer({"protocolVersion":self.VERSION,"capabilities":{"tools":{}},"serverInfo":IDENTITY})
        if method=="server/discover":return error(-32601,"Explicit legacy stdio endpoint")
        if not self.ready:return error(-32600,"Not initialized")
        if method=="ping":return answer({})
        if method not in ("tools/list","tools/call"):return error(-32601,"Method not found")
        body={k:v for k,v in p.items() if k!="_meta"}
        if method=="tools/list" and body.get("cursor") is None:body.pop("cursor",None)
        body["_meta"]={PREFIX+"protocolVersion":VERSION,PREFIX+"clientCapabilities":{}}
        r=rpc(self.service,{"jsonrpc":"2.0","id":ident,"method":method,"params":body},cancel)
        if r and "result" in r:
            r["result"]={k:v for k,v in r["result"].items() if k not in ("resultType","ttlMs","cacheScope","_meta")}
        return r

def serve(service,legacy=False):
    lock=threading.RLock()
    wire=LegacyWire(service) if legacy else None
    def dispatch(msg,ev=None):return wire.rpc(msg,ev) if wire is not None else rpc(service,msg,ev)
    active={}
    jobs=[]
    def emit(msg):
        with lock:
            sys.stdout.write(compact(msg)+"\n")
            sys.stdout.flush()
    def task(msg,ev):
        key=msg["id"]
        try:
            answer=dispatch(msg,ev)
            with lock:
                if not ev.is_set() and answer is not None:emit(answer)
        finally:
            with lock:active.pop(key,None)
    try:
        while True:
            line=sys.stdin.buffer.readline(LINE+1)
            if not line:break
            if len(line)>LINE:
                emit({"jsonrpc":"2.0","id":None,"error":{"code":-32700,"message":"frame too large; closing"}})
                break
            try:
                msg=decode(line.decode("utf-8","strict"))
                if type(msg) is dict and msg.get("jsonrpc")=="2.0" and "id" not in msg and msg.get("method")=="notifications/cancelled":
                    body=msg.get("params")
                    key=body.get("requestId") if type(body) is dict else None
                    if type(key) in (str,int):
                        with lock:
                            if key in active:active[key].set()
                    continue
                if type(msg) is dict and msg.get("method")=="tools/call" and type(msg.get("params")) is dict and msg["params"].get("name") in ("test","inspect_micro","train_micro","train_native_cpu","resume_native_cpu") and type(msg.get("id")) in (str,int):
                    with lock:
                        if active:
                            emit({"jsonrpc":"2.0","id":msg["id"],"error":{"code":-32603,"message":"CPU worker is busy; retry after completion"}})
                        else:
                            ev=threading.Event()
                            active[msg["id"]]=ev
                            jobs[:]=[t for t in jobs if t.is_alive()]
                            t=threading.Thread(target=task,args=(msg,ev))
                            jobs.append(t);t.start()
                    continue
                answer=dispatch(msg)
            except (ValueError,RecursionError): answer={"jsonrpc":"2.0","id":None,"error":{"code":-32700,"message":"Parse error"}}
            if answer is not None:emit(answer)
    finally:
        with lock:
            for ev in active.values():ev.set()
        for t in jobs:t.join()

def main():
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--manifest-sha",required=True)
    parser.add_argument("--allow-micro-train",action="store_true",help="enable at most one bounded quick CPU run per server lifetime")
    parser.add_argument("--allow-native-cpu",action="store_true",help="enable one new real pinned two-step native CPU run and one same-run resume; no GPU")
    parser.add_argument("--legacy-stdio",action="store_true",help="explicit handshake mode for 2025-11-25 clients")
    sub=parser.add_subparsers(dest="action",required=True)
    sub.add_parser("serve")
    cmd=sub.add_parser("call")
    cmd.add_argument("tool",choices=TOOLS)
    cmd.add_argument("arguments",nargs="?",default="{}",help="JSON object")
    workcmd=sub.add_parser("_worker",help=argparse.SUPPRESS)
    workcmd.add_argument("tool",choices=("test","train_micro","inspect_micro","train_native_cpu","resume_native_cpu"))
    workcmd.add_argument("args",nargs="*")
    ns=parser.parse_args()
    if not PIN.fullmatch(ns.manifest_sha):parser.error("expected a SHA-256 digest")
    if ns.action=="_worker":
        work(ns.manifest_sha,ns.tool,ns.args)
    else:
        s=Service(ns.manifest_sha,ns.allow_micro_train,ns.allow_native_cpu)
        if ns.action=="serve":serve(s,legacy=ns.legacy_stdio)
        else:print(json.dumps(s.call(ns.tool,decode(ns.arguments)),ensure_ascii=True,indent=2))
if __name__=="__main__":
    try: main()
    except (ValueError,OSError,RuntimeError) as exc:
        print("MoteGPT bridge:",str(exc)[:1000],file=sys.stderr)
        sys.exit(2)

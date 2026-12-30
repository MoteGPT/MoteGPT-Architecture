"""Optional bounded local training observations, never a checkpoint or scorer.

One exclusive append-only file per actual invocation, under its run lock.
Only already committed logical counters are observed; no row text/token IDs.
The hash chain detects accidental damage, not malicious local authorship.
"""
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
import time
import uuid
from . import preflight as backend_profiles

SCHEMA="nexus-training-telemetry-v1"
MAX_BYTES=16*1024**2
MAX_LINE=32768
MAX_SESSIONS=64
MAX_RECORDS=20000
MAX_SECONDS=366*24*3600
ZERO="0"*64
REPARSE=0x400
ID=re.compile(r"[a-f0-9]{32}")
NAME=re.compile(r"telemetry-([a-f0-9]{32})\.jsonl")
RUN=re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,47}")
FINISH_REASONS=("max_steps","corpus_exhausted","deadline","stop_file","step_cancelled","interrupted","interrupted_in_step","error","bank_guard_refused","bank_backward_refused")
COUNTERS=("real_targets","grounded_targets","state_targets","unique_real_rows","grounded_rows","state_rows","state_numeric_targets")
PROFILE_FIELDS={"mode","device","context","rank_profile","copy_policy","reader_policy","refine_limit","objective_kind","config_sha256","dataset_sha256","curriculum_recipe","fixture"}
START_FIELDS={"schema","kind","seq","prev_sha256","session_id","run","utc","pid","process_created","argv","argv_sha256","profile","start_step","start_targets","max_steps","deadline","durable","curriculum","sha256"}
EVENT_FIELDS={"schema","kind","seq","prev_sha256","session_id","utc","elapsed_seconds","active_seconds","step","targets","session_steps","session_targets","logical_input_tokens","last_loss","last_refine","last_rows","last_quiet_pacing","durable","curriculum","reason","sha256"}
BANK_EVENT_FIELDS={"bank_usage","bank_attempt"}
BANK_USAGE_FIELDS={"tiled_calls","fallback_calls","rejected_calls","ambiguous_rows","conditioning_rows"}

def bank_profile(header):
    p=header["profile"].get("training_backend")
    return p if type(p) is dict and p.get("name")==backend_profiles.BANK_BACKEND else None

def zero_bank_usage():
    return dict(tiled_calls=0,fallback_calls=0,rejected_calls=0,ambiguous_rows=0,conditioning_rows=0)

def bank_usage_contract(usage,profile,*,committed):
    if (type(usage) is not dict or set(usage)!=BANK_USAGE_FIELDS or any(not integer(usage[k]) for k in BANK_USAGE_FIELDS) or
        usage["fallback_calls"]+usage["rejected_calls"]>usage["ambiguous_rows"]+usage["conditioning_rows"] or
        (committed and (usage["rejected_calls"] or ((usage["fallback_calls"]==0)!=(usage["ambiguous_rows"]+usage["conditioning_rows"]==0)))) or (profile["ambiguity"]=="reject" and usage["fallback_calls"]) or
        (profile["ambiguity"]=="dense-fallback" and usage["rejected_calls"])):
        raise ValueError("Invalid BankTiles dispatch observations")


def canonical(x):return json.dumps(x,ensure_ascii=True,sort_keys=True,separators=(",",":"),allow_nan=False).encode("ascii")
def digest(x):return hashlib.sha256(canonical(x)).hexdigest()
def sha64(x):return type(x) is str and re.fullmatch(r"[0-9a-f]{64}",x) is not None
def integer(x,low=0,high=2**63-1):return type(x) is int and low<=x<=high
def number(x,low=0.):return type(x) is float and math.isfinite(x) and x>=low
def utc_now():return datetime.now(timezone.utc).isoformat()


def stamp(x):
    if type(x) is not str or len(x)>64:raise ValueError("Invalid telemetry timestamp")
    t=datetime.fromisoformat(x)
    if t.tzinfo is None:raise ValueError("Telemetry timestamp lacks timezone")
    return t


def _pairs(pairs):
    out={}
    for key,value in pairs:
        if key in out:raise ValueError("Duplicate JSON telemetry key")
        out[key]=value
    return out


def _constant(x):raise ValueError("Nonfinite JSON telemetry value")


def decode(blob):
    try:return json.loads(blob,object_pairs_hook=_pairs,parse_constant=_constant)
    except (RecursionError,OverflowError) as exc:raise ValueError("Excess JSON telemetry nesting/number") from exc


def seal(body):return dict(body,sha256=digest(body))


def valid_hash(record):
    try:return type(record) is dict and sha64(record.get("sha256")) and record["sha256"]==digest({k:v for k,v in record.items() if k!="sha256"})
    except (RecursionError,OverflowError,TypeError,ValueError):return False


def _safe_stat(st):
    return stat.S_ISREG(st.st_mode) and st.st_nlink==1 and not (getattr(st,"st_file_attributes",0)&REPARSE)


def _id(st):return st.st_dev,st.st_ino


def _check_stop(stop):
    if stop is not None and stop():raise TimeoutError("Telemetry read deadline reached")


def read_regular(path,cap,*,growing=False,head_only=False,stop=None):
    """One read-only, no-follow regular-file snapshot; active append allowed.

    Compare identity before reading. Header-only reads at most one bounded line.
    No arbitrary path scan, no file creation, no reading beyond initial size.
    """
    path=Path(path).absolute();_check_stop(stop)
    if path.resolve()!=path:raise ValueError("Unsafe linked telemetry/receipt path")
    initial=path.lstat()
    if not _safe_stat(initial) or initial.st_size>cap:raise ValueError("Unsafe or oversized telemetry/receipt file")
    fd=os.open(path,os.O_RDONLY|getattr(os,"O_BINARY",0)|getattr(os,"O_NOFOLLOW",0)|getattr(os,"O_NONBLOCK",0))
    try:
        first=os.fstat(fd)
        if not _safe_stat(first) or _id(initial)!=_id(first) or first.st_size>cap or (not growing and (initial.st_size!=first.st_size or initial.st_mtime_ns!=first.st_mtime_ns or initial.st_ctime_ns!=first.st_ctime_ns)):
            raise ValueError("Telemetry/receipt identity changed before read")
        left=min(first.st_size,MAX_LINE+1) if head_only else first.st_size
        parts=[]
        while left:
            _check_stop(stop)
            b=os.read(fd,min(left,128*1024))
            if not b:raise ValueError("Telemetry/receipt truncated while reading")
            parts.append(b);left-=len(b)
            if head_only and b"\n" in b:break
        data=b"".join(parts);after=os.fstat(fd);current=path.lstat()
        if (not _safe_stat(after) or not _safe_stat(current) or _id(first)!=_id(after) or _id(first)!=_id(current) or
            after.st_size<first.st_size or after.st_size>cap or (not growing and (after.st_size!=first.st_size or after.st_mtime_ns!=first.st_mtime_ns or after.st_ctime_ns!=first.st_ctime_ns))):
            raise ValueError("Telemetry/receipt changed during read")
        _check_stop(stop)
        return data
    finally:os.close(fd)


def durable_contract(d):
    if d is None:return
    if (type(d) is not dict or set(d)!={"step","targets","slot","sha256"} or not integer(d["step"],1,100000) or
        not integer(d["targets"],d["step"]) or not integer(d["slot"],0,1) or not sha64(d["sha256"])):
        raise ValueError("Invalid telemetry durable checkpoint reference")


def receipt_summary(path,stop=None):
    """Metadata only; callers may independently hash the checkpoint bytes."""
    p=Path(path)/"latest.json"
    if not p.exists() and not p.is_symlink():return None
    info=decode(read_regular(p,16*1024**2,stop=stop))
    d={k:info[k] for k in ("step","targets","slot","sha256")}
    durable_contract(d)
    return d


def curriculum_counts(sampler):
    if sampler is None:return None
    s=sampler.state;r=s.get("reasoning")
    return {"real_targets":s["real_targets"],"grounded_targets":s["synthetic_targets"],"state_targets":0 if r is None else r["targets"],
            "unique_real_rows":len(s["used_real"]),"grounded_rows":s["next_synth"],"state_rows":0 if r is None else r["next"],
            "state_numeric_targets":0 if r is None else r["numeric_targets"],"pending_mate":False if r is None else r["pending_width"] is not None}


def curriculum_contract(c,recipe):
    if recipe is None:
        if c is not None:raise ValueError("Unexpected telemetry curriculum counts")
        return
    if (type(c) is not dict or set(c)!=set(COUNTERS)|{"pending_mate"} or any(not integer(c[k]) for k in COUNTERS) or
        type(c["pending_mate"]) is not bool or c["real_targets"]<c["unique_real_rows"] or c["grounded_targets"]<c["grounded_rows"] or
        c["state_numeric_targets"]!=c["state_targets"]-2*c["state_rows"] or
        c["state_numeric_targets"]<c["state_rows"] or c["pending_mate"]!=bool(c["state_rows"]%2) or
        (recipe!="grounded-budget-v4-state-v1" and (c["state_targets"] or c["state_rows"] or c["state_numeric_targets"] or c["pending_mate"]))):
        raise ValueError("Invalid telemetry curriculum counters")


def profile_from(config,device):
    peft=config["peft"];curr=config.get("curriculum")
    aux=any(config.get(k) is not None for k in ("retrieval_supervision","teacher_retention","answerability_supervision","counterfactual_supervision","depth_consistency"))
    result={"mode":peft["mode"],"device":device,"context":config["context"],"rank_profile":peft.get("rank_profile","uniform-v1"),
            "copy_policy":config.get("copy_policy","all"),"reader_policy":config.get("reader_policy","mixed-v1"),"refine_limit":config.get("refine_steps",2),
            "objective_kind":"combined_training_objective" if aux else "training_loss", "config_sha256":digest(config),"dataset_sha256":config["dataset"],
            "curriculum_recipe":None if curr is None else curr["recipe"],"fixture":bool(config.get("fixture") or (curr or {}).get("fixture"))}
    backend=backend_profiles.training_backend_contract(config)
    if backend is not None:result["training_backend"]=backend
    return result


def profile_contract(p):
    if (type(p) is not dict or set(p) not in (PROFILE_FIELDS,PROFILE_FIELDS|{"training_backend"}) or p["mode"] not in ("head","lora","qlora") or p["device"] not in ("cpu","cuda") or
        not integer(p["context"],128,8192) or p["rank_profile"] not in ("uniform-v1","balanced-qo-v1") or
        (p["mode"]=="head" and p["rank_profile"]!="uniform-v1") or p["copy_policy"] not in ("all","source") or
        p["reader_policy"] not in ("mixed-v1","source-first-v1") or (p["reader_policy"]=="source-first-v1" and p["copy_policy"]!="source") or
        not integer(p["refine_limit"],0,2) or p["objective_kind"] not in ("combined_training_objective","training_loss") or
        not sha64(p["config_sha256"]) or not sha64(p["dataset_sha256"]) or p["curriculum_recipe"] not in (None,"grounded-budget-v2","grounded-budget-v3","grounded-budget-v4-state-v1") or
        type(p["fixture"]) is not bool):
        raise ValueError("Invalid telemetry training profile")
    if "training_backend" in p:
        backend_profiles.training_backend_contract({"head_precision":"fp32","training_backend":p["training_backend"]})
        if p["device"]!="cpu" or p["objective_kind"]!="training_loss":raise ValueError("Experimental backend telemetry profile differs from CPU NLL/anchor")


def argv_contract(argv):
    return type(argv) is list and 1<=len(argv)<=128 and all(type(x) is str and len(x)<=2048 and "\x00" not in x for x in argv) and len(canonical(argv))<=16000


def validate_header(h,run,session_id):
    if (type(h) is not dict or set(h)!=START_FIELDS or not valid_hash(h) or h["schema"]!=SCHEMA or h["kind"]!="start" or h["seq"]!=0 or type(h["seq"]) is not int or
        h["prev_sha256"]!=ZERO or type(h["session_id"]) is not str or ID.fullmatch(h["session_id"]) is None or h["session_id"]!=session_id or
        type(h["run"]) is not str or RUN.fullmatch(h["run"]) is None or h["run"]!=run or not integer(h["pid"],1,2**32-1) or
        not number(h["process_created"],1.) or not argv_contract(h["argv"]) or h["argv_sha256"]!=digest(h["argv"]) or
        not integer(h["start_step"],0,100000) or not integer(h["start_targets"],h["start_step"]) or (h["start_step"]==0)!=(h["start_targets"]==0) or not integer(h["max_steps"],1,100000)):
        raise ValueError("Malformed/foreign telemetry session header")
    stamp(h["utc"])
    if h["deadline"] is not None:stamp(h["deadline"])
    profile_contract(h["profile"]);durable_contract(h["durable"])
    if (h["durable"] is None)!=(h["start_step"]==0) or (h["durable"] is not None and (h["durable"]["step"],h["durable"]["targets"])!=(h["start_step"],h["start_targets"])):
        raise ValueError("Telemetry starting checkpoint counters differ")
    curriculum_contract(h["curriculum"],h["profile"]["curriculum_recipe"])
    if h["curriculum"] is not None and sum(h["curriculum"][k] for k in ("real_targets","grounded_targets","state_targets"))<h["start_targets"]:
        raise ValueError("Telemetry inherited curriculum totals below run targets")
    return h


def initial_observation(h):
    result={"step":h["start_step"],"targets":h["start_targets"],"session_steps":0,"session_targets":0,"logical_input_tokens":0,
            "elapsed_seconds":0.,"active_seconds":0.,"last_loss":None,"last_refine":None,"last_rows":None,"last_quiet_pacing":None,
            "durable":h["durable"],"curriculum":h["curriculum"],"utc":h["utc"],"kind":"start","reason":None,"seq":0,"sha256":h["sha256"]}
    if bank_profile(h) is not None:result.update(bank_usage=zero_bank_usage(),bank_attempt=None)
    return result


def validate_event(e,h,previous):
    bank=bank_profile(h)
    fields=EVENT_FIELDS|(BANK_EVENT_FIELDS if bank is not None else set())
    if (type(e) is not dict or set(e)!=fields or not valid_hash(e) or e["schema"]!=SCHEMA or e["session_id"]!=h["session_id"] or
        not integer(e["seq"],1,MAX_RECORDS-1) or e["seq"]!=previous["seq"]+1 or e["prev_sha256"]!=previous["sha256"] or e["kind"] not in ("progress","checkpoint","finish") or
        previous["kind"]=="finish" or not number(e["elapsed_seconds"]) or e["elapsed_seconds"]>MAX_SECONDS or not number(e["active_seconds"]) or e["active_seconds"]>e["elapsed_seconds"]+1e-5 or
        e["elapsed_seconds"]<previous["elapsed_seconds"] or e["active_seconds"]<previous["active_seconds"] or
        any(not integer(e[k]) for k in ("step","targets","session_steps","session_targets","logical_input_tokens")) or
        e["step"]!=h["start_step"]+e["session_steps"] or e["targets"]!=h["start_targets"]+e["session_targets"] or
        not h["start_step"]<=e["step"]<=max(h["max_steps"],h["start_step"]) or
        e["session_steps"]<previous["session_steps"] or e["session_targets"]<previous["session_targets"] or e["logical_input_tokens"]<previous["logical_input_tokens"] or
        e["session_targets"]-previous["session_targets"]<e["session_steps"]-previous["session_steps"] or
        e["logical_input_tokens"]-previous["logical_input_tokens"]<e["session_targets"]-previous["session_targets"]):
        raise ValueError("Malformed/out-of-order telemetry observation")
    stamp(e["utc"])
    if bank is not None:
        usage=e["bank_usage"];bank_usage_contract(usage,bank,committed=True)
        old=previous["bank_usage"]
        if any(usage[k]<old[k] for k in BANK_USAGE_FIELDS):
            raise ValueError("BankTiles committed dispatch regressed")
        bank_usage_contract({k:usage[k]-old[k] for k in BANK_USAGE_FIELDS},bank,committed=True)
        if e["session_steps"]==previous["session_steps"] and usage!=old:
            raise ValueError("BankTiles usage changed without a committed step")
        if (e["session_steps"]>previous["session_steps"] and
            usage["tiled_calls"]+usage["fallback_calls"]<=old["tiled_calls"]+old["fallback_calls"]):
            raise ValueError("Committed BankTiles step lacks dispatch observations")
        attempt=e["bank_attempt"]
        if attempt is not None:
            bank_usage_contract(attempt,bank,committed=False)
            if e["kind"]!="finish" or e["reason"] not in ("bank_guard_refused","bank_backward_refused","deadline","stop_file","step_cancelled"):
                raise ValueError("BankTiles aborted-step observations are separate terminal-only data")
        if e["reason"]=="bank_guard_refused" and (attempt is None or bank["ambiguity"]!="reject" or not attempt["rejected_calls"]):
            raise ValueError("BankTiles guard terminal reason lacks actual rejected observation")
        if e["reason"]=="bank_backward_refused" and (attempt is None or not attempt["tiled_calls"]):
            raise ValueError("BankTiles backward refusal lacks actual tiled attempt")
    elif e["reason"] in ("bank_guard_refused","bank_backward_refused"):
        raise ValueError("BankTiles guard reason on unrelated run")
    if e["session_steps"]:
        if (type(e["last_loss"]) is not float or not math.isfinite(e["last_loss"]) or not integer(e["last_refine"],0,h["profile"]["refine_limit"]) or
            not integer(e["last_rows"],1,16) or type(e["last_quiet_pacing"]) is not bool or (h["profile"]["device"]=="cpu" and e["last_quiet_pacing"])):
            raise ValueError("Invalid committed-step telemetry metrics")
    elif any(e[k] is not None for k in ("last_loss","last_refine","last_rows","last_quiet_pacing")) or e["session_targets"] or e["logical_input_tokens"] or e["active_seconds"]:
        raise ValueError("Telemetry metrics without a committed step")
    if e["session_steps"]==previous["session_steps"] and any(e[k]!=previous[k] for k in ("session_targets","logical_input_tokens","active_seconds","last_loss","last_refine","last_rows","last_quiet_pacing","curriculum")):
        raise ValueError("Telemetry counters/metrics changed without committed step")
    curriculum_contract(e["curriculum"],h["profile"]["curriculum_recipe"])
    if e["curriculum"] is not None:
        if any(e["curriculum"][k]<previous["curriculum"][k] for k in COUNTERS):
            raise ValueError("Telemetry inherited curriculum counters regressed")
        if sum(e["curriculum"][k]-h["curriculum"][k] for k in ("real_targets","grounded_targets","state_targets"))!=e["session_targets"]:
            raise ValueError("Telemetry curriculum target totals differ from committed session targets")
    durable_contract(e["durable"])
    if e["kind"]=="checkpoint":
        old=previous["durable"]
        if e["durable"] is None or (e["durable"]["step"],e["durable"]["targets"])!=(e["step"],e["targets"]) or (old is not None and e["durable"]["step"]<=old["step"]):
            raise ValueError("Telemetry checkpoint is not the committed observation")
    elif e["durable"]!=previous["durable"]:
        raise ValueError("Telemetry durable reference changed without checkpoint event")
    if e["kind"]=="finish":
        if e["reason"] not in FINISH_REASONS or (e["reason"]=="max_steps" and e["step"]<h["max_steps"]):
            raise ValueError("Invalid telemetry terminal reason")
        if e["reason"] not in ("error","interrupted_in_step") and e["step"] and (e["durable"] is None or e["durable"]["step"]!=e["step"]):
            raise ValueError("Clean telemetry finish lacks final durable reference")
    elif e["reason"] is not None:raise ValueError("Unexpected telemetry terminal reason")
    return e


def _path_identity(path,run=None):
    p=Path(path).absolute();m=NAME.fullmatch(p.name);run=p.parent.name if run is None else run
    if m is None or p.parent.name!=run or RUN.fullmatch(run) is None:raise ValueError("Invalid explicit telemetry path/run")
    return p,run,m.group(1)


def read_header(path,*,run=None,stop=None):
    path,run,sid=_path_identity(path,run)
    raw=read_regular(path,MAX_BYTES,growing=True,head_only=True,stop=stop)
    first,sep,_=raw.partition(b"\n")
    if not sep or len(first)>MAX_LINE:raise ValueError("Telemetry startup header incomplete/oversized")
    return validate_header(decode(first),run,sid)


def read_session(path,*,run=None,stop=None):
    path,run,sid=_path_identity(path,run)
    raw=read_regular(path,MAX_BYTES,growing=True,stop=stop)
    stream=io.BytesIO(raw)
    first=stream.readline(MAX_LINE+2)
    if not first.endswith(b"\n") or not 1<len(first)<=MAX_LINE+1:raise ValueError("Incomplete/invalid telemetry startup record")
    h=validate_header(decode(first[:-1]),run,sid);last=initial_observation(h);count=1;partial=False
    while True:
        _check_stop(stop);line=stream.readline(MAX_LINE+2)
        if not line:break
        if len(line)>MAX_LINE+1:raise ValueError("Oversized telemetry record")
        if not line.endswith(b"\n"):
            if stream.tell()!=len(raw) or last["kind"]=="finish" or len(line)>MAX_LINE:raise ValueError("Invalid telemetry trailing record")
            partial=True;break
        if len(line)==1 or count>=MAX_RECORDS:raise ValueError("Empty/excess telemetry records")
        last=validate_event(decode(line[:-1]),h,last);count+=1
    _check_stop(stop)
    return {"header":h,"last":last,"complete_records":count,"partial_tail":partial,"observed_bytes":len(raw)}


def _notice(message,*,file=None):
    # Optional observation must not fail the user's actual optimizer because
    # its stdout/stderr consumer disappeared. Do not swallow interrupts.
    try:print(message,file=file,flush=True)
    except Exception:pass



class Session:
    """Best-effort observation writer; a log error never controls the optimizer."""
    def __init__(self,path,config,device,max_steps,deadline,start_step,start_targets,sampler):
        import psutil
        self.run=Path(path).absolute();sid=uuid.uuid4().hex;self.path=self.run/f"telemetry-{sid}.jsonl"
        if self.run.resolve()!=self.run or not self.run.is_dir() or RUN.fullmatch(self.run.name) is None:raise ValueError("Unsafe telemetry run directory")
        proc=psutil.Process(os.getpid());argv=proc.cmdline();created=float(proc.create_time())
        current=receipt_summary(self.run) if start_step else None
        self.header=seal(dict(schema=SCHEMA,kind="start",seq=0,prev_sha256=ZERO,session_id=sid,run=self.run.name,utc=utc_now(),
                              pid=os.getpid(),process_created=created,argv=argv,argv_sha256=digest(argv),profile=profile_from(config,device),
                              start_step=start_step,start_targets=start_targets,max_steps=max_steps,deadline=None if deadline is None else deadline.isoformat(),
                              durable=current,curriculum=curriculum_counts(sampler)))
        validate_header(self.header,self.run.name,sid);self.last=initial_observation(self.header);self.current=dict(self.last)
        self.started=time.monotonic();self.last_emit=self.started;self.size=0;self.fd=None
        fd=os.open(self.path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_APPEND|getattr(os,"O_BINARY",0)|getattr(os,"O_NOFOLLOW",0),0o600)
        self.fd=fd
        try:self._write(self.header,sync=True)
        except BaseException:
            try:self._close()
            except Exception:pass
            raise

    def _close(self):
        fd=self.fd;self.fd=None
        if fd is not None:os.close(fd)

    def _disable(self):
        try:self._close()
        except Exception:pass
        _notice("Warning: optional progress telemetry stopped; training/checkpoints are independent. Inspect the last complete observation.",file=sys.stderr)

    def _write(self,record,sync=False):
        line=canonical(record)+b"\n"
        if len(line)-1>MAX_LINE or self.size+len(line)>MAX_BYTES:raise ValueError("Telemetry size cap reached")
        while line:
            n=os.write(self.fd,line)
            if n<=0:raise OSError("Short telemetry write")
            self.size+=n;line=line[n:]
        if sync:os.fsync(self.fd)

    def _emit(self,kind,reason=None):
        if self.fd is None:return
        self.current["elapsed_seconds"]=float(max(0.,time.monotonic()-self.started))
        fields={k:self.current[k] for k in (EVENT_FIELDS|(BANK_EVENT_FIELDS if bank_profile(self.header) is not None else set()))-{"schema","kind","seq","prev_sha256","session_id","utc","reason","sha256"}}
        record=seal(dict(fields,schema=SCHEMA,kind=kind,seq=self.last["seq"]+1,prev_sha256=self.last["sha256"],session_id=self.header["session_id"],utc=utc_now(),reason=reason))
        validate_event(record,self.header,self.last)
        self._write(record,sync=kind in ("checkpoint","finish"));self.last=record;self.last_emit=time.monotonic()

    def committed(self,step,targets,rows,count,loss,refine,quiet,active_seconds,sampler=None,*,bank_usage=None):
        if self.fd is None:return
        try:
            if (not integer(step,1,100000) or not integer(targets,1) or not integer(count,1) or type(rows) not in (list,tuple) or not 1<=len(rows)<=16 or
                any(type(start) is not int or not 1<=start<len(ids) for ids,start in rows) or type(loss) not in (int,float) or not math.isfinite(loss) or
                not integer(refine,0,self.header["profile"]["refine_limit"]) or type(quiet) is not bool or (self.header["profile"]["device"]=="cpu" and quiet) or
                type(active_seconds) not in (int,float) or not math.isfinite(active_seconds) or active_seconds<0 or
                self.current["active_seconds"]+active_seconds>time.monotonic()-self.started+1e-5):
                raise ValueError("Invalid telemetry complete logical step metrics")
            inputs=sum(len(ids)-1 for ids,_ in rows);exact=sum(len(ids)-start for ids,start in rows)
            counts=curriculum_counts(sampler);curriculum_contract(counts,self.header["profile"]["curriculum_recipe"])
            old=self.current["curriculum"]
            if (step!=self.current["step"]+1 or step>self.header["max_steps"] or targets!=self.current["targets"]+count or count!=exact or inputs<count or
                (counts is not None and (any(counts[k]<old[k] for k in COUNTERS) or sum(counts[k]-old[k] for k in ("real_targets","grounded_targets","state_targets"))!=count))):
                raise ValueError("Telemetry not a complete logical commit")
            bank=bank_profile(self.header)
            if bank is not None:
                bank_usage_contract(bank_usage,bank,committed=True)
                if not bank_usage["tiled_calls"]+bank_usage["fallback_calls"]:raise ValueError("BankTiles commit lacks dispatch")
                self.current["bank_usage"]={k:self.current["bank_usage"][k]+bank_usage[k] for k in BANK_USAGE_FIELDS}
            elif bank_usage is not None:raise ValueError("Unexpected BankTiles usage on non-BankTiles run")
            self.current.update(step=step,targets=targets,session_steps=step-self.header["start_step"],session_targets=targets-self.header["start_targets"],
                                logical_input_tokens=self.current["logical_input_tokens"]+inputs,active_seconds=self.current["active_seconds"]+float(active_seconds),
                                last_loss=float(loss),last_refine=refine,last_rows=len(rows),last_quiet_pacing=quiet,curriculum=counts)
            if self.current["session_steps"]==1 or self.current["session_steps"]%25==0 or time.monotonic()-self.last_emit>=5.:
                self._emit("progress")
        except Exception:self._disable()

    def checkpoint(self):
        if self.fd is None:return
        try:
            d=receipt_summary(self.run)
            if d is None or (d["step"],d["targets"])!=(self.current["step"],self.current["targets"]):raise ValueError("Telemetry checkpoint receipt not current")
            self.current["durable"]=d;self._emit("checkpoint")
        except Exception:self._disable()

    def finish(self,reason,*,bank_attempt=None):
        if self.fd is None:return
        try:
            bank=bank_profile(self.header)
            if bank is not None:
                if bank_attempt is not None:bank_usage_contract(bank_attempt,bank,committed=False)
                self.current["bank_attempt"]=bank_attempt
            elif bank_attempt is not None:raise ValueError("Unexpected aborted BankTiles dispatch")
            self._emit("finish",reason)
        except Exception:self._disable()
        finally:
            try:self._close()
            except Exception:pass


def open_session(path,config,device,max_steps,deadline,start_step,start_targets,sampler=None):
    try:
        session=Session(path,config,device,max_steps,deadline,start_step,start_targets,sampler)
        _notice(f"Progress telemetry (local, optional): {session.path.name}")
        return session
    except Exception:
        # psutil can deny process metadata; telemetry remains nonessential.
        _notice("Warning: optional progress telemetry unavailable; training/checkpoints are independent.",file=sys.stderr)
        return None

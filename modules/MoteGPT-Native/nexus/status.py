"""Read-only explicit Nexus run status. No model load, launch, STOP write or kill."""
import argparse
from datetime import datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path
import sys

from . import telemetry as t
from . import preflight

ROOT=Path(__file__).resolve().parents[1]


def recorded_process(header,proc_factory=None):
    """Only the recorded PID, with exact creation time and actual argv hash.

    This is a local observation, not proof a user-edited log is authentic.
    Never enumerate or manipulate other processes. Access denial is unknown.
    """
    pid=header["pid"]
    try:import psutil
    except ImportError:return {"state":"UNKNOWN","pid":pid,"verified_active":False}
    factory=psutil.Process if proc_factory is None else proc_factory
    try:
        proc=factory(pid);born=float(proc.create_time())
        if born!=header["process_created"]:
            return {"state":"PID_REUSED","pid":pid,"verified_active":False}
        argv=proc.cmdline()
        if not t.argv_contract(argv) or t.digest(argv)!=header["argv_sha256"]:
            return {"state":"INVOCATION_MISMATCH","pid":pid,"verified_active":False}
        # Recheck process identity after reading argv to close ordinary exit/reuse.
        if float(proc.create_time())!=born:return {"state":"PID_REUSED","pid":pid,"verified_active":False}
        if not proc.is_running() or proc.status()==psutil.STATUS_ZOMBIE:
            return {"state":"EXITED","pid":pid,"verified_active":False}
        return {"state":"RECORDED_PROCESS_MATCH","pid":pid,"verified_active":True}
    except (psutil.NoSuchProcess,psutil.ZombieProcess):return {"state":"EXITED","pid":pid,"verified_active":False}
    except (psutil.AccessDenied,OSError,ValueError,TypeError,ImportError):return {"state":"UNKNOWN","pid":pid,"verified_active":False}


def run_path(root,run):
    root=Path(root).absolute()
    if root.resolve()!=root or not root.is_dir() or type(run) is not str or t.RUN.fullmatch(run) is None:
        raise ValueError("Invalid explicit project/run path")
    path=root/"nexus"/"runs"/run
    if path.resolve()!=path:raise ValueError("Unsafe linked run path")
    return root,path


def select_session(path,session_id,stop):
    if session_id is not None:
        if type(session_id) is not str or t.ID.fullmatch(session_id) is None:raise ValueError("Invalid explicit telemetry session ID")
        return path/f"telemetry-{session_id}.jsonl"
    # Explicit run directory only, no recursive or machine-wide discovery.
    files=[]
    with os.scandir(path) as entries:
        for i,entry in enumerate(entries,1):
            if stop():raise TimeoutError("Telemetry selection deadline reached")
            if i>4096:raise ValueError("Explicit run directory exceeds bounded selection; use --session ID")
            if t.NAME.fullmatch(entry.name):
                files.append(path/entry.name)
                if len(files)>t.MAX_SESSIONS:raise ValueError("Too many telemetry sessions; select explicit --session ID")
    if not files:return None
    # Fail closed on incomplete/invalid startup metadata instead of silently
    # reporting an older session as current. Explicit ID can inspect history.
    ranked=[]
    for p in files:
        h=t.read_header(p,run=path.name,stop=stop)
        ranked.append((t.stamp(h["utc"]),h["session_id"],p))
    return max(ranked,key=lambda x:(x[0],x[1]))[2]


def _problem(exc):
    # JSON renderer escapes controls; avoid exposing unrelated local paths.
    return f"{type(exc).__name__}: {str(exc)[:280]}"


def report(root,run,deadline,*,session_id=None,verify_checkpoint=False,now=None,process_probe=recorded_process):
    """Observe a chosen run; durable receipt and sampled live state distinct."""
    root,path=run_path(root,run)
    checked=now or datetime.now(timezone.utc);end=t.stamp(deadline)
    if checked.tzinfo is None:raise ValueError("Status time needs timezone")
    fixed=now
    stop=lambda:(fixed or datetime.now(timezone.utc))>=end
    if stop():raise ValueError("Status read deadline reached")
    result={"schema":"nexus-run-status-v1","run":run,"checked_at":checked.isoformat(),"read_deadline":end.isoformat(),
            "scope":"Read-only observed session counters, recorded process identity and separate durable checkpoint metadata. No model/quality benchmark, no process control.",
            "state":"RUN_NOT_FOUND","stop_marker":False,"lock_file_present":False,"latest_checkpoint":None,"session":None}
    if not path.exists():return result
    if not path.is_dir():raise ValueError("Explicit run is not a directory")
    result["stop_marker"]=(path/"STOP").exists() or (path/"STOP").is_symlink()
    result["lock_file_present"]=(path/"training.lock").exists() or (path/"training.lock").is_symlink()
    try:
        d=t.receipt_summary(path,stop=stop)
        if d is not None:
            result["latest_checkpoint"]={"verification":"METADATA_ONLY","receipt":d,"note":"Receipt metadata only; use --verify-checkpoint to hash current durable bytes."}
            if verify_checkpoint:
                health=preflight.health_report(root,run,deadline,now=fixed)
                if health["state"]=="RECEIPT_VERIFIED":
                    value=health["checkpoint"]
                    if (value["step"],value["targets"],value["slot"],value["checkpoint"]["sha256"])!=(d["step"],d["targets"],d["slot"],d["sha256"]):
                        raise ValueError("Durable receipt changed between metadata and byte check")
                    # Confirm metadata again, including SHA, after verification.
                    if t.receipt_summary(path,stop=stop)!=d:raise ValueError("Durable receipt changed during verification")
                    result["latest_checkpoint"]={"verification":"BYTES_VERIFIED","receipt":d,"note":"Pinned receipt and checkpoint bytes verified, not actual semantic loader or process state."}
                    backend=preflight.training_backend_contract(value.get("training",{}))
                    if backend is not None:result["latest_checkpoint"]["training_backend"]=backend
                else:
                    result["latest_checkpoint"]={"verification":"BLOCKED","receipt":d,"reason":health["checkpoint"].get("reason","Durable verification blocked")}
    except (OSError,ValueError,TypeError,KeyError,TimeoutError,OverflowError) as exc:
        result["latest_checkpoint"]={"verification":"UNKNOWN","reason":_problem(exc)}
    try:
        selected=select_session(path,session_id,stop)
        if selected is None:
            result["state"]="NO_SESSION_OBSERVED";return result
        parsed=t.read_session(selected,run=run,stop=stop);h=parsed["header"];o=parsed["last"]
        if stop():raise TimeoutError("Telemetry process check deadline reached")
        process=process_probe(h)
        if o["kind"]=="finish":state="TERMINAL_EVENT_OBSERVED"
        elif process["verified_active"]:state="RECORDED_PROCESS_ACTIVE"
        elif process["state"] in ("EXITED","PID_REUSED","INVOCATION_MISMATCH"):state="NO_MATCHING_LIVE_SESSION"
        else:state="PROCESS_UNKNOWN"
        elapsed=o["elapsed_seconds"];steps=o["session_steps"]
        def rate(value):
            if not steps or elapsed<1e-6:return None
            answer=value/elapsed
            return answer if math.isfinite(answer) else None
        rates={"session_wall_logical_input_tokens_per_second":rate(o["logical_input_tokens"]),
               "session_wall_assistant_targets_per_second":rate(o["session_targets"]),
               "note":"Logical unpadded model-input tokens and assistant targets (incl terminators) per observed session wall time; includes pacing/save gaps through last observation, not physical GPU work or benchmark."}
        remain=max(0,h["max_steps"]-o["step"])
        estimate=remain*(elapsed/steps) if steps>=2 and elapsed>=1e-6 and state=="RECORDED_PROCESS_ACTIVE" else None
        if estimate is not None and not math.isfinite(estimate):estimate=None
        reserve=None if h["deadline"] is None else max(0.,(t.stamp(h["deadline"])-timedelta(minutes=2)-checked).total_seconds())
        seen=result["latest_checkpoint"]
        observed_durable=o["durable"]
        comparison="UNKNOWN" if seen is not None and seen.get("verification") in ("UNKNOWN","BLOCKED") else ("MATCH" if (None if seen is None else seen.get("receipt"))==observed_durable else "DIFFERENT_OBSERVATIONS")
        result["state"]=state
        result["session"]={"session_id":h["session_id"],"selection":"explicit ID" if session_id is not None else "latest recorded startup timestamp in explicit run directory",
            "file":selected.name,"started_at":h["utc"],"last_observed_at":o["utc"],"process":process,"recorded_invocation_argv":h["argv"],"profile":h["profile"],
            "start_step":h["start_step"],"start_targets":h["start_targets"],"observed_step":o["step"],"observed_cumulative_assistant_targets":o["targets"],
            "session_committed_steps":steps,"session_assistant_targets":o["session_targets"],"session_logical_input_tokens":o["logical_input_tokens"],
            "observed_wall_seconds":elapsed,"observed_active_loop_seconds":o["active_seconds"],"latest_training_objective":o["last_loss"],"last_refine_depth":o["last_refine"],
            "last_logical_batch_rows":o["last_rows"],"last_commit_night_pacing_policy":o["last_quiet_pacing"],"curriculum_inherited_totals":o["curriculum"],
            "observed_durable_reference":observed_durable,"durable_comparison":comparison,"complete_records":parsed["complete_records"],"partial_tail_ignored":parsed["partial_tail"],
            "terminal_reason":o["reason"],"rates":rates,"step_cap":h["max_steps"],"remaining_step_cap":remain,"training_deadline":h["deadline"],"seconds_until_deadline_reserve":reserve,
            "conditional_seconds_to_step_cap":estimate,"estimate_note":"Linear extrapolation of observed session wall time only; not guaranteed (data exhaustion, STOP, preparation, pacing, OOM or deadline can change/end the run).",
            "observation_note":"Sampled committed counters only, not necessarily current in-memory state. A terminal event or mismatched PID never proves a clean latest checkpoint; check durable bytes/reload separately."}
        if t.bank_profile(h) is not None:
            result["session"]["bank_dispatch"]={"committed_step_dispatch":o["bank_usage"],
                "aborted_step_dispatch":o["bank_attempt"],
                "note":"Observed calls/ambiguous/conditioning rows include rematerialization dispatches, not unique rows or peak RAM. Aborted attempt is not a committed optimizer step. Dense fallback may allocate full native scores/pointers."}
    except (OSError,ValueError,TypeError,KeyError,TimeoutError,ImportError,OverflowError) as exc:
        result["state"]="SESSION_OBSERVATION_UNKNOWN";result["observation_error"]=_problem(exc)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",required=True,help="Exact existing Nexus run name")
    p.add_argument("--session",help="Optional explicit 32-hex telemetry session ID")
    p.add_argument("--deadline",required=True,help="Read-only observation deadline, ISO timestamp with timezone")
    p.add_argument("--verify-checkpoint",action="store_true",help="Independently hash current durable checkpoint bytes; potentially extra disk work")
    a=p.parse_args()
    if not sys.flags.dont_write_bytecode:p.error("Use explicit -B read-only launch; no Python cache writes")
    try:r=report(ROOT,a.run,a.deadline,session_id=a.session,verify_checkpoint=a.verify_checkpoint)
    except (OSError,ValueError,TypeError,TimeoutError,OverflowError) as exc:p.error(str(exc))
    # ASCII-safe JSON protects terminals even for user-controlled local argv.
    print(json.dumps(r,ensure_ascii=True,indent=2,allow_nan=False))
    failed_verify=a.verify_checkpoint and (r["latest_checkpoint"] or {}).get("verification")!="BYTES_VERIFIED"
    raise SystemExit(2 if failed_verify or r["state"] in ("RUN_NOT_FOUND","SESSION_OBSERVATION_UNKNOWN") else 0)


if __name__=="__main__":main()

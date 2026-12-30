"""Opt-in source-answerability diagnostic training, gold status loss-only.

V3 neutral paired sources only; general instruction rows have no status label.
Not a refusal/generation gate, not calibrated until real training and review.
"""
from dataclasses import dataclass
import hashlib
import re
from pathlib import Path
import torch
from . import base as frozen,curriculum
from .head import SPECIAL

PROFILE="nexus-source-answerability-v1"
CLASSES=("supported","missing","unresolved_conflict")
TASK_LABEL={"extract":0,"conflict-resolved":0,"absent":1,"conflict-unresolved":2}


def implementation_sha():
    root=Path(__file__).resolve().parent
    sha=hashlib.sha256()
    for name in ("answerability.py","head.py","engine.py","curriculum.py","train.py","encoder.py","base.py","peft.py","nf4.py","rank_profile.py"):
        sha.update(name.encode("ascii")+b"\0"+bytes.fromhex(curriculum.file_sha(root/name)))
    return sha.hexdigest()


def annotate(record,row):
    if record.get("schema")!=curriculum.V3_SCHEMA:
        raise ValueError("Answerability requires neutral paired grounded-v3 records")
    curriculum.validate(record,expected_split="train")
    # Only genuinely matched source counterfactuals. Composition has no
    # missing-link counterpart yet; training it as always-supported is a
    # prompt-template shortcut. Unpaired extraction is also left to NLL.
    anchor=int(record["scenario_id"].rsplit("-",1)[1])%len(curriculum.TASK_CYCLE)
    if anchor not in curriculum.PAIR_ANCHOR.values():return None
    ids,start=row
    prefix=frozen.prompt(record["question"],curriculum.context_text(record))
    answer=frozen.TOKEN.encode(record["answer"]).ids
    if start!=len(prefix) or ids!=prefix+answer+[7376,30001]:
        raise ValueError("Status metadata belongs to a different prompt/target row")
    label=TASK_LABEL[record["task"]]
    if record["status"]!=("present","absent","conflict")[label]:
        raise ValueError("Status parser/label mismatch")
    return dict(schema=PROFILE,row_sha=curriculum.digest(row),query=start-1,task=record["task"],label=label,
                scenario=record["scenario_id"],record_id=record["record_id"])


@dataclass(frozen=True)
class Prepared:
    per_row:tuple
    total_rows:int
    class_counts:tuple


def prepare_batch(rows,annotations,copy_policy):
    if copy_policy!="source" or type(annotations) not in (tuple,list) or len(annotations)!=len(rows):
        raise ValueError("Status labels require source copy and aligned logical batch")
    labels=[];counts=[0]*len(CLASSES)
    for row,meta in zip(rows,annotations):
        if meta is None:labels.append(None);continue
        ids,start=row
        if (type(meta) is not dict or set(meta)!={"schema","row_sha","query","task","label","scenario","record_id"} or meta["schema"]!=PROFILE
            or meta["row_sha"]!=curriculum.digest(row) or meta["query"]!=start-1 or type(meta["label"]) is not int
            or meta["task"] not in TASK_LABEL or meta["label"]!=TASK_LABEL[meta["task"]]):
            raise ValueError("Status label identity/query mismatch")
        match=re.fullmatch(r"train-v3-[0-9a-f]{12}-([0-9]+)",meta["scenario"]) if type(meta["scenario"]) is str else None
        if match is None or type(meta["record_id"]) is not str or not re.fullmatch(r"[0-9a-f]{64}",meta["record_id"]):
            raise ValueError("Status metadata requires v3 paired record identity")
        anchor=int(match.group(1));slot=anchor%len(curriculum.TASK_CYCLE)
        allowed={curriculum.TASK_CYCLE[slot]}|{curriculum.TASK_CYCLE[k] for k,v in curriculum.PAIR_ANCHOR.items() if v==slot}
        if curriculum.scenario_anchor(anchor)!=anchor or slot not in curriculum.PAIR_ANCHOR.values() or meta["task"] not in allowed:
            raise ValueError("Status metadata outside matched counterfactual scope")
        if len(ids)<7 or ids[0]!=30000 or ids[1]!=30002 or ids[start-2:start]!=[7376,7374] or ids[-2:]!=[7376,30001] or any(t in SPECIAL for t in ids[start:-2]):
            raise ValueError("Status target requires explicit canonical source")
        try:end=ids.index(7376,2)
        except ValueError as exc:raise ValueError("Status input lacks source terminator") from exc
        if end<=2 or end+2>=start-2 or ids[end+1]!=7375 or any(t in SPECIAL for t in ids[2:end]+ids[end+2:start-2]):
            raise ValueError("Status input malformed explicit source/question")
        labels.append(meta["label"]);counts[meta["label"]]+=1
    return Prepared(tuple(labels),sum(counts),tuple(counts))

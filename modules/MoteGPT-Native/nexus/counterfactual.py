"""Optional paired state final-output margin; labels never affect forward.

One query at first differing canonical numeric answer token. Each verified
world contrasts its own unique target against its sibling's alternative, with
the identical preceding answer prefix. Neither second forward nor inference
reranking. NLL stays primary; no claim reasoning quality until trained.
"""
from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
import torch
import torch.nn.functional as F
from . import base as frozen,state_mix
from .head import SPECIAL
from data_contract import VOCAB

PROFILE="nexus-state-pair-final-margin-v1"
MARGIN=.5
SCOPE="strict-v4-state-pairs-first-bpe-difference"


def implementation_sha():
    root=Path(__file__).resolve().parent
    sha=hashlib.sha256()
    for name in ("counterfactual.py","state_mix.py","curriculum.py","head.py","engine.py","retention.py","train.py","base.py","encoder.py","peft.py","nf4.py","rank_profile.py"):
        with (root/name).open("rb") as f:part=hashlib.file_digest(f,"sha256").digest()
        sha.update(name.encode("ascii")+b"\0"+part)
    return sha.hexdigest()


def row_id(row):
    ids,start=row
    return state_mix.digest([state_mix.STATE_RECIPE,"ids-start",ids,start])


def numeric(tokens):
    if type(tokens) not in (list,tuple) or not tokens or any(type(t) is not int or not 0<=t<VOCAB or t in SPECIAL for t in tokens):
        raise ValueError("Invalid counterfactual numeric BPE tokens")
    decoded=frozen.TOKEN.decode(list(tokens))
    if not re.fullmatch(r"[1-9][0-9]*",decoded) or frozen.TOKEN.encode(decoded).ids!=list(tokens):
        raise ValueError("Counterfactual answer is not canonical positive integer")
    return tuple(tokens)


def first_difference(row,alternate):
    ids,start=row
    if (type(ids) is not list or type(start) is not int or not 5<=start<len(ids)-2 or ids[0]!=30000 or ids[1]!=30002
        or ids[start-2:start]!=[7376,7374] or ids[-2:]!=[7376,30001]):
        raise ValueError("Counterfactual row lacks canonical explicit source/target frame")
    correct=numeric(ids[start:-2]);other=numeric(alternate)
    if len(correct)!=len(other) or correct==other:
        raise ValueError("Counterfactual pair must have distinct equal-length canonical answers")
    k=next(i for i,(a,b) in enumerate(zip(correct,other)) if a!=b)
    return start-1+k,correct[k],other[k]


def annotate(choice):
    """Only a StateMixer choice from a verified strict pair supplies the mate."""
    receipt=choice.receipt;variant=choice.variant
    if type(variant) is not int or variant not in (0,1) or choice.row_id!=receipt["row_ids"][variant] or row_id(choice.row)!=choice.row_id:
        raise ValueError("Counterfactual choice receipt/row identity differs")
    mate=receipt["row_ids"][1-variant]
    query,correct,other=first_difference(choice.row,choice.other_target)
    return dict(schema=PROFILE,pair_id=receipt["pair_id"],variant=variant,row_id=choice.row_id,mate_id=mate,
                alternate=list(choice.other_target),query=query,correct=correct,other=other)


@dataclass(frozen=True)
class Prepared:
    per_row:tuple  # None or (causal query, own target token, sibling token)
    total_rows:int


def prepare_batch(rows,annotations,pure_mask):
    if (type(annotations) not in (list,tuple) or len(annotations)!=len(rows) or type(pure_mask) not in (list,tuple)
        or len(pure_mask)!=len(rows) or any(type(x) is not bool for x in pure_mask)):
        raise ValueError("Counterfactual labels require aligned pure state mask")
    planned=[];n=0
    for row,meta,pure in zip(rows,annotations,pure_mask):
        if not pure:
            if meta is not None:raise ValueError("Counterfactual margin is restricted to computed state pair rows")
            planned.append(None);continue
        if (type(meta) is not dict or set(meta)!={"schema","pair_id","variant","row_id","mate_id","alternate","query","correct","other"}
            or meta["schema"]!=PROFILE or type(meta["variant"]) is not int or meta["variant"] not in (0,1)
            or type(meta["pair_id"]) is not str or re.fullmatch(r"ticket-pair:[0-9a-f]{64}",meta["pair_id"]) is None
            or meta["row_id"]!=row_id(row) or not state_mix.valid_hex(meta["mate_id"]) or meta["mate_id"]==meta["row_id"]):
            raise ValueError("Counterfactual label identity differs from state row")
        expected=first_difference(row,meta["alternate"])
        if any(type(meta[k]) is not int for k in ("query","correct","other")) or (meta["query"],meta["correct"],meta["other"])!=expected:
            raise ValueError("Counterfactual labels are not the first canonical BPE difference")
        planned.append(expected);n+=1
    return Prepared(tuple(planned),n)


def margin_sum(logp,correct,alternate):
    """Softplus(m - [log P_own - log P_alt]) for the actual final mixture."""
    if logp.ndim!=2 or logp.shape[0]!=1 or type(correct) is not int or type(alternate) is not int or correct==alternate or not 0<=correct<logp.shape[1] or not 0<=alternate<logp.shape[1]:
        raise ValueError("Invalid one-query pair margin geometry")
    scores=logp.float()
    return F.softplus(MARGIN-(scores[0,correct]-scores[0,alternate]))

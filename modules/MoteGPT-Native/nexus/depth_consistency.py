"""Optional current shared-depth2 → shallow final-mixture consistency.

Not frozen Pilot20 retention, not hard halting, not a second backbone. Only
canonical ordinary assistant content queries, excluding V4 pure state rows.
"""
from dataclasses import dataclass,replace
from pathlib import Path
import hashlib
import torch
from .head import SPECIAL
from . import retention

PROFILE="nexus-current-depth2-final-mixture-kl-v1"
POSITION_LIMIT=8
CHUNK=4
SCOPE="assistant-content-exclude-pure-state"


@dataclass(frozen=True)
class Prepared:
    per_row:tuple
    total_positions:int
    student_depth:int


def implementation_sha():
    root=Path(__file__).resolve().parent
    sha=hashlib.sha256()
    for name in ("depth_consistency.py","head.py","engine.py","train.py","retention.py","base.py",
                 "chunks.py","encoder.py","peft.py","nf4.py","rank_profile.py","curriculum.py","state_mix.py"):
        with (root/name).open("rb") as f:part=hashlib.file_digest(f,"sha256").digest()
        sha.update(name.encode("ascii")+b"\0"+part)
    return sha.hexdigest()


def prepare_batch(rows,depth,maximum,*,exclude=None):
    if maximum!=2 or type(maximum) is not int or type(depth) is not int or depth not in (0,1,2):
        raise ValueError("Depth consistency needs declared depth 2 with runtime depth 0/1/2")
    if exclude is not None and (type(exclude) not in (tuple,list) or len(exclude)!=len(rows) or any(type(x) is not bool for x in exclude)):
        raise ValueError("Depth consistency exclusion mask differs from logical batch")
    # Full depth is the current teacher; no self-loss or extra head forwards.
    if depth==2:return Prepared(((),)*len(rows),0,2)
    positions=[]
    for i,(ids,start) in enumerate(rows):
        if exclude is not None and exclude[i]:continue
        if (type(ids) not in (list,tuple) or type(start) is not int or not 5<=start<len(ids)-2 or
            any(type(t) is not int or not 0<=t<30003 for t in ids) or ids[0]!=30000 or
            tuple(ids[start-2:start])!=(7376,7374) or tuple(ids[-2:])!=(7376,30001) or
            tuple(t for t in ids[1:start-2] if t in SPECIAL) not in ((7375,),(30002,7376,7375)) or
            any(t in SPECIAL for t in ids[start:-2])):
            raise ValueError("Depth consistency requires canonical assistant content framing")
        # Next-token queries predicting ordinary response content only; EOS
        # and EOT remain in primary NLL, not selected for this extra loss.
        positions.extend((i,p) for p in range(start-1,len(ids)-3))
    n=len(positions)
    chosen=positions if n<=POSITION_LIMIT else [positions[i*(n-1)//(POSITION_LIMIT-1)] for i in range(POSITION_LIMIT)]
    per_row=[[] for _ in rows]
    for i,p in chosen:per_row[i].append(p)
    return Prepared(tuple(tuple(q) for q in per_row),len(chosen),depth)


def final_logp(head,h,tokens,positions,bank,project,*,refine_depth=None):
    kwargs={} if refine_depth is None else {"refine_depth":refine_depth}
    modified,ptr,gate,generate=head.rows_from_bank(h,tokens,positions,bank,log_pointer=True,**kwargs)
    vocab=project(modified).float().log_softmax(-1)
    return retention.log_mixture(vocab,ptr,gate,generate,bank.successors)


def teacher_logp(head,h,tokens,positions,bank,project):
    """Same observed h/bank and shared current parameters, entirely detached."""
    if head.refine_limit!=2 or head.refine_steps not in (0,1):
        raise ValueError("Depth2 teacher only exists in a shallow consistency step")
    # No global set_refine_steps or mutation: independent explicit depth.
    with torch.no_grad():
        detached=replace(bank,keys=bank.keys.detach(),values=bank.values.detach())
        return final_logp(head,h.detach(),tokens,positions,detached,project,refine_depth=2).detach()


def loss_sum(head,h,tokens,positions,bank,project):
    teacher=teacher_logp(head,h,tokens,positions,bank,project)
    student=final_logp(head,h,tokens,positions,bank,project)
    return retention.kl_sum(teacher,student)

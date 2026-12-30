"""Optional genuine prior-vs-final-mixture KL, no new parameters.

General canonical no-context assistant positions only. Teacher is pinned
frozen dense Pilot20 for head/LoRA, or its verified packed NF4 prior for QLoRA.
No duplicate base, no oracle labels, no teacher gradients.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import torch
from .head import SPECIAL

PROFILE="nexus-frozen-prior-final-mixture-kl-v1"
POSITION_LIMIT=16
CHUNK=8


@dataclass(frozen=True)
class Prepared:
    per_row:tuple
    total_positions:int


def implementation_sha():
    root=Path(__file__).resolve().parent
    sha=hashlib.sha256()
    for name in ("retention.py","head.py","engine.py","train.py","base.py","encoder.py","peft.py","nf4.py","rank_profile.py"):
        with (root/name).open("rb") as f:part=hashlib.file_digest(f,"sha256").digest()
        sha.update(name.encode("ascii")+b"\0"+part)
    return sha.hexdigest()


def prepare_batch(rows,*,exclude=None):
    # Deterministic selection over ALL general assistant positions in the
    # logical batch, capped at 16 in total, before microbatch/OOM partition.
    if exclude is not None and (type(exclude) not in (tuple,list) or len(exclude)!=len(rows) or any(type(x) is not bool for x in exclude)):
        raise ValueError("Teacher exclusion mask differs from logical batch")
    all_positions=[]
    for i,(ids,start) in enumerate(rows):
        if exclude is not None and exclude[i]:continue
        if (type(start) is not int or not 5<=start<len(ids)-2 or len(ids)<6 or ids[0]!=30000 or ids[1]!=7375 or ids[start-2:start]!=[7376,7374]
            or any(t in SPECIAL for t in ids[2:start-2]) or ids[-2:]!=[7376,30001]
            or any(t in SPECIAL for t in ids[start:-2])):
            continue
        all_positions.extend((i,p) for p in range(start-1,len(ids)-1))
    n=len(all_positions)
    chosen=all_positions if n<=POSITION_LIMIT else [all_positions[i*(n-1)//(POSITION_LIMIT-1)] for i in range(POSITION_LIMIT)]
    per_row=[[] for _ in rows]
    for i,p in chosen:per_row[i].append(p)
    return Prepared(tuple(tuple(p) for p in per_row),len(chosen))


def log_mixture(vocab_logp,log_ptr,log_gate,log_generate,successors):
    """Normalized log mixture using segmented logsumexp for duplicate IDs.

    This is mathematically the same probability mixture as inference, but
    avoids positive-subnormal mass flooring and reciprocal-log overflow in
    backward. Detached group maxima are only a numerical shift: derivatives
    flow through the shifted exponentials and are exactly softmax weights.
    No approximate top-k or omission of rare valid successors.
    """
    vocab_logp=vocab_logp.float();log_ptr=log_ptr.float()
    generated=vocab_logp+log_generate.float()
    if not successors.numel():return generated
    indices=successors[None,:].expand(log_ptr.shape[0],-1)
    maxima=torch.full_like(vocab_logp,-torch.inf)
    maxima.scatter_reduce_(1,indices,log_ptr.detach(),reduce="amax",include_self=True)
    # Only literal -inf denotes a masked position. A nonfinite unexpected
    # score must propagate, not be silently treated as missing evidence.
    present=~torch.isneginf(log_ptr)
    shifted=torch.where(present,log_ptr,0.)-torch.where(present,maxima.gather(1,indices),0.)
    terms=shifted.exp().masked_fill(~present,0.)
    mass=torch.zeros_like(vocab_logp)
    mass.scatter_add_(1,indices,terms)
    copy=maxima+torch.where(mass!=0,mass,1.).log()+log_gate.float()
    return torch.logaddexp(generated,copy)


def kl_sum(teacher_logp,student_logp):
    """Sum P_prior || P_final over selected positions, teacher detached."""
    with torch.no_grad():
        t=teacher_logp.detach().float()
        mass=t.exp()
        # A zero/subnormal teacher probability contributes exactly zero.
        safe_t=torch.where(mass>0,t,torch.zeros_like(t))
    s=student_logp.float()
    # Mask student terms before multiplying by 0 to avoid 0 * inf.
    safe_s=torch.where(mass>0,s,torch.zeros_like(s))
    return (mass*(safe_t-safe_s)).sum()

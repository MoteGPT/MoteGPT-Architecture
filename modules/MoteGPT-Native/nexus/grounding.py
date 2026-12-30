"""Loss-only evidence mapping and marginal hop supervision.

Oracle spans never enter the reader/refiner/gate or change the allowed source.
A trace is computed from the final observed prompt query, then gold transition
indices are used only by the loss. No new trainable parameters.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import torch
from . import base as frozen,curriculum
from .head import SPECIAL

PROFILE="nexus-source-hop-loss-v1"


def implementation_sha():
    # Bind trace, denominator/VJP, label mapping, generator and source encoder
    # semantics, not just this small loss helper.
    root=Path(__file__).resolve().parent
    sha=hashlib.sha256()
    for name in ("grounding.py","head.py","engine.py","curriculum.py","train.py","encoder.py","base.py","peft.py","nf4.py","rank_profile.py"):
        sha.update(name.encode("ascii")+b"\0"+bytes.fromhex(curriculum.file_sha(root/name)))
    return sha.hexdigest()


def annotate(record,row):
    """Map validated source char spans to exact canonical token transitions.

    Only direct extraction and explicit ordered two-hop composition. General,
    absent, conflict, ambiguous or non-exact BPE spans have no auxiliary label.
    The existing response NLL still trains all of them.
    """
    if record["task"] not in ("extract","compose"):
        return None
    curriculum.validate(record,expected_split="train")
    ids,start=row
    context=curriculum.context_text(record)
    prefix=frozen.prompt(record["question"],context)
    answer=frozen.TOKEN.encode(record["answer"]).ids
    if start!=len(prefix) or ids!=prefix+answer+[7376,30001]:
        raise ValueError("Evidence metadata belongs to a different prompt/target row")
    encoding=frozen.TOKEN.encode(context)
    if ids[2:2+len(encoding.ids)]!=encoding.ids or ids[1]!=30002:
        raise ValueError("Evidence source differs from canonical encoded context")
    starts={};offset=0
    for doc in record["docs"]:
        rendered=f"[{doc['doc_id']}] "
        starts[doc["doc_id"]]=offset+len(rendered)
        offset+=len(rendered)+len(doc["text"])+1
    groups=[]
    for span in record["source_spans"]:
        a=starts[span["doc_id"]]+span["char_start"]
        b=starts[span["doc_id"]]+span["char_end"]
        selected=[(i,x,y) for i,(x,y) in enumerate(encoding.offsets) if x<b and y>a]
        # An offset crossing punctuation or whitespace is not an exact gold
        # token span. Skip the auxiliary, do not invent a touching positive.
        if not selected or selected[0][1]!=a or selected[-1][2]!=b or any(x<a or y>b for _,x,y in selected):
            return None
        # Source context token i is at prompt position 2+i. Transition j has
        # successor j+1, so gold transition index is i+1, not i.
        group=sorted({i+1 for i,_,_ in selected})
        if not group:return None
        groups.append(group)
    expected=1 if record["task"]=="extract" else 2
    if len(groups)!=expected or (expected==2 and set(groups[0])&set(groups[1])):
        return None
    return dict(schema=PROFILE,row_sha=curriculum.digest(row),task=record["task"],query=start-1,groups=groups)


@dataclass(frozen=True)
class Prepared:
    per_row:tuple  # ordered tuple of (hop, tuple[visible gold transition])
    total_groups:int


def prepare_batch(rows,annotations,depth,copy_policy):
    """Precompute denominators across entire logical update, on CPU.

    The query is always the last prompt token; visible ordinary source tokens
    are independently derived from row framing. Gold labels only intersect V.
    Empty/masked groups skip. Ordered composition is not flattened into a
    union; depth <2 or either empty support skips the ordered example.
    """
    if copy_policy!="source" or type(depth) is not int or depth not in (0,1,2):
        raise ValueError("Retrieval supervision requires source copy and supported depth")
    if type(annotations) not in (list,tuple) or len(annotations)!=len(rows):
        raise ValueError("Retrieval labels must align to the logical batch")
    planned=[];count=0
    for row,meta in zip(rows,annotations):
        ids,start=row
        if meta is None:
            planned.append(());continue
        if (type(meta) is not dict or set(meta)!={"schema","row_sha","task","query","groups"}
            or meta["schema"]!=PROFILE or meta["row_sha"]!=curriculum.digest(row)
            or meta["query"]!=start-1 or meta["task"] not in ("extract","compose")):
            raise ValueError("Retrieval label identity/query mismatch")
        if type(meta["groups"]) not in (list,tuple) or len(meta["groups"])!=(1 if meta["task"]=="extract" else 2):
            raise ValueError("Malformed retrieval span groups")
        # No context, or noncanonical explicit source frame: no gold visible.
        if len(ids)<5 or ids[0]!=30000 or ids[1]!=30002:
            planned.append(());continue
        try:end=ids.index(7376,2)
        except ValueError:
            planned.append(());continue
        if end+1>=start-2 or ids[end+1]!=7375 or ids[start-2:start]!=[7376,7374]:
            planned.append(());continue
        visible={i-1 for i in range(2,min(end,start)) if ids[i] not in SPECIAL}
        gold=[]
        for group in meta["groups"]:
            if type(group) not in (list,tuple) or any(type(j) is not int for j in group):
                raise ValueError("Malformed transition indices")
            gold.append(tuple(sorted(set(group)&visible)))
        if not all(gold) or (meta["task"]=="compose" and (depth<2 or set(gold[0])&set(gold[1]))):
            planned.append(());continue
        groups=((max(1,depth)-1,gold[0]),) if meta["task"]=="extract" else ((0,gold[0]),(1,gold[1]))
        planned.append(groups);count+=len(groups)
    return Prepared(tuple(planned),count)


def marginal_loss(scores,visible,groups):
    """Sum one FP32 marginal negative log attention mass per labelled hop.

    Each group averages heads (not examples/tokens). V comes solely from
    causal source eligibility, G is loss-only. Skip no-valid intersections
    without inf-inf / NaN. The caller verifies the exact logical denominator.
    """
    if scores:
        zero=scores[0].new_zeros((),dtype=torch.float32)
    else:
        zero=torch.zeros((),device=visible.device,dtype=torch.float32)
    if visible.ndim!=2 or visible.shape[0]!=1 or visible.dtype!=torch.bool:
        raise ValueError("Retrieval trace expects one prompt query")
    total=zero;count=0
    for hop,indices in groups:
        if not 0<=hop<len(scores):continue
        selected=scores[hop].float()
        if selected.ndim!=3 or tuple(selected.shape[1:])!=tuple(visible.shape):
            raise ValueError("Retrieval score geometry differs from source mask")
        allowed=[j for j in indices if 0<=j<visible.shape[-1]]
        if not allowed:continue
        positives=torch.zeros_like(visible)
        positives[0,allowed]=True
        positives=positives & visible
        if not bool(positives.any().item()):continue
        # FP32 stable logsumexp; mask out all non-source/future positions.
        den=torch.logsumexp(selected.masked_fill(~visible[None],-torch.inf),-1)
        num=torch.logsumexp(selected.masked_fill(~positives[None],-torch.inf),-1)
        total=total+(den-num).mean()
        count+=1
    return total,count

"""Explicit read-only exact-text holdout comparison; never used by training."""
import argparse,hashlib,json,re,gc,os,struct
from pathlib import Path
from . import production_data as data,reviewed_corpus
from .release_stage import ordinary
from .rc_lifecycle import require_usable

def _prompt_key(ids,start):
    """Collision-free compact prompt representation; all admitted IDs fit uint16."""
    return struct.pack(f"<{start}H", *ids[:start])


def holdout(path,pin,train,maximum,exclusions=None):
    if type(pin) is not str or not re.fullmatch(r"[a-f0-9]{64}",pin):raise ValueError("Independently reviewed holdout SHA required")
    if type(maximum) is not int or not 1<=maximum<=512:raise ValueError("Maximum heldout rows must be 1..512")
    p=ordinary(path,directory=False)
    if p.stat().st_size>64*1024**2:raise ValueError("Holdout byte cap exceeded")
    forbidden=set()
    for row in train:
        ids,start=data.validate_example(row.get("ids"),row.get("resp_start"))
        forbidden.add(_prompt_key(ids,start))
    # Compact keys preserve exact overlap checks (no probabilistic digest index).
    # If requested, independently compare the complete existing exclusion hash index.
    if exclusions is not None and type(exclusions) is not set:
        raise ValueError("Invalid independently pinned exclusion index")
    remaining=None if exclusions is None else set(exclusions)
    seen=set();rows=[];h=hashlib.sha256();size=0
    with p.open("rb") as f:
        opened=data._identity(os.fstat(f.fileno()))
        while line:=f.readline(data.MAX_LINE+1):
            size+=len(line)
            if len(line)>data.MAX_LINE or size>64*1024**2:raise ValueError("Holdout line/byte cap exceeded")
            h.update(line);row=data._json(line);ids,start=data.validate_example(row.get("ids"),row.get("resp_start"))
            key=_prompt_key(ids,start)
            if key in forbidden or key in seen:raise ValueError("Exact prompt overlap with train or duplicate holdout")
            seen.add(key)
            if remaining is not None:
                exact=reviewed_corpus.prompt_hash(ids,start)
                if exact not in remaining:
                    raise ValueError("Heldout prompts differ from the independently pinned exclusion index")
                remaining.remove(exact)
            if len(rows)<maximum:rows.append((ids[:start],ids[start:-2]))
        if data._identity(os.fstat(f.fileno()))!=opened:raise ValueError("Holdout changed during read")
    ordinary(p,directory=False)
    if data._identity(p.stat())!=opened or h.hexdigest()!=pin or not rows:raise ValueError("Holdout pin/identity/count mismatch")
    if remaining:
        raise ValueError("Heldout prompts differ from the independently pinned exclusion index")
    return rows,len(seen)
def score(model,head,rows,limit):
    require_usable(model,head)
    # Dataset admission and --help must not require private model/tokenizer assets.
    from . import rc_chat
    from .chat import generate
    correct=[]
    for prompt,target in rows:
        gold=rc_chat.frozen.TOKEN.decode(target,skip_special_tokens=True)
        if not gold:raise ValueError("Empty decoded holdout answer")
        # No expected answer passed to model: public autoregressive generation only.
        pred="".join(generate(model,head,prompt,limit))
        correct.append(pred==gold)
    return correct
def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--manifest-sha",required=True);p.add_argument("--adapter",required=True)
    p.add_argument("--holdout",required=True,type=Path);p.add_argument("--holdout-sha",required=True)
    p.add_argument("--max-items",type=int,default=32);p.add_argument("--limit",type=int,default=48)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--reviewed-corpus",type=Path);p.add_argument("--reviewed-sha")
    a=p.parse_args()
    try:
        from . import rc_chat
        from .checkpoint_rc import adapter_info
        from .train_rc import directory
        if not 1<=a.limit<=128:raise ValueError("Limit must be 1..128")
        rc_chat.verify_source(a.manifest_sha)
        info=adapter_info(directory(a.adapter));cfg=info["training"]
        if cfg.get("rc_manifest")!=a.manifest_sha:raise ValueError("Adapter belongs to another RC release")
        exclusions=None
        if cfg.get("reviewed_corpus") is not None:
            if a.reviewed_corpus is None or a.reviewed_sha is None:raise ValueError("Reviewed adapter requires its exact corpus and SHA for evaluation")
            train,receipt,exclusions=reviewed_corpus.admit(a.reviewed_corpus,a.reviewed_sha,include_exclusions=True)
            if receipt!=cfg["reviewed_corpus"] or receipt["dataset_sha256"]!=cfg.get("dataset"):
                raise ValueError("Reviewed corpus identity differs from adapter")
        else:
            if a.reviewed_corpus is not None or a.reviewed_sha is not None:raise ValueError("Reviewed corpus does not belong to this adapter")
            train,_=data.prepared(data.ROOT/"continuation_data"/"v2-sft","train")
        rows,total=holdout(a.holdout,a.holdout_sha,train,a.max_items,exclusions);del train
        # The same immutable ordered rows/limit are used for both modes.
        base,head,meta=rc_chat.load_model(a.manifest_sha,None,"cpu",a.threads)
        first=score(base,head,rows,a.limit);del base,head;gc.collect()
        model,head,meta=rc_chat.load_model(a.manifest_sha,a.adapter,"cpu",a.threads)
        if meta["checkpoint_sha"]!=info["sha256"]:raise ValueError("Adapter changed during evaluation; retry")
        second=score(model,head,rows,a.limit)
        print(json.dumps({"state":"EVALUATED","scope":"CPU exact text only; exact prompt overlap checked, semantic contamination not proved",
          "holdout_sha":a.holdout_sha,"selected_rows":len(rows),"holdout_rows":total,"base_correct":sum(first),"candidate_correct":sum(second),
          "gained":sum(not x and y for x,y in zip(first,second)),"lost":sum(x and not y for x,y in zip(first,second)),"adapter":meta,"limit":a.limit},sort_keys=True))
    except (OSError,ValueError,TypeError,KeyError,RuntimeError) as exc:p.error(str(exc))
if __name__=="__main__":main()

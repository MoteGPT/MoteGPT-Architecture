"""Prepare and read an additive cleaned legacy holdout. No training or inference."""
import argparse
import gzip
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

D=Path(__file__).resolve().parent
ROOT=D.parent
OUT=ROOT/"continuation_data/eval_integrity_v1"
TRAIN= D/"train.jsonl.gz"
TEACHER=D/"teacher.jsonl"
OLD=ROOT/"data_big/sft_train.jsonl"


def rows(path):
    opener=gzip.open if path.suffix==".gz" else open
    with opener(path,"rt",encoding="utf-8-sig") as f:
        yield from (json.loads(s) for s in f if s.strip())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def normalized(text):
    return " ".join(re.findall(r"[^\W_]+|[=<>+\-*/]",text.casefold().replace("ё","е")))


def exact(q,c=""):
    return (normalized(q),normalized(c))


def structural(z):
    g=z.get("group")
    if g not in ("math","python","rephrase") or z.get("context"):return None
    q=z["q"]
    nums=tuple(map(int,re.findall(r"\d+",q)))
    try:a=int(z.get("a",""))
    except (TypeError,ValueError):return None
    if g=="math" and len(nums)==2:
        add="+" in q or "сумм" in q.casefold() or "книг" in q.casefold()
        if a==(sum(nums) if add else abs(nums[0]-nums[1])):
            return ("sum" if add else "difference", *sorted(nums))
    if g=="python" and len(nums)>=3 and a==max(nums[:3]):
        return ("py_max",*sorted(nums[:3]))
    if g=="rephrase" and len(nums)==2 and a==max(nums):
        return ("comparison",*sorted(nums))
    return None


def unpack(z,tok):
    if "q" in z:return z["q"],z.get("context","")
    head=z["ids"][:z["resp_start"]]
    i=head.index(7375)+1
    q=tok.decode(head[i:head.index(7376,i)])
    c=""
    if 30002 in head[:i]:
        j=head.index(30002)+1
        c=tok.decode(head[j:head.index(7376,j)])
    return q,c


def plan():
    from tokenizer_v2 import load_tokenizer
    tok=load_tokenizer()
    dev=list(rows(D/"dev.jsonl.gz"))
    test=list(rows(D/"test.jsonl.gz"))
    candidates=dev+test
    target_exact={exact(z["q"],z.get("context","")) for z in candidates}
    target_struct={s for z in candidates if (s:=structural(z)) is not None}
    blocked_exact=set(); blocked_struct=set(); checks={}
    for file in (TRAIN,TEACHER,OLD):
        n=skipped=0
        for z in rows(file):
            n+=1
            try:k=exact(*unpack(z,tok))
            except (KeyError,ValueError):skipped+=1;continue
            if k in target_exact:blocked_exact.add(k)
            s=structural(z)
            if s in target_struct:blocked_struct.add(s)
        checks[str(file.relative_to(ROOT))]={"records":n,"undecodable":skipped,"sha256":sha(file)}
    result={}; stats={}; prior=set(); prior_sem=set()
    for split,records in (("dev",dev),("test",test)):
        kept=[]; ct=Counter()
        for z in records:
            k=exact(z["q"],z.get("context","")); s=structural(z)
            if k in blocked_exact or k in prior:ct["exact_overlap"]+=1
            elif s is not None and (s in blocked_struct or s in prior_sem):ct["structural_overlap"]+=1
            else:
                kept.append(z);prior.add(k)
                if s is not None:prior_sem.add(s)
        result[split]=kept
        stats[split]={"input":len(records),"kept":len(kept),"excluded":dict(ct)}
    return result,stats,checks


def build():
    if OUT.exists():raise FileExistsError("Cleaned holdout already exists")
    stage=OUT.with_name(OUT.name+".building")
    if stage.exists():raise FileExistsError("Staging directory already exists")
    result,stats,checks=plan()
    stage.mkdir()
    for split in result:
        f=stage/(split+".jsonl")
        with f.open("x",encoding="utf8",newline="\n") as out:
            for z in result[split]:out.write(json.dumps(z,ensure_ascii=False,separators=(",",":"))+"\n")
        stats[split]["sha256"]=sha(f)
        stats[split]["original_sha256"]=sha(D/(split+".jsonl.gz"))
    manifest={"scope":"cleaned historical holdout, not a sealed independent benchmark",
              "limits":"Excludes normalized exact overlap and recognized arithmetic/max/comparison operands with the examined training sources. Historical test was already inspected; semantic overlap elsewhere is unknown.",
              "checks":checks,"splits":stats}
    with (stage/"manifest.json").open("x",encoding="utf8") as out:
        json.dump(manifest,out,ensure_ascii=False,indent=2)
    stage.rename(OUT)
    return manifest


def load_split(split):
    if split not in ("dev","test"):raise ValueError("Unsupported evaluation split")
    manifest=json.loads((OUT/"manifest.json").read_text(encoding="utf8"))
    for rel,details in manifest["checks"].items():
        source=(ROOT/rel.replace("\\","/")).resolve(strict=True)
        if not source.is_relative_to(ROOT) or sha(source)!=details["sha256"]:
            raise ValueError("Historical comparison input changed; rebuild the cleaned evaluation")
    meta=manifest["splits"][split]
    f=OUT/(split+".jsonl")
    if sha(f)!=meta["sha256"]:raise ValueError("Evaluation split fingerprint differs")
    result=list(rows(f))
    if len(result)!=meta["kept"]:raise ValueError("Evaluation split count differs")
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=("build","verify"))
    a=ap.parse_args()
    if a.action=="build":report=build()
    else:
        recomputed,stats,_=plan()
        if any(recomputed[k]!=load_split(k) for k in ("dev","test")):
            raise ValueError("Cleaned holdout does not reproduce")
        report=stats
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=="__main__":main()

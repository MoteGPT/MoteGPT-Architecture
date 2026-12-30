"""One-read, train-only corpus admission for the isolated MoteGPT RC."""
from hashlib import sha256
import json
from pathlib import Path
import os
import re
from .release_stage import ordinary, read_ordinary

ROOT=Path(__file__).resolve().parents[1]
TOKENIZER_SHA="58c1e4ea3b27fbe66a2f2eabf72e77fad5257631780f6cd52543779fd0233389"
TRAIN_SHA="97a0627104ea1917b5a01fe02f03c6af21ab6bd7243f3d044aa9c5d5d376792e"
SPECIAL={7374,7375,7376,30000,30001,30002}
VOCAB=30003
MAX_BYTES=256*1024**2
MAX_LINE=32768
MAX_ROWS=1000000

def _unique(items):
    result={}
    for key,value in items:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key]=value
    return result

def _json(raw):
    obj=json.loads(raw.decode("utf-8"), object_pairs_hook=_unique,
                   parse_constant=lambda v: (_ for _ in ()).throw(ValueError("Nonfinite JSON constant")))
    if type(obj) is not dict:
        raise ValueError("Expected JSON object")
    return obj

def validate_example(ids,start):
    if (type(ids) is not list or type(start) is not int or
        not 5<=start<len(ids)-2 or not len(ids)<=2049 or
        any(type(t) is not int or not 0<=t<VOCAB for t in ids)):
        raise ValueError("Invalid pretokenized example")
    if ids[0]!=30000 or ids[start-2:start]!=[7376,7374] or ids[-2:]!=[7376,30001]:
        raise ValueError("Example framing differs from tokenizer contract")
    prefix=ids[1:start-2]
    if prefix[0]==30002:
        if prefix.count(7375)!=1:
            raise ValueError("Missing or repeated user role")
        u=prefix.index(7375)
        if u<3 or prefix[u-1]!=7376 or u+1>=len(prefix):
            raise ValueError("Empty context or user role")
        context=prefix[1:u-1]; user=prefix[u+1:]
        if any(t in SPECIAL for t in context) or any(t in SPECIAL for t in user):
            raise ValueError("Unexpected reserved token in prompt")
    elif prefix[0]==7375:
        if len(prefix)<2 or any(t in SPECIAL for t in prefix[1:]):
            raise ValueError("Empty user role or reserved token in prompt")
    else:
        raise ValueError("Unexpected prompt role")
    if any(t in SPECIAL for t in ids[start:-2]):
        raise ValueError("Unexpected reserved target token")
    return ids,start

def _identity(st):
    return st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns

def _read_pinned(base,expected_sha):
    """Internal testable primitive; public prepared() always pins real train."""
    base=ordinary(base,directory=True)
    manifest=_json(read_ordinary(base/"manifest.json",4*1024**2))
    tokenizer=manifest.get("tokenizer")
    outputs=manifest.get("outputs")
    if type(tokenizer) is not dict or tokenizer.get("sha256")!=TOKENIZER_SHA or type(outputs) is not dict:
        raise ValueError("Prepared train manifest/tokenizer mismatch")
    meta=outputs.get("train.jsonl")
    if (type(meta) is not dict or type(meta.get("examples")) is not int or
        not 1<=meta["examples"]<=MAX_ROWS or type(meta.get("sha256")) is not str or
        not re.fullmatch(r"[a-f0-9]{64}",meta["sha256"]) or meta["sha256"]!=expected_sha):
        raise ValueError("Train manifest count or pinned SHA mismatch")
    p=ordinary(base/"train.jsonl",directory=False)
    initial=p.stat()
    if not 1<=initial.st_size<=MAX_BYTES:
        raise ValueError("Train byte size outside allowed range")
    digest=sha256();rows=[];bytes_seen=0
    # Hash precisely the bytes parsed, not a second file handle.
    with p.open("rb") as stream:
        opened=os.fstat(stream.fileno())
        if _identity(opened)!=_identity(initial):
            raise ValueError("Train changed before open")
        while line:=stream.readline(MAX_LINE+1):
            bytes_seen+=len(line)
            if len(line)>MAX_LINE or bytes_seen>MAX_BYTES or len(rows)>=meta["examples"]:
                raise ValueError("Train line/row/byte cap exceeded")
            digest.update(line)
            row=_json(line)
            validate_example(row.get("ids"),row.get("resp_start"))
            rows.append(row)
        if _identity(os.fstat(stream.fileno()))!=_identity(opened):
            raise ValueError("Train changed while reading")
    ordinary(p,directory=False)
    if _identity(p.stat())!=_identity(initial) or bytes_seen!=initial.st_size:
        raise ValueError("Train path changed while reading")
    got=digest.hexdigest()
    if got!=expected_sha or len(rows)!=meta["examples"]:
        raise ValueError("Prepared train fingerprint/count mismatch")
    return rows,got

def prepared(root,split):
    if split!="train":
        raise ValueError("Production trainer admits only its canonical train split")
    base=Path(root)
    if base!=ROOT/"continuation_data"/"v2-sft":
        raise ValueError("Expected canonical project train directory")
    return _read_pinned(base,TRAIN_SHA)

if __name__=="__main__":
    rows,fingerprint=prepared(ROOT/"continuation_data"/"v2-sft","train")
    print(json.dumps({"state":"PINNED_TRAIN_VERIFIED","rows":len(rows),"sha256":fingerprint,
        "assistant_targets":sum(len(r["ids"])-r["resp_start"] for r in rows)},sort_keys=True))

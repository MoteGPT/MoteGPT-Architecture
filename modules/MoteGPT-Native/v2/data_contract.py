"""Pure validation and fingerprint helpers for prepared MoteGPT datasets."""
from hashlib import file_digest
import json
from pathlib import Path

SPECIAL={7374,7375,7376,30000,30001,30002}
VOCAB=30003
TOKENIZER_SHA="58c1e4ea3b27fbe66a2f2eabf72e77fad5257631780f6cd52543779fd0233389"
ROOT=Path(__file__).resolve().parent.parent


def sha(path):
    with path.open("rb") as f:return file_digest(f,"sha256").hexdigest()


def validate_example(ids,start):
    if (type(ids) is not list or type(start) is not int or not 5<=start<len(ids)-2
            or not len(ids)<=2049 or any(type(t) is not int or not 0<=t<VOCAB for t in ids)):
        raise ValueError("Invalid pretokenized example")
    if ids[0]!=30000 or ids[start-2:start]!=[7376,7374] or ids[-2:]!=[7376,30001]:
        raise ValueError("Example framing differs from the tokenizer contract")
    prefix=[t for t in ids[1:start-2] if t in SPECIAL]
    if prefix not in ([7375],[30002,7376,7375]) or any(t in SPECIAL for t in ids[start:-2]):
        raise ValueError("Unexpected reserved token inside user/context or target")
    return ids,start


def prepared(root,split):
    if split not in {"train","val","test"}:raise ValueError("Unsupported corpus split")
    base=Path(root).resolve(strict=True)
    if not base.is_relative_to(ROOT/"continuation_data"):
        raise ValueError("Corpus must be in the project continuation_data")
    manifest=json.loads((base/"manifest.json").read_text(encoding="utf8"))
    if manifest["tokenizer"]["sha256"]!=TOKENIZER_SHA:raise ValueError("Corpus tokenizer mismatch")
    p=base/(split+".jsonl")
    meta=manifest["outputs"][p.name]
    if p.resolve()!=p or p.stat().st_size>256*1024**2 or sha(p)!=meta["sha256"]:
        raise ValueError("Prepared corpus fingerprint mismatch")
    out=[]
    with p.open(encoding="utf8") as f:
        for line in f:
            if len(line)>32768:raise ValueError("Example is too large")
            row=json.loads(line)
            validate_example(row["ids"],row["resp_start"])
            out.append(row)
    if len(out)!=meta["examples"] or not out:raise ValueError("Corpus split count mismatch")
    return out,meta["sha256"]

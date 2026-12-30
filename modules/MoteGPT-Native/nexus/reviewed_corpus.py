"""Owner-reviewed local pretokenized corpus: fixed target + retain, no label access to holdout."""
import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
import random
import re
from .production_data import _json, validate_example, MAX_LINE, TOKENIZER_SHA
from .release_stage import ordinary, read_ordinary

SCHEMA="motegpt-reviewed-corpus-v1"
MAX_BYTES=32*1024**2
MAX_ROWS=50_000
MAX_TOKENS=2_000_000
FILES=("target.jsonl","retain.jsonl","excluded.jsonl")

def digest(raw):return hashlib.sha256(raw).hexdigest()
def canonical(value):return json.dumps(value,ensure_ascii=True,sort_keys=True,separators=(",",":")).encode("ascii")
def pin_ok(pin):return type(pin) is str and re.fullmatch(r"[a-f0-9]{64}",pin) is not None
def prompt_hash(ids,start):return digest(canonical(ids[:start]))

def _lines(raw):
    # LF or CRLF records, no embedded CR, blank lines or missing final LF.
    if not raw.endswith(b"\n"):raise ValueError("JSONL requires final LF")
    for line in raw.split(b"\n")[:-1]:
        if line.endswith(b"\r"):line=line[:-1]
        if not line or len(line)>MAX_LINE or b"\r" in line:raise ValueError("Bad JSONL line")
        yield _json(line)

def _training(raw):
    rows=[];seen=set();tokens=0
    for row in _lines(raw):
        if set(row)!={"ids","resp_start"}:raise ValueError("Unexpected train row fields")
        ids,start=validate_example(row["ids"],row["resp_start"])
        h=prompt_hash(ids,start)
        if h in seen:raise ValueError("Duplicate prompt within train file")
        seen.add(h);rows.append(row);tokens+=len(ids)
        if len(rows)>MAX_ROWS or tokens>MAX_TOKENS:raise ValueError("Corpus row/token cap exceeded")
    if not rows:raise ValueError("Empty train file")
    return rows,seen,tokens

def _index(raw):
    seen=set()
    for row in _lines(raw):
        if set(row)!={"prompt_sha256"} or not pin_ok(row["prompt_sha256"]):raise ValueError("Bad exclusion index record")
        h=row["prompt_sha256"]
        if h in seen:raise ValueError("Duplicate exclusion index record")
        seen.add(h)
        if len(seen)>MAX_ROWS:raise ValueError("Exclusion row cap exceeded")
    if not seen:raise ValueError("Empty exclusion index")
    return seen

def _provenance(s):
    return type(s) is str and 1<=len(s)<=512 and s==s.strip() and s.isprintable()

def _inspect(base,meta=None):
    rows=[];seen=set();token_count=0;facts={}
    for name in FILES:
        raw=read_ordinary(base/name,MAX_BYTES)
        sha=digest(raw)
        if meta is not None and sha!=meta[name]["sha256"]:raise ValueError("Corpus file SHA mismatch: "+name)
        if name=="excluded.jsonl":
            hashes=_index(raw);count=len(hashes)
        else:
            group,hashes,n=_training(raw);rows.extend(group)
            token_count+=n;count=len(group)
            if len(rows)>MAX_ROWS or token_count>MAX_TOKENS:raise ValueError("Combined corpus row/token cap exceeded")
        if seen&hashes:raise ValueError("Exact prompt overlap between target, retain or exclusions")
        seen.update(hashes)
        if meta is not None and count!=meta[name]["rows"]:raise ValueError("Row count mismatch: "+name)
        facts[name]={"sha256":sha,"rows":count}
    return rows,facts,token_count,hashes

def propose(base,target_source,retain_source,exclusion_source):
    base=ordinary(base,directory=True)
    prov=dict(zip(FILES,(target_source,retain_source,exclusion_source)))
    if not all(_provenance(s) for s in prov.values()):raise ValueError("Each source requires printable provenance")
    _,facts,_,_=_inspect(base)
    for k in FILES:facts[k]["provenance"]=prov[k]
    return {"schema":SCHEMA,"tokenizer_sha256":TOKENIZER_SHA,"files":facts}

def admit(base,expected_manifest,*,include_exclusions=False):
    if not pin_ok(expected_manifest):raise ValueError("Independent reviewed manifest SHA required")
    base=ordinary(base,directory=True)
    raw=read_ordinary(base/"manifest.json",64*1024)
    if digest(raw)!=expected_manifest:raise ValueError("Reviewed manifest SHA mismatch")
    manifest=_json(raw)
    if (set(manifest)!={"schema","tokenizer_sha256","files"} or manifest["schema"]!=SCHEMA or
        manifest["tokenizer_sha256"]!=TOKENIZER_SHA or type(manifest["files"]) is not dict or set(manifest["files"])!=set(FILES)):
        raise ValueError("Invalid reviewed manifest schema/tokenizer")
    meta=manifest["files"]
    for k in FILES:
        v=meta[k]
        if (type(v) is not dict or set(v)!={"sha256","rows","provenance"} or not pin_ok(v["sha256"]) or
            type(v["rows"]) is not int or not 1<=v["rows"]<=MAX_ROWS or not _provenance(v["provenance"])):
            raise ValueError("Invalid reviewed metadata: "+k)
    rows,facts,tokens,exclusions=_inspect(base,meta)
    receipt={"manifest_sha256":expected_manifest,"dataset_sha256":digest(canonical(
        [[name,facts[name]["sha256"]] for name in FILES])),
        "tokenizer_sha256":TOKENIZER_SHA,"files":meta,"train_tokens_with_BOS":tokens,
        "sampling":"seeded-permutation-cycle-v1"}
    return (rows,receipt,exclusions) if include_exclusions else (rows,receipt)

def order_rows(rows,seed):
    ordered=list(rows);random.Random(seed).shuffle(ordered);return ordered

def batch_rows(source,step,batch):
    # Equal row exposure per complete cycle. No procedural rows or filtering.
    return [source[((step-1)*batch+i)%len(source)] for i in range(batch)]

def make_index(path,pin):
    if not pin_ok(pin):raise ValueError("Independent holdout file SHA required")
    raw=read_ordinary(path,MAX_BYTES)
    if digest(raw)!=pin:raise ValueError("Holdout SHA mismatch")
    _,seen,_=_training(raw)
    # Only hashes are exported. No labels or original prompts present.
    return "".join(json.dumps({"prompt_sha256":h},sort_keys=True)+"\n" for h in sorted(seen))

def tokenize_text(path,pin,tokenizer_path):
    """Convert explicitly pinned text JSONL with the exact native BPE, no truncation."""
    if not pin_ok(pin):raise ValueError("Independent source SHA required")
    raw=read_ordinary(path,MAX_BYTES)
    if digest(raw)!=pin:raise ValueError("Text source SHA mismatch")
    tok_raw=read_ordinary(tokenizer_path,4*1024**2)
    if digest(tok_raw)!=TOKENIZER_SHA:raise ValueError("Native tokenizer SHA mismatch")
    from tokenizers import Tokenizer
    from .production_data import SPECIAL,VOCAB
    tok=Tokenizer.from_str(tok_raw.decode("utf-8"))
    if tok.get_vocab_size()!=VOCAB:raise ValueError("Native tokenizer vocabulary mismatch")
    def encode(s,allow_empty=False):
        if type(s) is not str or len(s)>16000 or (not allow_empty and not s.strip()) or (s and not s.strip()):
            raise ValueError("Expected bounded nonempty role text (context may be empty)")
        ids=tok.encode(s).ids
        if any(t in SPECIAL for t in ids) or (s and not ids):raise ValueError("Reserved token or empty encoded role")
        return ids
    out=[];total_tokens=0;total_bytes=0
    for row in _lines(raw):
        if set(row) not in ({"user","assistant"},{"context","user","assistant"}):
            raise ValueError("Text row must contain user/assistant and optional context only")
        ctx=encode(row.get("context",""),True);user=encode(row["user"]);answer=encode(row["assistant"])
        prefix=[30000]+([30002]+ctx+[7376] if ctx else [])+[7375]+user+[7376,7374]
        ids=prefix+answer+[7376,30001]
        validate_example(ids,len(prefix))
        encoded=canonical({"ids":ids,"resp_start":len(prefix)})+b"\n"
        total_tokens+=len(ids);total_bytes+=len(encoded)
        if len(out)>=MAX_ROWS or total_tokens>MAX_TOKENS or total_bytes>MAX_BYTES:raise ValueError("Encoded corpus row/token/byte cap exceeded")
        out.append(encoded)
    result=b"".join(out)
    if len(result)>MAX_BYTES:raise ValueError("Encoded corpus byte cap exceeded")
    _training(result)
    return result.decode("ascii")

def _emit(text,output,expected_name):
    if output is None:
        print(text,end="");return
    parent=ordinary(output.parent,directory=True)
    if output!=parent/expected_name:raise ValueError("Output must be an absolute path ending in "+expected_name)
    # Prepare a complete ASCII file, then publish it with a single no-replace
    # link operation. Never truncate existing reviewed data. On filesystems not
    # supporting hardlinks, fail closed. Brief dual-link state is inadmissible.
    fd,tmp=tempfile.mkstemp(prefix=".mote-reviewed-",dir=parent)
    try:
        with os.fdopen(fd,"wb") as stream:
            stream.write(text.encode("ascii"));stream.flush();os.fsync(stream.fileno())
        os.link(tmp,output)
    finally:
        os.unlink(tmp)

def main():
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    sub=parser.add_subparsers(dest="action",required=True)
    p=sub.add_parser("tokenize");p.add_argument("--source",required=True,type=Path);p.add_argument("--source-sha",required=True);p.add_argument("--tokenizer",required=True,type=Path);p.add_argument("--output",required=True,type=Path)
    p=sub.add_parser("index");p.add_argument("--holdout",required=True,type=Path);p.add_argument("--holdout-sha",required=True);p.add_argument("--output",type=Path)
    p=sub.add_parser("propose");p.add_argument("--directory",required=True,type=Path)
    p.add_argument("--target-source",required=True);p.add_argument("--retain-source",required=True);p.add_argument("--exclusion-source",required=True);p.add_argument("--output",type=Path)
    p=sub.add_parser("verify");p.add_argument("--directory",required=True,type=Path);p.add_argument("--reviewed-sha",required=True)
    a=parser.parse_args()
    try:
        if a.action=="tokenize":
            if a.output.name not in ("target.jsonl","retain.jsonl","holdout.jsonl"):raise ValueError("Expected target.jsonl, retain.jsonl or holdout.jsonl output")
            _emit(tokenize_text(a.source,a.source_sha,a.tokenizer),a.output,a.output.name)
        elif a.action=="index":_emit(make_index(a.holdout,a.holdout_sha),a.output,"excluded.jsonl")
        elif a.action=="propose":_emit(json.dumps(propose(a.directory,a.target_source,a.retain_source,a.exclusion_source),ensure_ascii=True,indent=2)+"\n",a.output,"manifest.json")
        else:
            _,receipt=admit(a.directory,a.reviewed_sha)
            print(json.dumps({"state":"REVIEWED_CORPUS_VERIFIED","receipt":receipt},ensure_ascii=True,sort_keys=True))
    except (OSError,ValueError,TypeError,KeyError) as exc:parser.error(str(exc))
if __name__=="__main__":main()

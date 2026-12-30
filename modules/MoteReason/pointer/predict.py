"""Public bounded P1 predictor. Only learned cross-attention recurrence.
No symbolic graph traversal, teacher, external service, or arbitrary shell access.
"""
from __future__ import annotations
import argparse,hashlib,io,json,re,time,zipfile
from pathlib import Path
import numpy as np
import torch
from pointer import PointerLoop,SYMBOLS
from pointer_eval import rollout

MAX_BYTES=1<<20
HEX=re.compile(r"^[0-9a-f]{64}$")
def integer(x):
    return isinstance(x,(int,np.integer)) and not isinstance(x,(bool,np.bool_))
def validate_table(source,dest,start,hops):
    src=list(source);dst=list(dest)
    if len(src)!=SYMBOLS or len(dst)!=SYMBOLS or not all(integer(x) for x in src+dst):
        raise ValueError("source and destination must each contain exactly 16 integers")
    if set(src)!=set(range(SYMBOLS)):
        raise ValueError("source table must be a permutation of all symbols 0..15")
    if any(not 0<=x<SYMBOLS for x in dst):
        raise ValueError("destination values must each be 0..15")
    if not integer(start) or not 0<=start<SYMBOLS:
        raise ValueError("start 0..15 required")
    if not integer(hops) or not 1<=hops<=8:
        raise ValueError("requested hops 1..8 required")
    return src,dst,int(start),int(hops)

def bounded_read(path,limit):
    with Path(path).open("rb") as f:raw=f.read(limit+1)
    if len(raw)>limit:raise ValueError("artifact too large")
    return raw

def load_pinned(artifact,expected_sha=None):
    """Read bytes once; verify SHA before decoding. Optional explicit user pin.
    The local RESULT file is a receipt, not a signature.
    """
    artifact=Path(artifact)
    if expected_sha is None:
        r=json.loads(bounded_read(artifact/"RESULT.json",MAX_BYTES))
        if r.get("arm")!="query_loop" or r.get("params")!=28800:
            raise ValueError("expected P1 query_loop receipt (or explicit --sha256)")
        expected_sha=r.get("weight_sha")
    if not isinstance(expected_sha,str) or not HEX.fullmatch(expected_sha):
        raise ValueError("expected lowercase SHA256 digest")
    raw=bounded_read(artifact/"weights.npz",MAX_BYTES)
    actual=hashlib.sha256(raw).hexdigest()
    if actual!=expected_sha:raise ValueError("checkpoint SHA256 mismatch")
    m=PointerLoop()
    st=m.state_dict()
    # Restrict archive member names, uncompressed sizes, and count before NumPy decode.
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        entries=z.infolist()
        if len(entries)!=len(st) or {i.filename for i in entries}!={k+".npy" for k in st} or sum(i.file_size for i in entries)>MAX_BYTES:
            raise ValueError("checkpoint archive members or sizes mismatch")
    with np.load(io.BytesIO(raw),allow_pickle=False) as z:
        if set(z.files)!=set(st):raise ValueError("checkpoint keys mismatch")
        d={}
        for k,v in st.items():
            a=z[k]
            if a.shape!=tuple(v.shape) or a.dtype!=np.float32 or not np.isfinite(a).all():
                raise ValueError("checkpoint shape/dtype/nonfinite violation")
            d[k]=torch.from_numpy(a.copy())
    m.load_state_dict(d,strict=True);m.eval()
    return m,actual

@torch.inference_mode()
def predict(artifact,source,dest,start,hops,expected_sha=None):
    src,dst,start,hops=validate_table(source,dest,start,hops)
    m,digest=load_pinned(artifact,expected_sha)
    a=torch.tensor([src],dtype=torch.long)
    b=torch.tensor([dst],dtype=torch.long)
    s=torch.tensor([start],dtype=torch.long)
    stamp=time.perf_counter()
    logits=rollout(m,a,b,s,hops,1 if hops==1 else 3)
    if not torch.isfinite(logits).all():raise RuntimeError("nonfinite predictions")
    p=logits.softmax(-1)[0]
    prob,pred=p.max(-1)
    chain=pred.tolist()
    return {"start":start,"requested_hops":hops,"predicted_chain":chain,"answer":chain[-1],
            "softmax_max_not_calibrated":prob.tolist(),"actual_body_calls":hops,
            "seconds_inference_only":time.perf_counter()-stamp,"weight_sha":digest,
            "scope":"P1 synthetic 16-symbol graph predictor; requested depth explicit; no symbolic solver in prediction"}

def parse_list(text):
    if not isinstance(text,str) or len(text)>256:raise ValueError("invalid table string")
    try:return [int(x) for x in text.split(",")]
    except ValueError as e:raise ValueError("comma-separated integers required") from e

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifact",type=Path,required=True,help="Directory with weights.npz and RESULT.json")
    p.add_argument("--source",default=",".join(str(i) for i in range(SYMBOLS)))
    p.add_argument("--dest",required=True)
    p.add_argument("--start",type=int,required=True)
    p.add_argument("--hops",type=int,required=True)
    p.add_argument("--sha256",help="Optional explicit user-supplied expected digest (otherwise read local receipt)")
    a=p.parse_args()
    torch.set_num_threads(1)
    try:out=predict(a.artifact,parse_list(a.source),parse_list(a.dest),a.start,a.hops,a.sha256)
    except (ValueError,OSError,json.JSONDecodeError,zipfile.BadZipFile) as e:p.error(str(e))
    print(json.dumps(out,ensure_ascii=False,indent=2))
if __name__=="__main__":main()

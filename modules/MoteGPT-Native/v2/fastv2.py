"""Validated mmap cache reader; no implicit training entry point."""
import json
from pathlib import Path
import numpy as np
from pilot import torch,D,MoteGPT,V2
from data_contract import TOKENIZER_SHA,sha,VOCAB
OUT=D.parent/"continuation_data/motegpt_cache"


class Corpus:
    def __init__(self,name):
        if name not in ("train","val","test") or OUT.resolve(strict=True)!=OUT:
            raise ValueError("Run the versioned cache builder first")
        manifest=json.loads((OUT/"manifest.json").read_text(encoding="utf8"))
        if manifest["version"]!=1 or manifest["tokenizer_sha256"]!=TOKENIZER_SHA:
            raise ValueError("Cache tokenizer mismatch")
        info=manifest["splits"][name]
        root=(D.parent/manifest["corpus_dir"]).resolve(strict=True)
        if not root.is_relative_to(OUT.parent) or (root/(name+".jsonl")).resolve()!=root/(name+".jsonl"):
            raise ValueError("Cache source path changed")
        if sha(root/(name+".jsonl"))!=info["source_sha256"]:
            raise ValueError("Cache source fingerprint mismatch")
        fp=OUT/(name+"_ids.npy");ip=OUT/(name+"_idx.npy")
        if any(p.resolve()!=p for p in (fp,ip)) or sha(fp)!=info["ids_sha256"] or sha(ip)!=info["idx_sha256"]:
            raise ValueError("Cache fingerprint mismatch")
        self.arr=np.load(fp,mmap_mode="r",allow_pickle=False)
        self.idx=np.load(ip,mmap_mode="r",allow_pickle=False)
        if (self.arr.dtype!=np.dtype("<u2") or self.arr.ndim!=1 or self.idx.dtype!=np.dtype("<i8")
                or self.idx.ndim!=2 or self.idx.shape!=(info["rows"],3) or not len(self.idx)):
            raise ValueError("Cache has unsupported layout")
        off,width,start=self.idx.T
        if (off[0]!=0 or off[-1]+width[-1]+1!=len(self.arr) or np.any(off[1:]!=off[:-1]+width[:-1]+1)
                or np.any(width<7) or np.any(width>2048) or np.any(start<5) or np.any(start>=width-1)
                or np.any(self.arr>=VOCAB)
                or np.any(self.arr[off]!=30000) or np.any(self.arr[off+start-1]!=7374)
                or np.any(self.arr[off+width]!=30001)):
            raise ValueError("Cache offsets or IDs violate the format contract")

    def batch(self,indices,device="cuda"):
        select=np.asarray(indices)
        if select.ndim!=1 or not 1<=len(select)<=128 or select.dtype.kind not in "iu" or np.any(select<0) or np.any(select>=len(self.idx)):
            raise ValueError("Invalid cache batch")
        off,n,a=self.idx[select].T
        w=int(n.max());i=np.arange(w)[None,:]
        mask=i<n[:,None]
        k=np.where(mask,off[:,None]+i,0)
        x=np.where(mask,self.arr[k],0)
        y=np.where(mask&(i>=a[:,None]-1),self.arr[k+1].astype(np.int32),-100)
        return torch.as_tensor(x,dtype=torch.long,device=device),torch.as_tensor(y,dtype=torch.long,device=device),torch.as_tensor(mask,device=device),int(n.sum())

if __name__=="__main__":
    raise SystemExit("Use night_data.py --build for cache generation and pilot.py --run for explicit training.")

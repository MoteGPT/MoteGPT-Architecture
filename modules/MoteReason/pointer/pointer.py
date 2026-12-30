"""MoteLoop P1: explicit query-hop recurrence on fresh random graph cycles.
A separate synthetic capacity control: no text, no claim of general reasoning.
No solver in model forward; graph traversal used only in generator labels.
"""
from __future__ import annotations
import argparse, csv, hashlib, io, json, math, time, zipfile
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

SYMBOLS,D,HEADS,FF,B,STEPS=16,48,4,96,32,1536
SEEDS=(841,849)
DATA_SEED=2026122602
VAL,TEST=512,2048
GATE={"min_adaptive_easy_accuracy":.8,"min_adaptive_hard_accuracy":.8,
      "min_adaptive_vs_fixed2_pp":5.0,"min_adaptive_vs_random_pp":5.0}
ARMS=("fixed2","query_loop")
def sha(b):return hashlib.sha256(b).hexdigest()

def graph_data():
    """
    Each random graph is a unique single cycle on all 16 labels.
    All graphs disjoint by canonical mapping across train/val/test.
    Source table order randomized per graph; h=1 or h=3, balanced in every batch.
    Labels computed offline exactly; not visible to model.
    """
    rng=np.random.default_rng(DATA_SEED);seen=set();parts=[]
    for n in (B*STEPS,VAL,TEST):
        src=np.empty((n,SYMBOLS),np.int64);dst=src.copy()
        starts=np.empty(n,np.int64);hops=np.empty(n,np.int64);labels=np.empty(n,np.int64)
        graph_digest=hashlib.sha256()
        for i in range(0,n,B):
            h=np.array([1]*(B//2)+[3]*(B//2));h=h[rng.permutation(B)]
            for j in range(B):
                row=i+j
                while True:
                    cycle=rng.permutation(SYMBOLS)
                    f=np.empty(SYMBOLS,np.uint8)
                    f[cycle]=np.roll(cycle,-1)
                    key=f.tobytes()
                    if key not in seen:
                        seen.add(key);break
                graph_digest.update(key)
                order=rng.permutation(SYMBOLS);start=int(rng.integers(SYMBOLS))
                target=start
                for _ in range(int(h[j])):target=int(f[target])
                # Distinct candidate targets because each graph has full cycle length 16.
                assert target!=start
                src[row]=order;dst[row]=f[order]
                starts[row]=start;hops[row]=h[j];labels[row]=target
        parts.append({"src":src,"dst":dst,"start":starts,"hops":hops,"labels":labels,
                      "graph_sha":graph_digest.hexdigest(),
                      "arrays_sha":sha(b"".join(x.astype(np.uint8).tobytes() for x in (src,dst,starts,hops,labels)))})
    return parts

class OneHopBlock(nn.Module):
    """Learned read-and-write recurrent transformer cross-attention block.
    No symbolic equality or gather of target destination in forward.
    """
    def __init__(self):
        super().__init__()
        self.norm=nn.RMSNorm(D)
        self.q=nn.Linear(D,D,bias=False)
        self.out=nn.Linear(D,D,bias=False)
        self.gate=nn.Linear(D*2,D,bias=True)
        self.norm2=nn.RMSNorm(D)
        self.up=nn.Linear(D,FF*2,bias=False)
        self.down=nn.Linear(FF,D,bias=False)
    def forward(self,state,k,v):
        b=len(state)
        q=self.q(self.norm(state)).view(b,1,HEADS,D//HEADS).transpose(1,2)
        msg=self.out(F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape(b,D))
        gate=torch.sigmoid(self.gate(torch.cat((state,msg),dim=-1)))
        x=(1-gate)*state + gate*msg
        a,b=self.up(self.norm2(x)).chunk(2,dim=-1)
        return x+self.down(F.silu(a)*b)

class PointerLoop(nn.Module):
    """
    Shared block and tied symbol output head, learned key/value projection once.
    Query includes requested h as an input to both adaptive and fixed-depth arms.
    """
    def __init__(self,seed=841):
        super().__init__();torch.manual_seed(seed)
        self.embed=nn.Embedding(SYMBOLS,D); self.hop_embed=nn.Embedding(2,D)
        self.key_norm=nn.RMSNorm(D);self.value_norm=nn.RMSNorm(D)
        self.key=nn.Linear(D,D,bias=False);self.value=nn.Linear(D,D,bias=False)
        self.loop=OneHopBlock();self.final_norm=nn.RMSNorm(D)
        self.apply(self.init);nn.init.constant_(self.loop.gate.bias,2.)
    @staticmethod
    def init(m):
        if isinstance(m,(nn.Linear,nn.Embedding)):
            nn.init.normal_(m.weight,std=.05)
            if isinstance(m,nn.Linear) and m.bias is not None:nn.init.zeros_(m.bias)
    def prepare(self,src,dst,start,hops):
        if src.ndim!=2 or src.shape[1]!=SYMBOLS or dst.shape!=src.shape or start.shape!=(len(src),) or hops.shape!=(len(src),):
            raise ValueError("input shape")
        if not (src.dtype==dst.dtype==start.dtype==hops.dtype==torch.long):
            raise ValueError("input dtype")
        if not all(torch.all((x>=0)&(x<SYMBOLS)) for x in (src,dst,start)) or not torch.all((hops==1)|(hops==3)):
            raise ValueError("bad IDs or hop request")
        # No graph traversal, labels, or sorting in forward; each source and destination embedded independently.
        b=len(src);k=self.key(self.key_norm(self.embed(src))).view(b,SYMBOLS,HEADS,D//HEADS).transpose(1,2)
        v=self.value(self.value_norm(self.embed(dst))).view(b,SYMBOLS,HEADS,D//HEADS).transpose(1,2)
        s=self.embed(start)+.1*self.hop_embed((hops==3).long())
        return s,k,v
    def logits(self,state):
        return F.linear(self.final_norm(state),self.embed.weight)
    def forward(self,src,dst,start,hops,mode="query",mask=None):
        state,k,v=self.prepare(src,dst,start,hops);b=len(src)
        state=self.loop(state,k,v)
        if mode in ("fixed1","fixed2","fixed3"):
            d=int(mode[-1])
            for _ in range(d-1):state=self.loop(state,k,v)
            depths=torch.full_like(hops,d)
        elif mode in ("query","random"):
            if mode=="query":
                active=hops==3
            else:
                if mask is None or mask.shape!=(len(hops),) or mask.dtype!=torch.bool:raise ValueError("invalid random mask")
                active=mask
            idx=active.nonzero(as_tuple=True)[0]
            if len(idx):
                s=state.index_select(0,idx);kk=k.index_select(0,idx);vv=v.index_select(0,idx)
                s=self.loop(self.loop(s,kk,vv),kk,vv)
                state=state.index_copy(0,idx,s)
            depths=torch.where(active,3,1)
        else:
            raise ValueError("unknown depth mode")
        return self.logits(state),depths

def save_model(model,path):
    np.savez(path,**{k:v.detach().contiguous().numpy() for k,v in model.state_dict().items()})

def restore(path, expected_sha=None):
    # Tiny P1 weights are ~120 KiB; inspect a bounded archive before decoding.
    with Path(path).open('rb') as f:raw=f.read((1<<20)+1)
    return restore_bytes(raw,expected_sha=expected_sha)


def restore_bytes(raw, expected_sha=None):
    if type(raw) is not bytes or len(raw)>1<<20:raise ValueError("checkpoint exceeds size limit")
    if expected_sha is not None and sha(raw)!=expected_sha:raise ValueError("checkpoint digest mismatch")
    model=PointerLoop();st=model.state_dict()
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        entries=archive.infolist()
        if len(entries)!=len(st) or {e.filename for e in entries}!={k+'.npy' for k in st} or sum(e.file_size for e in entries)>1<<20:
            raise ValueError("checkpoint archive members or sizes mismatch")
        # A tiny NPZ can still declare an enormous ndarray in its internal
        # NPY header. Check known geometry and exact payload before allocation.
        for entry in entries:
            v=st[entry.filename[:-4]]
            with archive.open(entry) as member:
                version=np.lib.format.read_magic(member)
                if version==(1,0):reader=np.lib.format.read_array_header_1_0
                elif version==(2,0):reader=np.lib.format.read_array_header_2_0
                else:raise ValueError("unsupported NPY header version")
                shape,_,dtype=reader(member,max_header_size=4096)
                if shape!=tuple(v.shape) or dtype!=np.dtype(np.float32) or entry.file_size-member.tell()!=v.numel()*v.element_size():
                    raise ValueError("checkpoint header geometry/dtype/payload mismatch")
    with np.load(io.BytesIO(raw),allow_pickle=False) as z:
        if set(z.files)!=set(st):raise ValueError("checkpoint keys")
        d={}
        for k,v in st.items():
            a=z[k]
            if a.shape!=tuple(v.shape) or a.dtype!=np.float32 or not np.isfinite(a).all():raise ValueError("bad checkpoint tensor")
            d[k]=torch.from_numpy(a.copy())
    model.load_state_dict(d,strict=True);model.eval();return model

def batch(part,i):
    return [torch.from_numpy(part[k][i:i+B]) for k in ("src","dst","start","hops","labels")]

@torch.inference_mode()
def evaluate(model,part,mode,seed=0):
    model.eval();n=0;ok=0;ce=0.;e=h=ec=hc=0;hist={1:0,2:0,3:0}
    stamp=time.perf_counter();rng=np.random.default_rng(seed)
    for i in range(0,len(part["src"]),B):
        src,dst,start,hops,target=batch(part,i)
        mask=None
        if mode=="random":
            mask=torch.from_numpy(rng.permutation(len(src))<int((hops==3).sum()))
        logits,depth=model(src,dst,start,hops,mode,mask)
        correct=logits.argmax(-1)==target
        easy=hops==1; hard=hops==3
        ce+=float(F.cross_entropy(logits,target,reduction="sum"))
        ec+=int((correct&easy).sum());hc+=int((correct&hard).sum());e+=int(easy.sum());h+=int(hard.sum())
        ok+=int(correct.sum());n+=len(src)
        for d in hist:hist[d]+=int((depth==d).sum())
    return {"nll":ce/n,"accuracy":ok/n,"correct":ok,"rows":n,
            "easy_correct":ec,"easy_rows":e,"easy_accuracy":ec/e,
            "hard_correct":hc,"hard_rows":h,"hard_accuracy":hc/h,
            "depth_histogram":{str(k):v for k,v in hist.items()},
            "body_row_invocations":sum(k*v for k,v in hist.items()),
            "mean_body_passes":sum(k*v for k,v in hist.items())/n,
            "eval_seconds":time.perf_counter()-stamp}

def run(out):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    out.mkdir(exist_ok=False);train,val,test=graph_data()
    result={"scope":"Synthetic 16-symbol permutation composition. No human language, no general reasoning claim.",
        "data_seed":DATA_SEED,"splits":[len(x["src"]) for x in (train,val,test)],
        "graph_sha":[x["graph_sha"] for x in (train,val,test)],"arrays_sha":[x["arrays_sha"] for x in (train,val,test)],
        "batch":B,"steps":STEPS,"params":sum(p.numel() for p in PointerLoop().parameters()),"seeds":SEEDS,
        "torch":str(torch.__version__),"threads":torch.get_num_threads(),"gate":GATE,
        "protocol":"Equal initial state, graph examples, AdamW final-answer target CE, steps, depth budget (2 body invocations/row), tied parameters. QueryLoop executes h=1/3 from explicit requested hop count; fixed2 sees identical hop ID and graph but always calls shared block twice. Compare query to fixed2-trained and same-model random 1/3 hist. No hardcoded traversal in forward. No training on val/test. Preregistered gate.",
        "arms":[]}
    for seed in SEEDS:
        for arm in (ARMS if seed==SEEDS[0] else tuple(reversed(ARMS))):
            d=out/f"{arm}-{seed}";d.mkdir()
            m=PointerLoop(seed)
            opt=torch.optim.AdamW(m.parameters(),lr=.002,betas=(.9,.98),weight_decay=.01)
            trace=[];times=[];m.train();stamp=time.perf_counter()
            mode="query" if arm=="query_loop" else "fixed2"
            for i in range(STEPS):
                s=time.perf_counter();src,dst,start,hops,target=batch(train,i*B)
                opt.zero_grad(set_to_none=True)
                logits,depth=m(src,dst,start,hops,mode)
                if int(depth.sum()) != 2*len(src):raise RuntimeError("unequal body budget")
                loss=F.cross_entropy(logits,target)
                if not torch.isfinite(loss):raise RuntimeError("nonfinite loss")
                loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
                trace.append(float(loss.detach()));times.append(time.perf_counter()-s)
            elapsed=time.perf_counter()-stamp
            save_model(m,d/"weights.npz")
            a={"seed":seed,"arm":arm,"params":sum(p.numel() for p in m.parameters()),
                "weight_sha":sha((d/"weights.npz").read_bytes()),"train_rows":STEPS*B,
                "train_supervised_response_ids":STEPS*B,"train_steps":STEPS,
                "train_body_row_invocations":2*STEPS*B,"train_seconds":elapsed,
                "train_rows_per_s":STEPS*B/elapsed,"loss_trace":trace,
                "val":evaluate(m,val,mode,seed),"test":{k:evaluate(m,test,k,seed) for k in ("fixed1","fixed2","fixed3","query","random")}}
            if arm=="query_loop":
                rr=[evaluate(m,test,"random",seed+1000*k) for k in range(1,5)]
                rr=[a["test"]["random"],*rr]
                a["test"]["random5_mean"]={"accuracy":float(np.mean([x["accuracy"] for x in rr])),
                    "nll":float(np.mean([x["nll"] for x in rr])),"actual_repeats":5,
                    "mean_body_passes":2.}
            (d/"RESULT.json").write_text(json.dumps(a,indent=2,allow_nan=False))
            result["arms"].append({k:v for k,v in a.items() if k!="loss_trace"})
            print(json.dumps({k:v for k,v in a.items() if k!="loss_trace"},allow_nan=False),flush=True)
    decisions=[]
    for seed in SEEDS:
        a=next(x for x in result["arms"] if x["seed"]==seed and x["arm"]=="query_loop")
        f=next(x for x in result["arms"] if x["seed"]==seed and x["arm"]=="fixed2")
        q=a["test"]["query"];fa=f["test"]["fixed2"];rand=a["test"]["random5_mean"]
        k={"seed":seed,"easy_accuracy":q["easy_accuracy"],"hard_accuracy":q["hard_accuracy"],
           "gain_vs_matched_fixed2_pp":100*(q["accuracy"]-fa["accuracy"]),"gain_vs_random_pp":100*(q["accuracy"]-rand["accuracy"])}
        k["pass"]=k["easy_accuracy"]>=GATE["min_adaptive_easy_accuracy"] and k["hard_accuracy"]>=GATE["min_adaptive_hard_accuracy"] and k["gain_vs_matched_fixed2_pp"]>=GATE["min_adaptive_vs_fixed2_pp"] and k["gain_vs_random_pp"]>=GATE["min_adaptive_vs_random_pp"]
        decisions.append(k)
    result["decision"]=decisions;result["promotion_gate_pass"]=all(x["pass"] for x in decisions)
    (out/"RESULT.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    with (out/"comparison.csv").open("w",newline="",encoding="utf-8") as f:
        cols=["seed","arm","mode","nll","accuracy","easy_accuracy","hard_accuracy","correct","rows","mean_body_passes","body_row_invocations","eval_seconds"]
        wr=csv.DictWriter(f,fieldnames=cols);wr.writeheader()
        for a in result["arms"]:
            for mode,m in a["test"].items():wr.writerow({k:({"seed":a["seed"],"arm":a["arm"],"mode":mode}|m).get(k) for k in cols})

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();run(a.out)
if __name__=="__main__":main()

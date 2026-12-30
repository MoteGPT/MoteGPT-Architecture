"""MoteEffort R1: bounded recurrent-budget routing for frozen P1 weights only."""
from pathlib import Path
import numpy as np
import hashlib,json,argparse,io,zipfile,re
S=16;D=48;H=4
SHAPES={'embed.weight':(16,48),'hop_embed.weight':(2,48),'key_norm.weight':(48,),
'value_norm.weight':(48,),'key.weight':(48,48),'value.weight':(48,48),
'loop.norm.weight':(48,),'loop.q.weight':(48,48),'loop.out.weight':(48,48),
'loop.gate.weight':(48,96),'loop.gate.bias':(48,),'loop.norm2.weight':(48,),
'loop.up.weight':(192,48),'loop.down.weight':(48,96),'final_norm.weight':(48,)}

def sha(x):return hashlib.sha256(x).hexdigest()
def norm(x,w):
    return x/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+np.finfo(np.float32).eps)*w
def sigmoid(x):return 1/(1+np.exp(-np.clip(x,-80,80)))
def softmax(x):
    e=np.exp(x-x.max(-1,keepdims=True));return e/e.sum(-1,keepdims=True)
class Model:
    def __init__(self, path, digest):
        with Path(path).open('rb') as f:raw=f.read((1<<20)+1)
        if not isinstance(digest,str) or not re.fullmatch('[a-f0-9]{64}',digest) or len(raw)>1<<20 or sha(raw)!=digest:raise ValueError("weights SHA/size mismatch")
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            infos=z.infolist()
            if len(infos)!=len(SHAPES) or {i.filename for i in infos}!={k+'.npy' for k in SHAPES} or sum(i.file_size for i in infos)>1<<20:raise ValueError("unexpected archive")
            # Bound inner NPY geometry before np.load can allocate any array.
            for info in infos:
                expected=SHAPES[info.filename[:-4]]
                with z.open(info) as member:
                    version=np.lib.format.read_magic(member)
                    if version==(1,0):reader=np.lib.format.read_array_header_1_0
                    elif version==(2,0):reader=np.lib.format.read_array_header_2_0
                    else:raise ValueError("unsupported NPY header version")
                    shape,_,dtype=reader(member,max_header_size=4096)
                    if shape!=expected or dtype!=np.dtype(np.float32) or info.file_size-member.tell()!=int(np.prod(expected))*np.dtype(np.float32).itemsize:
                        raise ValueError("weight header geometry/dtype/payload mismatch")
        with np.load(io.BytesIO(raw),allow_pickle=False) as z:self.w={k:z[k].copy() for k in z.files}
        if set(self.w)!=set(SHAPES) or sum(x.size for x in self.w.values())!=28800 or any(x.shape!=SHAPES[k] or x.dtype!=np.float32 or not np.isfinite(x).all() for k,x in self.w.items()):raise ValueError("bad weights")
    def linear(self,x,k):return x@self.w[k+'.weight'].T
    def prepare(self,src,dst,start,marker):
        if src.ndim!=2 or src.shape[1]!=16 or not 1<=len(src)<=4096 or dst.shape!=src.shape or start.shape!=(len(src),) or marker.shape!=start.shape:raise ValueError("shape")
        if any(x.dtype.kind not in 'iu' or np.any((x<0)|(x>=16)) for x in (src,dst,start)) or np.any(np.sort(src,axis=1)!=np.arange(16)) or marker.dtype.kind not in 'iu' or not np.all(np.isin(marker,[1,3])):raise ValueError("IDs/marker")
        w=self.w;b=len(src)
        k=self.linear(norm(w['embed.weight'][src],w['key_norm.weight']),'key').reshape(b,S,H,D//H).transpose(0,2,1,3)
        v=self.linear(norm(w['embed.weight'][dst],w['value_norm.weight']),'value').reshape(b,S,H,D//H).transpose(0,2,1,3)
        return w['embed.weight'][start]+np.float32(.1)*w['hop_embed.weight'][(marker==3).astype(int)], k,v
    def step(self,s,k,v):
        w=self.w;b=len(s)
        q=self.linear(norm(s,w['loop.norm.weight']),'loop.q').reshape(b,1,H,D//H).transpose(0,2,1,3)
        msg=self.linear((softmax(q@k.swapaxes(-1,-2)/np.float32(np.sqrt(D//H)))@v).transpose(0,2,1,3).reshape(b,D),'loop.out')
        g=sigmoid(self.linear(np.concatenate((s,msg),axis=-1),'loop.gate')+w['loop.gate.bias'])
        x=(1-g)*s+g*msg
        a,b=np.split(self.linear(norm(x,w['loop.norm2.weight']),'loop.up'),2,axis=-1)
        return x+self.linear(a*sigmoid(a)*b,'loop.down')
    def logits(self,s):return norm(s,self.w['final_norm.weight'])@self.w['embed.weight'].T

def route(logits, third_budget, policy='confidence', request=None):
    """Select at most third_budget rows, without access to target labels."""
    if logits.ndim!=2 or logits.shape[1]!=16 or not 0<len(logits)<=4096 or not np.isfinite(logits).all():raise ValueError("bad logits")
    n=len(logits)
    if type(third_budget) is not int or not 0<=third_budget<=n:raise ValueError("bad budget")
    if policy=='confidence':score=1-softmax(logits).max(-1)
    elif policy=='requested-depth':
        if request is None or request.shape!=(n,) or request.dtype.kind not in 'iu' or not np.all(np.isin(request,[2,3])):raise ValueError("explicit requested depth 2/3")
        # All eligible rows are tied; preserve stable row order without sorting.
        idx=np.flatnonzero(request==3)[:third_budget]
    else:raise ValueError("bad policy")
    if policy=='confidence':idx=np.argsort(-score,kind='stable')[:third_budget]
    mask=np.zeros(n,dtype=bool);mask[idx]=True
    return mask

def run(model,src,dst,start,request,third_budget,policy):
    if request.shape!=(len(src),) or request.dtype.kind not in 'iu' or not np.all(np.isin(request,[2,3])):raise ValueError("bad request")
    if type(third_budget) is not int or not 0<=third_budget<=len(src):raise ValueError("bad budget")
    if policy not in ('confidence','requested-depth'):raise ValueError("bad policy")
    s,k,v=model.prepare(src,dst,start,np.full(len(src),3,dtype=np.int64))
    s=model.step(model.step(s,k,v),k,v);low=model.logits(s)
    mask=route(low,third_budget,policy,request)
    out=low.copy()
    if mask.any():out[mask]=model.logits(model.step(s[mask],k[mask],v[mask]))
    return out,mask

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--weights',type=Path,required=True);p.add_argument('--sha256',required=True)
    p.add_argument('--source',default=','.join(map(str,range(16))));p.add_argument('--dest',required=True)
    p.add_argument('--start',type=int,required=True);p.add_argument('--hops',type=int,choices=[2,3],required=True)
    p.add_argument('--max-passes',type=int,choices=[2,3],default=2)
    a=p.parse_args();m=Model(a.weights,a.sha256)
    src,dst=[np.array([[int(y) for y in x.split(',')]],dtype=np.int64) for x in [a.source,a.dest]]
    out,mask=run(m,src,dst,np.array([a.start]),np.array([a.hops]),a.max_passes-2,'requested-depth')
    print(json.dumps({'prediction':int(out.argmax()) if (2+int(mask.sum()))==a.hops else None,'complete':(2+int(mask.sum()))==a.hops,'actual_body_passes':2+int(mask.sum()),'scope':'P1 synthetic task, requested depth explicit; no general language claim'}))
if __name__=='__main__':main()

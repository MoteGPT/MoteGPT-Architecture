"""MoteMemory R1: small NumPy CPU byte LM, not a DeepSeek reproduction."""
import os
for _k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[_k]='1'
import argparse, hashlib, io, json, math, re, time, zipfile
from pathlib import Path
from collections import Counter, defaultdict
from functools import lru_cache
import numpy as np
ROOT=Path(__file__).resolve().parent
D=32; H=64; BINS=128; ORDERS=(2,3,4); VOCAB=256; CTX=4

def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-30,30)))
def idx(x, n):
    # causal suffix hashing, collisions deliberate, stable across processes
    v=np.full(x.shape[0], np.uint64(2166136261))
    for k in range(CTX-n,CTX):
        v=(v ^ x[:,k].astype(np.uint64))*np.uint64(16777619) & np.uint64(0xffffffff)
    return ((v ^ (v>>16)) % BINS).astype(np.int64)
def init(seed, arm):
    r=np.random.default_rng(seed)
    def w(shape): return (r.standard_normal(shape)*(.8/math.sqrt(shape[0]))).astype(np.float32)
    p={'embed':w((VOCAB,D)), 'in':w((CTX*D,H)), 'out':w((H,VOCAB)), 
       'bi':np.zeros(H,np.float32),'bo':np.zeros(VOCAB,np.float32)}
    if arm=='dense':
        p.update(w1=w((H,128)),w2=w((128,H)))
    elif arm=='memory':
        p.update(table=w((len(ORDERS)*BINS,D)).reshape(len(ORDERS),BINS,D),proj=w((D,H)),gate=w((H,D)))
    else: raise ValueError(arm)
    return p

def load_checkpoint(path,arm):
    """Load only the fixed FP32 byte-model geometry from a bounded NPZ."""
    expected=init(0,arm)
    with Path(path).open('rb') as f:raw=f.read((1<<20)+1)
    if len(raw)>1<<20:raise ValueError('checkpoint exceeds size limit')
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        entries=archive.infolist()
        if len(entries)!=len(expected) or {i.filename for i in entries}!={k+'.npy' for k in expected} or sum(i.file_size for i in entries)>1<<20:
            raise ValueError('checkpoint archive members or sizes mismatch')
        for entry in entries:
            target=expected[entry.filename[:-4]]
            with archive.open(entry) as member:
                version=np.lib.format.read_magic(member)
                if version==(1,0):reader=np.lib.format.read_array_header_1_0
                elif version==(2,0):reader=np.lib.format.read_array_header_2_0
                else:raise ValueError('unsupported NPY header version')
                shape,_,dtype=reader(member,max_header_size=4096)
                if shape!=target.shape or dtype!=target.dtype or entry.file_size-member.tell()!=target.nbytes:
                    raise ValueError('checkpoint header geometry/dtype/payload mismatch')
    with np.load(io.BytesIO(raw),allow_pickle=False) as archive:
        p={k:archive[k] for k in expected}
    if any(not np.isfinite(a).all() for a in p.values()):raise ValueError('nonfinite checkpoint')
    return p


def forward(p,x,arm, memory_off=False):
    if arm not in ('dense','memory'):
        raise ValueError('unknown model arm')
    if not isinstance(x,np.ndarray) or x.ndim!=2 or not len(x) or x.shape[1]!=CTX or x.dtype.kind not in 'ui' or np.any(x<0) or np.any(x>=VOCAB):
        raise ValueError('x must be integer [batch,4], byte-valued')
    e=p['embed'][x].reshape(len(x),-1)
    h=np.tanh(e@p['in']+p['bi'])
    if arm=='dense':
        a=np.tanh(h@p['w1']); residual=a@p['w2']; cache=(a,)
    else:
        ii=np.stack([idx(x,n) for n in ORDERS])
        m=sum(p['table'][j,ii[j]] for j in range(len(ORDERS)))/math.sqrt(len(ORDERS))
        g=sigmoid(h@p['gate']); z=g*m
        residual=z@p['proj'] if not memory_off else np.zeros_like(h)
        cache=(ii,m,g,z)
    q=np.tanh(h+residual)
    logits=q@p['out']+p['bo']
    return logits,(e,h,q,cache)

def _validate_targets(y,n):
    if not isinstance(y,np.ndarray) or y.shape!=(n,) or not n or y.dtype.kind not in 'ui' or np.any(y<0) or np.any(y>=VOCAB):
        raise ValueError('y must be integer [batch], byte-valued')


def loss_grad(p,x,y,arm):
    logits,(e,h,q,cache)=forward(p,x,arm)
    _validate_targets(y,len(logits))
    logits-=logits.max(1,keepdims=True)
    # Log-sum-exp remains finite even when exp(target logit) underflows.
    # Reuse the exponential buffer as probabilities instead of allocating both.
    probs=np.exp(logits); sums=probs.sum(1,keepdims=True)
    probs/=sums
    ar=np.arange(len(y)); selected=probs[ar,y]
    # Preserve the archived normal-range loss arithmetic; use a stable path
    # for the underflow case, where the old result was infinite.
    loss=-np.log(selected).mean() if np.all(selected>0) else (np.log(sums[:,0])-logits[ar,y]).mean()
    probs[ar,y]-=1; probs/=len(y)
    d=q.T@probs; dq=(probs@p['out'].T)*(1-q*q)
    grads={'out':d,'bo':probs.sum(0)}
    if arm=='dense':
        (a,)=cache
        grads['w2']=a.T@dq
        da=(dq@p['w2'].T)*(1-a*a)
        grads['w1']=h.T@da
        dh=dq+da@p['w1'].T
    else:
        ii,m,g,z=cache
        grads['proj']=z.T@dq
        dz=dq@p['proj'].T
        dg=dz*m*g*(1-g)
        grads['gate']=h.T@dg
        dh=dq+dg@p['gate'].T
        dm=dz*g/math.sqrt(len(ORDERS))
        grads['table']=np.zeros_like(p['table'])
        for j in range(len(ORDERS)):
            np.add.at(grads['table'][j],ii[j],dm)
    dh*=1-h*h
    grads['in']=e.T@dh; grads['bi']=dh.sum(0)
    de=(dh@p['in'].T).reshape(len(x),CTX,D)
    grads['embed']=np.zeros_like(p['embed'])
    np.add.at(grads['embed'],x,de)
    return float(loss),grads

def chunks(path):
    source=Path(path).read_bytes()
    raw=source.decode('utf-8-sig')
    try:
        body=raw.split('*** START OF THE PROJECT GUTENBERG EBOOK',1)[1].split('***',1)[1].split('*** END OF THE PROJECT GUTENBERG EBOOK',1)
        if len(body)!=2: raise IndexError
        body=body[0]
    except IndexError as exc:
        raise ValueError('missing Gutenberg start/end delimiters') from exc
    pars=[re.sub(r'\s+',' ',x.strip()).encode('utf-8') for x in re.split(r'\r?\n\s*\r?\n',body)]
    pars=[x for x in pars if len(x)>=CTX+1]
    # Stable contiguous partition by paragraph; exact duplicate paragraphs are removed across all.
    n=len(pars); bounds=[0,int(.8*n),int(.9*n),n]
    seen=set(); result=[]; dup=0
    for a,b in zip(bounds,bounds[1:]):
        keep=[]
        for x in pars[a:b]:
            digest=hashlib.sha256(x).hexdigest()
            if digest in seen: dup+=1; continue
            seen.add(digest); keep.append(x)
        result.append(keep)
    return result,{'paragraphs':list(map(len,result)),'duplicate_paragraphs_removed':dup,
                   'paragraph_sha256':[[hashlib.sha256(x).hexdigest() for x in r] for r in result],
                   'source_sha256':hashlib.sha256(source).hexdigest()}

def windows(pars):
    # Allocate final arrays once; avoid the intermediate concatenated uint8 copies.
    pars=tuple(pars)
    if not pars or any(len(p)<=CTX for p in pars):
        raise ValueError('each split needs nonempty paragraphs longer than the context')
    n=sum(len(p)-CTX for p in pars)
    xx=np.empty((n,CTX),dtype=np.int64); yy=np.empty(n,dtype=np.int64)
    pos=0
    for p in pars:
        a=np.frombuffer(p,np.uint8)
        m=np.lib.stride_tricks.sliding_window_view(a,CTX+1)
        end=pos+len(m)
        xx[pos:end]=m[:,:CTX]; yy[pos:end]=m[:,CTX]
        pos=end
    return xx, yy

def evaluate(p, x,y,arm,off=False):
    _validate_targets(y,len(x))
    total=correct=0; losses=0.
    for i in range(0,len(y),512):
        xx=x[i:i+512]; yy=y[i:i+512]; l,_=forward(p,xx,arm,off)
        correct+=int((l.argmax(1)==yy).sum()); total+=len(yy)
        losses+=float((np.log(np.exp(l-l.max(1,keepdims=True)).sum(1))+l.max(1)-l[np.arange(len(yy)),yy]).sum())
    return {'targets':total,'nll':losses/total,'bits_per_byte':losses/total/math.log(2),'accuracy':correct/total}

def ngram_baseline(train, test):
    x,y=train; xx,yy=test
    _validate_targets(y,len(x)); _validate_targets(yy,len(xx))
    tables=[defaultdict(Counter) for _ in range(CTX+1)]
    for ctx,t in zip(x,y):
        c=tuple(int(i) for i in ctx); t=int(t)
        for k,table in enumerate(tables): table[c[-k:] if k else ()][t]+=1
    nll=correct=0.
    # hierarchical interpolation, strength 10; same training partition.
    # Bound dense probability vectors independently of test corpus size.
    @lru_cache(maxsize=4096)
    def distribution(key):
        p=np.full(VOCAB,1/VOCAB)
        for k,table in enumerate(tables):
            counts=table.get(key[-k:] if k else ())
            if counts:
                den=sum(counts.values()); p=p*10/(den+10)
                for v,n in counts.items(): p[v]+=n/(den+10)
        return p,int(p.argmax())
    for c,t in zip(xx,yy):
        key=tuple(int(i) for i in c)
        p,pred=distribution(key); nll-=math.log(p[t]); correct+=pred==t
    return {'targets':len(yy),'nll':nll/len(yy),'bits_per_byte':nll/len(yy)/math.log(2),'accuracy':correct/len(yy),'distinct_contexts_by_order':[len(t) for t in tables]}

def run(args):
    pars,meta=chunks(args.corpus)
    datasets=list(map(windows,pars)); (x,y),val,test=datasets
    report={'source':meta,'split_target_counts':[len(d[1]) for d in datasets], 'arms':[], 'config':vars(args).copy()}
    report['config']['corpus']=Path(args.corpus).name; report['config']['output']=str(args.output)
    report['ordinary_ngram']=ngram_baseline(datasets[0],test)
    out=Path(args.output); out.mkdir(parents=True,exist_ok=False)
    for seed in args.seeds:
        for arm in ('dense','memory'):
            p=init(seed,arm); m={k:np.zeros_like(v) for k,v in p.items()}; v={k:np.zeros_like(a) for k,a in p.items()}
            r=np.random.default_rng(seed+10000)
            begin=time.perf_counter(); initial=evaluate(p,*test,arm)
            t0=time.perf_counter(); last=None
            for step in range(1,args.steps+1):
                ix=r.integers(len(y),size=args.batch)
                last,g=loss_grad(p,x[ix],y[ix],arm)
                if not math.isfinite(last) or any(not np.isfinite(a).all() for a in g.values()):
                    raise RuntimeError('nonfinite loss or gradient; refusing optimizer update')
                for k in p:
                    m[k]=.9*m[k]+.1*g[k]; v[k]=.999*v[k]+.001*g[k]**2
                    p[k]-=args.lr*(m[k]/(1-.9**step))/(np.sqrt(v[k]/(1-.999**step))+1e-8)
            elapsed=time.perf_counter()-t0
            held=evaluate(p,*test,arm); validation=evaluate(p,*val,arm)
            row={'seed':seed,'arm':arm,'parameters':sum(a.size for a in p.values()),'parameter_bytes':sum(a.nbytes for a in p.values()),'updates':args.steps,'train_target_exposures':args.steps*args.batch,'training_seconds':elapsed,'targets_per_second':args.steps*args.batch/elapsed,'initial_test':initial,'validation':validation,'test':held,'last_batch_loss':last}
            if arm=='memory':
                row['memory_off_test']=evaluate(p,*test,arm,True)
                row['hash_occupancy']=[int(np.unique(idx(x,n)).size) for n in ORDERS]
                # Already counted on the same train split by the n-gram control.
                row['distinct_train_ngrams']=[report['ordinary_ngram']['distinct_contexts_by_order'][n] for n in ORDERS]
                row['table_bytes']=int(p['table'].nbytes)
            name=f'{arm}-{seed}.npz'
            np.savez(out/name,**p)
            row['checkpoint']=name; row['sha256']=hashlib.sha256((out/name).read_bytes()).hexdigest()
            report['arms'].append(row)
            print(json.dumps({k:v for k,v in row.items() if k!='initial_test'}),flush=True)
    (out/'results.json').write_text(json.dumps(report,indent=2))
    print('ordinary ngram:',report['ordinary_ngram'])

def main():
    a=argparse.ArgumentParser(description=__doc__); sub=a.add_subparsers(dest='command',required=True)
    t=sub.add_parser('train'); t.add_argument('--corpus',default=str(ROOT/'pg46.txt')); t.add_argument('--output',required=True); t.add_argument('--steps',type=int,default=800); t.add_argument('--batch',type=int,default=256); t.add_argument('--lr',type=float,default=.003); t.add_argument('--seeds',nargs='+',type=int,default=[1701,1709])
    ev=sub.add_parser('eval'); ev.add_argument('--checkpoint',required=True); ev.add_argument('--arm',choices=['dense','memory'],required=True); ev.add_argument('--corpus',default=str(ROOT/'pg46.txt'))
    args=a.parse_args()
    if args.command=='train':
        if args.steps<=0 or args.batch<=0 or not 0<args.lr<=.1 or len(set(args.seeds))!=len(args.seeds): a.error('invalid training settings')
        run(args)
    else:
        p=load_checkpoint(args.checkpoint,args.arm)
        pars,_=chunks(args.corpus); print(json.dumps(evaluate(p,*windows(pars[-1]),args.arm)))
if __name__=='__main__':main()

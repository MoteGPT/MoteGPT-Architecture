"""Reproduce the original heldout P1 route then evaluate 2-vs-3 on new graphs."""
from effort import *
import time
ROOT=Path(__file__).parent
NEXT=ROOT/'weights'
SEEDS=(841,849)
def generate_original():
    rng=np.random.default_rng(2026122602);seen=set();parts=[]
    for n in (32*1536,512,2048):
        rows=[];digest=hashlib.sha256()
        for i in range(0,n,32):
            h=np.array([1]*16+[3]*16);h=h[rng.permutation(32)]
            for j in range(32):
                while True:
                    cycle=rng.permutation(16);f=np.empty(16,np.uint8);f[cycle]=np.roll(cycle,-1)
                    if f.tobytes() not in seen:seen.add(f.tobytes());break
                digest.update(f.tobytes());src=rng.permutation(16);s=int(rng.integers(16));y=s
                for _ in range(int(h[j])):y=int(f[y])
                rows.append((src,f[src],s,int(h[j]),y))
        parts.append((rows,digest.hexdigest()))
    return seen,parts
def fresh(seen,n,seed,ood):
    rng=np.random.default_rng(seed);rows=[];h=np.tile([2,3],n//2);rng.shuffle(h)
    for i in range(n):
        while True:
            if ood:
                f=rng.integers(16,size=16,dtype=np.uint8)
                if len(set(f))==16:continue
            else:
                c=rng.permutation(16);f=np.empty(16,np.uint8);f[c]=np.roll(c,-1)
            if f.tobytes() not in seen:seen.add(f.tobytes());break
        src=rng.permutation(16);s=int(rng.integers(16));v=s
        for _ in range(int(h[i])):v=int(f[v])
        # independent matrix-power oracle
        A=np.eye(16,dtype=np.int64)[f]
        assert int(np.linalg.matrix_power(A,int(h[i]))[s].argmax())==v
        rows.append((src,f[src],s,int(h[i]),v))
    return rows
def arrays(rows):return tuple(np.array(list(x),dtype=np.int64) for x in zip(*rows))
def all_depth(m,rows,original=False):
    a,b,c,h,y=arrays(rows);p=[]
    for i in range(0,len(a),128):
        sl=slice(i,i+128);s,k,v=m.prepare(a[sl],b[sl],c[sl],h[sl] if original else np.full(len(c[sl]),3))
        q=[]
        for _ in range(3):s=m.step(s,k,v);q.append(m.logits(s))
        p.append(np.stack(q,axis=1))
    return np.concatenate(p),y,h
def metrics(z,y,h,depth):
    right=z.argmax(-1)==y
    return {'correct':int(right.sum()),'total':len(y),'accuracy':float(right.mean()),'h2_correct':int((right&(h==2)).sum()),'h3_correct':int((right&(h==3)).sum()),'passes':int(depth.sum()),'mean_passes':float(depth.mean()),'nll':float(-np.log(np.maximum(softmax(z)[np.arange(len(y)),y],1e-30)).mean())}
def run_eval():
    seen,orig=generate_original();result={'scope':'synthetic frozen P1, NumPy forward port, no training or 3B claim','original_graph_sha':[x[1] for x in orig],'cases':{},'weights':{}}
    panels={'cycles':fresh(seen,2048,20261227042,False),'nonbijective':fresh(seen,2048,20261227043,True)}
    for seed in SEEDS:
        folder=NEXT/f'query_loop-{seed}';receipt=json.loads((folder/'RESULT.json').read_text());m=Model(folder/'weights.npz',receipt['weight_sha'])
        z,y,h=all_depth(m,orig[-1][0],True)
        exact=int((z[np.arange(len(y)),h-1].argmax(-1)==y).sum());expected=receipt['test']['query']['correct']
        assert exact==expected,(seed,exact,expected)
        result['weights'][str(seed)]={'sha256':receipt['weight_sha'],'original_query_correct':exact,'published_query_correct':expected}
        result['cases'][str(seed)]={}
        for name,rows in panels.items():
            z,y,h=all_depth(m,rows);a,b,c,_,_=arrays(rows);n=len(y);low=z[:,1];high=z[:,2]
            ar={'fixed2':metrics(low,y,h,np.full(n,2)),'fixed3':metrics(high,y,h,np.full(n,3))}
            random=np.zeros(n,bool);random[np.random.default_rng(20261227044).permutation(n)[:n//2]]=True
            ar['random2_3']=metrics(np.where(random[:,None],high,low),y,h,2+random.astype(int))
            for policy in ('confidence','requested-depth'):
                stamp=time.perf_counter();actual,mask=run(m,a,b,c,h,n//2,policy)
                expected=np.where(mask[:,None],high,low)
                assert np.allclose(actual,expected,rtol=3e-4,atol=5e-5),np.max(np.abs(actual-expected))
                ar[policy]=metrics(actual,y,h,2+mask.astype(int));ar[policy]['wall_s']=time.perf_counter()-stamp
                ar[policy]['max_logit_diff_vs_reference']=float(np.abs(actual-expected).max())
                ar[policy]['third_pass_count']=int(mask.sum())
            result['cases'][str(seed)][name]=ar
    return result
if __name__=='__main__':
    print(json.dumps(run_eval(),indent=2,allow_nan=False))

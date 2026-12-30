"""Offline verified frontier curriculum, NumPy micro-model; no native Tiny claim."""
from __future__ import annotations
import argparse, hashlib, json, math, os, time
from pathlib import Path
import numpy as np
SEEDS=(701,709)
MOD=16
ARMS=("uniform","frontier")
QUOTA=32
N_ROLLOUT=32
CYCLES=2
SPLIT_SEED=32321
def hashjson(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def oracle(row):
    if (type(row) not in (tuple,list) or len(row)!=3 or
            any(type(x) is not int for x in row)):
        raise ValueError("invalid task type")
    op,a,b=row
    if op not in range(4) or a not in range(MOD) or b not in range(MOD):
        raise ValueError("invalid task domain")
    return ((a+b),(a-b),(a*b),(a+2*b))[op]%MOD
def verify(row,label):
    return type(label) is int and label==oracle(row)
def splits():
    # fixed independent shuffle, distinct semantic tasks, no evaluation reuse.
    rng=np.random.default_rng(SPLIT_SEED)
    parts={k:[] for k in ('pretrain','pool','val','test','replay')}
    for op in range(4):
        rows=[(op,a,b) for a in range(MOD) for b in range(MOD)
              if op not in (0,2) or a<=b] # canonical commutative expressions
        rng.shuffle(rows)
        parts['val']+=rows[:24]; parts['test']+=rows[24:48]
        if op==0:
            parts['pretrain']+=rows[48:104];parts['replay']+=rows[104:136]
        else:
            parts['pretrain']+=rows[48:64];parts['pool']+=rows[64:]
    flat=sum(parts.values(),[])
    if len(set(flat))!=len(flat):raise ValueError("overlap")
    return parts
def vectors(rows):
    x=np.zeros((len(rows),36),dtype=np.float64)
    for i,(op,a,b) in enumerate(rows):
        x[i,op]=x[i,4+a]=x[i,20+b]=1
    return x,np.array([oracle(r) for r in rows],dtype=np.int64)
class Model:
    def __init__(self,seed):
        rng=np.random.default_rng(seed)
        self.w=[rng.normal(0,.15,(36,96)),np.zeros(96),rng.normal(0,.12,(96,16)),np.zeros(16)]
        self.reset_optimizer()
    def reset_optimizer(self):
        self.m=[np.zeros_like(w) for w in self.w];self.v=[np.zeros_like(w) for w in self.w];self.step=0
    def clone(self):
        other=Model(0);other.w=[w.copy() for w in self.w]
        return other
    def forward(self,x):
        h=np.tanh(x@self.w[0]+self.w[1]);z=h@self.w[2]+self.w[3];z-=z.max(axis=1,keepdims=True)
        p=np.exp(z);p/=p.sum(axis=1,keepdims=True);return h,p
    def update(self,rows,lr=.002,*,vectorizer=None):
        if not len(rows) or type(lr) not in (int,float) or not math.isfinite(lr) or lr<=0:
            raise ValueError("invalid batch or learning rate")
        x,y=(vectors if vectorizer is None else vectorizer)(rows)
        h,p=self.forward(x);n=len(y)
        with np.errstate(divide='ignore',invalid='ignore',over='ignore'):
            loss=-np.log(p[np.arange(n),y]).mean()
            if not math.isfinite(loss):raise FloatingPointError("nonfinite loss")
            p[np.arange(n),y]-=1;p/=n
            t=(p@self.w[2].T)*(1-h*h)
            grads=[x.T@t,t.sum(0),h.T@p,p.sum(0)]
            step=self.step+1;ws=[];ms=[];vs=[]
            for w,m,v,g in zip(self.w,self.m,self.v,grads):
                m=.9*m+.1*g;v=.999*v+.001*g*g
                w=w-lr*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8)
                ws.append(w);ms.append(m);vs.append(v)
        # Rejected nonfinite updates must not corrupt weights or Adam moments.
        if any(not np.isfinite(a).all() for a in ws+ms+vs):
            raise FloatingPointError("nonfinite optimizer state")
        self.w,self.m,self.v,self.step=ws,ms,vs,step
        return float(loss)
    def digest(self):return hashlib.sha256(b''.join(w.tobytes() for w in self.w)).hexdigest()
    def save(self,path):
        with path.open('xb') as f:np.savez(f,*self.w)
    @classmethod
    def load(cls,path):
        m=cls(0)
        with np.load(path,allow_pickle=False) as data:
            ws=[data[f'arr_{i}'].copy() for i in range(4)]
        if any(a.shape!=b.shape or a.dtype!=b.dtype or not np.isfinite(a).all() for a,b in zip(ws,m.w)):
            raise ValueError('bad model')
        m.w=ws;return m
def assess(model,rows):
    result={}
    for group,rr in [('old',[r for r in rows if r[0]==0]),('new',[r for r in rows if r[0]!=0])]:
        x,y=vectors(rr);_,p=model.forward(x);pred=p.argmax(axis=1)
        result[group]=dict(n=len(rr),correct=int(sum(pred==y)),nll=float(-np.log(p[np.arange(len(y)),y]).mean()),records=[
            dict(task=list(r),label=int(l),pred=int(k),correct=bool(k==l)) for r,l,k in zip(rr,y,pred)])
    return result
def rank(model,pool,rng,seen):
    # draw N current-policy categorical trials per task; executable exact oracle,
    # including known positive/negative verifier control on every task.
    x,y=vectors(pool);_,p=model.forward(x)
    empirical=[]
    for r,pi,l in zip(pool,p,y):
        if not verify(r,int(l)) or verify(r,(int(l)+1)%MOD):raise ValueError("oracle control")
        score=float(np.mean(rng.choice(MOD,N_ROLLOUT,p=pi)==l))
        empirical.append(score)
    # novelty over exact semantic tasks (hard dedup) plus low-dimensional overlap,
    # normalized Hamming similarity across operands, conditioned on same operation.
    return dict(zip(pool,empirical))
def select(pool,scores,arm,rng,seen):
    chosen=[];records=[]
    if arm not in ARMS or len(set(pool))!=len(pool):raise ValueError("invalid arm or duplicate candidate")
    for op in (1,2,3):
        candidates=[r for r in pool if r[0]==op and r not in seen]
        if len(candidates)<QUOTA:raise ValueError("not enough valid unique tasks")
        # Candidate identities are unique and never repeated within an arm.
        # The original max Hamming similarity is .5 iff either operand has
        # been seen for the same operation; an exact match is excluded.
        same=[r for r in seen if r[0]==op]
        left={r[1] for r in same};right={r[2] for r in same}
        if arm=='frontier':
            affinity={r:math.exp(-((scores[r]-.2)**2)/(2*.12**2)) for r in candidates}
        for _ in range(QUOTA):
            if arm=='uniform':
                r=candidates[int(rng.integers(len(candidates)))]
            else:
                def priority(r):
                    novelty=.875 if r[1] in left or r[2] in right else 1.
                    return affinity[r]*novelty
                r=max(candidates,key=lambda r:(priority(r),r))
            candidates.remove(r);chosen.append(r);left.add(r[1]);right.add(r[2])
            records.append(dict(task=list(r),empirical_success=scores[r]))
    rng.shuffle(chosen)
    if len(set(chosen))!=3*QUOTA or set(chosen)&seen:raise ValueError("invalid selection")
    return chosen,records
def gate(b,a):
    return (a['new']['correct']>=b['new']['correct']+2 and a['new']['nll']<=b['new']['nll']-.03
            and a['old']['correct']>=b['old']['correct']-1 and a['old']['nll']<=b['old']['nll']+.10)
def paired(b,a):
    result={}
    for k in ('old','new'):
        x,y=b[k]['records'],a[k]['records']
        if len(x)!=len(y) or any(t['task']!=u['task'] or t['label']!=u['label'] for t,u in zip(x,y)):
            raise ValueError("paired task identity mismatch")
        result[k]=dict(gained=sum(not t['correct'] and u['correct'] for t,u in zip(x,y)),
                       lost=sum(t['correct'] and not u['correct'] for t,u in zip(x,y)))
    return result
def run(out,budget):
    start=time.monotonic();parts=splits();out.mkdir(exist_ok=False)
    def check():
        if time.monotonic()-start>=budget:raise TimeoutError("budget expired")
    receipt=dict(scope='NumPy MLP on 4 modular arithmetic synthetic task families; NOT a language model',seeds=list(SEEDS),
                 params=36*96+96+96*16+16,config=dict(cycles=CYCLES,quota=QUOTA,rollouts=N_ROLLOUT,frontier=.2,
                 split_seed=SPLIT_SEED,declared_budget_seconds=budget),split_sha=hashjson(parts),
                 split_sizes={k:len(v) for k,v in parts.items()},results=[])
    (out/'splits.json').write_text(json.dumps(parts,indent=2))
    for seed in SEEDS:
        check();base=Model(seed);rng=np.random.default_rng(seed)
        for _ in range(240):
            check();base.update([parts['pretrain'][i] for i in rng.integers(len(parts['pretrain']),size=24)],.004)
        basehash=base.digest();base.save(out/f'{seed}-base.npz')
        baseline_val=assess(base,parts['val']);baseline_test=assess(base,parts['test'])
        for arm in ARMS:
            m=base.clone();seen=set();cycles=[];val=baseline_val
            for cycle in range(CYCLES):
                check();available=[r for r in parts['pool'] if r not in seen]
                scores=rank(m,available,np.random.default_rng(seed+100+cycle),seen)
                chosen,records=select(available,scores,arm,np.random.default_rng(seed+200+cycle),seen)
                # Same candidate count, gold labels, old replay rows, training steps
                rrng=np.random.default_rng(seed+300+cycle)
                replay=[parts['replay'][i] for i in rrng.integers(len(parts['replay']),size=len(chosen))]
                candidate=m.clone();candidate.reset_optimizer()
                t0=time.monotonic()
                for j in range(0,len(chosen),4):
                    check();candidate.update(chosen[j:j+4]+replay[j:j+4])
                assert candidate.step==24
                cp=out/f'{seed}-{arm}-cycle{cycle}.npz';candidate.save(cp)
                fresh=Model.load(cp);assert fresh.digest()==candidate.digest()
                after=assess(fresh,parts['val']);accepted=gate(val,after)
                cycles.append(dict(cycle=cycle,accepted=accepted,selection=records,selected_sha=hashjson(chosen),
                       replay_sha=hashjson(replay),rollouts=len(available)*N_ROLLOUT,steps=candidate.step,
                       training_examples=2*len(chosen),train_seconds=time.monotonic()-t0,
                       selected_empirical_mean=float(np.mean([r['empirical_success'] for r in records])),
                       selected_frontier_mae=float(np.mean([abs(r['empirical_success']-.2) for r in records])),
                       before=val,after=after,candidate_digest=candidate.digest()))
                if accepted:m=fresh;val=after
                seen.update(chosen) # even rejected cycles cannot reuse identical tasks
            m.save(out/f'{seed}-{arm}-retained.npz');test=assess(Model.load(out/f'{seed}-{arm}-retained.npz'),parts['test'])
            assert base.digest()==basehash
            receipt['results'].append(dict(seed=seed,arm=arm,source_digest=basehash,retained_digest=m.digest(),cycles=cycles,
                test_before=baseline_test,test_after=test,test_switch=paired(baseline_test,test),test_gate=gate(baseline_test,test)))
    receipt['frontier_go']=all(
        gate(next(z['test_after'] for z in receipt['results'] if z['seed']==s and z['arm']=='uniform'),
             next(z['test_after'] for z in receipt['results'] if z['seed']==s and z['arm']=='frontier'))
        and next(z['test_gate'] for z in receipt['results'] if z['seed']==s and z['arm']=='frontier') for s in SEEDS)
    receipt['seconds']=time.monotonic()-start
    (out/'receipt.json').write_text(json.dumps(receipt,indent=2,allow_nan=False))
    return receipt
def export_verified(run_dir,output,seed,arm,cycle):
    parts=splits()
    receipt=json.loads((run_dir/'receipt.json').read_text())
    if receipt['split_sha']!=hashjson(parts):raise ValueError('split identity')
    z=next(z for z in receipt['results'] if z['seed']==seed and z['arm']==arm)
    picked=next(c for c in z['cycles'] if c['cycle']==cycle)
    if type(picked.get('accepted')) is not bool or type(picked.get('selection')) is not list:
        raise ValueError('invalid receipt metadata')
    seen=set();rows=[]
    for rec in picked['selection']:
        task=tuple(rec['task']);label=oracle(task)
        success=rec['empirical_success']
        if task not in parts['pool'] or task in seen or not verify(task,label) or type(success) not in (int,float) or not 0<=success<=1:raise ValueError('invalid export task')
        seen.add(task);op,a,b=task;expr=(f'{a} + {b}',f'{a} - {b}',f'{a} × {b}',f'{a} + 2 × {b}')[op]
        rows.append(dict(task_id=hashjson(task),messages=[dict(role='user',content=f'Вычисли ({expr}) mod 16. Ответь целым числом от 0 до 15.'),dict(role='assistant',content=str(label))],
                         task=list(task),oracle_label=label,scope='synthetic modular arithmetic; experimental, not MERA',seed=seed,arm=arm,cycle=cycle,
                         accepted=picked['accepted'],success=rec['empirical_success']))
    if len(rows)!=3*QUOTA or any(sum(r['task'][0]==op for r in rows)!=QUOTA for op in (1,2,3)):raise ValueError('quota')
    with output.open('x',encoding='utf-8') as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    return len(rows)
def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path)
    parser.add_argument('--export-run',type=Path);parser.add_argument('--jsonl',type=Path);parser.add_argument('--seed',type=int,choices=SEEDS);parser.add_argument('--arm',choices=ARMS);parser.add_argument('--cycle',type=int,choices=range(CYCLES))
    parser.add_argument('--seconds',type=int,default=300)
    args=parser.parse_args()
    if args.export_run is not None:
        if args.out or args.jsonl is None or args.seed is None or args.arm is None or args.cycle is None:parser.error('export needs --jsonl --seed --arm --cycle, no --out')
        print('exported',export_verified(args.export_run,args.jsonl,args.seed,args.arm,args.cycle),'verified synthetic rows (experimental)');return
    if args.out is None:parser.error('--out required')
    if not 1<=args.seconds<=1800:parser.error('seconds must be 1..1800')
    result=run(args.out,args.seconds)
    for x in result['results']:
        print(x['seed'],x['arm'],'accepted',[r['accepted'] for r in x['cycles']],
              'frontier mae',[round(r['selected_frontier_mae'],4) for r in x['cycles']],
              'test',[(k,v['correct'],round(v['nll'],4)) for k,v in x['test_after'].items()])
    print('FRONTIER GO:',result['frontier_go'], 'seconds:',result['seconds'])
if __name__=='__main__':main()

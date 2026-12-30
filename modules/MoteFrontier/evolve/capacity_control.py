"""Exploratory old-task capacity control, separate from locked primary result."""
import json
from pathlib import Path
import numpy as np
from evolve_r2 import oracle,splits,SEEDS
def features(rows):
    # Independent operand encoding, no derived result feature.
    # Harmonic input encoding exposes periodic structure; no arithmetic oracle label in x.
    result=[]
    for op,a,b in rows:
        angles=2*np.pi*np.array([a,b])[:,None]*np.arange(1,9)/16
        result.append(np.r_[np.eye(4)[op],np.sin(angles).flatten(),np.cos(angles).flatten()])
    return np.array(result),np.array([oracle(z) for z in rows])
def fit(seed):
    from evolve_r2 import Model
    import evolve_r2
    evolve_r2.vectors=features # 36 dimensions, original Model untouched
    m=Model(seed);rng=np.random.default_rng(seed);parts=splits()
    old=[r for r in parts['pretrain'] if r[0]==0]
    for _ in range(240):
        m.update([old[i] for i in rng.integers(len(old),size=24)],.004)
    def score(split):
        x,y=features([r for r in parts[split] if r[0]==0]);p=m.forward(x)[1]
        return dict(n=len(y),correct=int(sum(p.argmax(1)==y)),nll=float(-np.log(p[np.arange(len(y)),y]).mean()))
    return dict(seed=seed,steps=240,train_examples=5760,unique_train=len(old),test=score('test'),val=score('val'))
result=[fit(s) for s in SEEDS]
with Path('capacity-control.json').open('x') as f:json.dump({'exploratory':True,'results':result},f,indent=2)
print(result)

"""Train a small numerical extractor on randomized symbolic records on CPU."""
from pathlib import Path
import hashlib, json,random,time,math,os,ctypes
import torch
import torch.nn.functional as F
from .pointer import Reader, SOURCE

def row(rng):
    seq=[7]*rng.randrange(6)
    target=0
    count=rng.randint(3,9)
    wanted=rng.randrange(count+1)
    reverse=rng.random()<.20
    stop=rng.choice([[8],[6],[6,6],[8,6]])
    for idx in range(count):
        fields=[3]+[4]*rng.randrange(3)
        if wanted==idx and rng.random()<.15:fields=[4]
        rng.shuffle(fields)
        record=[7]*rng.randint(1,3)+[2 if idx==wanted else 1]
        if reverse:record=[7]*rng.randint(0,1)
        for f in fields:
            record+=rng.choice([[],[5],[8],[7],[7,7]])+[f]+rng.choice([[],[5],[7],[5],[7,7],[7,5]])
            if wanted==idx and f==3:target=len(seq)+len(record)+1
            record+=[1]
        if reverse:record+=[7,7,2 if idx==wanted else 1]
        if len(seq)+len(record)>150:
            if target>len(seq):target=0
            break
        seq+=record+stop
    return seq+[0]*(160-len(seq)),target

def batch(rng,n):
    x,y=zip(*(row(rng) for _ in range(n)))
    return torch.tensor(x),torch.tensor(y)

def main(steps=4200):
    torch.set_num_threads(1)
    if os.name=='nt':ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1),0x4000)
    torch.manual_seed(2177)
    r=random.Random(631153)
    validation=batch(random.Random(918763),512)
    model=Reader()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.002)
    history=[]
    best=-1
    for i in range(steps):
        t=time.monotonic()
        optimizer.param_groups[0]['lr']=.002*(.12+.88*math.cos(math.pi*i/steps*.5)**2)
        x,y=batch(r,48)
        optimizer.zero_grad(set_to_none=True)
        loss=F.cross_entropy(model(x),y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
        optimizer.step()
        if (i+1)%300==0:
            with torch.no_grad():
                X,Y=validation
                pred=model(X).argmax(-1)
                correct=int((pred==Y).sum())
                history.append(dict(step=i+1,valid_correct=correct,n=len(Y),loss=loss.item()))
                if correct>best:
                    best=correct
                    chosen=i+1
                    state={k:v.clone() for k,v in model.state_dict().items()}
                print(history[-1],flush=True)
        time.sleep(.8*(time.monotonic()-t))
    with SOURCE.open('xb') as f:torch.save(state,f)
    out=dict(sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),steps=steps,selected=chosen,rows=steps*48,
             parameters=sum(p.numel() for p in model.parameters()),history=history)
    SOURCE.with_suffix('.json').write_text(json.dumps(out,indent=2),encoding='utf8')

if __name__=='__main__':main()

"""Synthetic negative controls: deliberately wrong cuts for diagnosis only."""
from run_utils import *
import unittest.mock as mock,argparse,dataclasses

def grad_arrays(st):
    m,h,_,_=st
    def one(named):
        names=[];values=[]
        for n,q in named:
            if q.requires_grad:
                names.append(n)
                values.append(torch.zeros_like(q).ravel() if q.grad is None else q.grad.detach().ravel().clone())
        return names,torch.cat(values)
    return one(m.named_parameters()),one(h.named_parameters())


def diff(ref,fork):
    out={}
    for tag,(a,b) in zip(('adapter','head'),zip(grad_arrays(ref),grad_arrays(fork))):
        assert a[0]==b[0];x,y=a[1],b[1]
        out[tag]=dict(leaves=len(a[0]),elements=x.numel(),reference_norm=float(x.norm()),candidate_norm=float(y.norm()),max_abs=float((x-y).abs().max()),relative_l2=float((x-y).norm()/x.norm().clamp_min(1e-30)),cosine=float(Fcos(x,y)))
    return out

def Fcos(x,y):return torch.dot(x,y)/(x.norm()*y.norm()).clamp_min(1e-30)


def main():
    par=argparse.ArgumentParser();par.add_argument('--out',required=True,type=Path);args=par.parse_args();assert not args.out.exists();records=[]
    for mode,sd in [('lora',71),('qlora',73)]:
        base_st=state(seed=sd,mode=mode,micro=1);ok=state(seed=sd,mode=mode,micro=1);wrong=state(seed=sd,mode=mode,micro=1);no_h=state(seed=sd,mode=mode,micro=1)
        # Include supervised teacher-forced positions inside the common prefix.
        # This is intentionally a geometry stress test, not a training corpus.
        P=257;batch=[(ids,P-3) for ids,_ in rows(P,4,seed=sd+101)]
        x=step(base_st,batch,'baseline');y=step(ok,batch,'candidate');right=diff(base_st,ok);assert right['adapter']['max_abs']<2e-5 and right['adapter']['relative_l2']<1e-4
        # Intercept exactly the final 45-output prefix VJP; head-bank uses only
        # two outputs and remains unchanged. This branch is deliberately wrong.
        real_backward=torch.autograd.backward
        for label,st in [('omit_all_prefix_vjp',wrong),('omit_prefix_hidden_vjp',no_h)]:
            skipped=[]
            def altered(tensors,grad_tensors=None,*a,**kw):
                if isinstance(tensors,tuple) and len(tensors)==45 and all(isinstance(t,torch.Tensor) for t in tensors):
                    skipped.append(1)
                    if label=='omit_all_prefix_vjp':return
                    return real_backward(tuple(tensors[1:]),tuple(grad_tensors[1:]),*a,**kw)
                return real_backward(tensors,grad_tensors,*a,**kw)
            with mock.patch.object(torch.autograd,'backward',altered):
                z=step(st,batch,'candidate')
            assert skipped==[1],skipped
            bad=diff(base_st,st)
            records.append(dict(peft=mode,seed=sd,ablation=label,active_prefix_outputs=y[1].differentiated_prefix_outputs,correct=right,incorrect=bad,losses=dict(baseline=x[0][0],correct=y[0][0],incorrect=z[0][0]),scope='negative control only; never used in optimizer profile'))
            print(mode,label,json.dumps(bad),flush=True)
    args.out.write_text(json.dumps(records,indent=2,allow_nan=False))
if __name__=='__main__':main()

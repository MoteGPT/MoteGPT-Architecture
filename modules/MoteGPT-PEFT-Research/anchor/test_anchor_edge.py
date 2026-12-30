import json,torch,dataclasses
from mote_anchor import make_sketch,anchor_penalty,Sketch
from mote_anchor_prox import project,budget_from_quant_noise

torch.set_num_threads(1)
W=torch.ones(1,1);Q=torch.zeros_like(W);X=W.clone();A=W.clone();B=W.clone();sk=make_sketch(W,Q,X,width=1)
results=[]
def refuse(name,f):
 try:f()
 except ValueError:results.append(name)
 else:raise AssertionError(f'accepted {name}')
# Inputs all finite; overflow/underflow introduced by derived squared energy,
# ref signal or residual itself. Previous R1 accepted the reviewer fixture.
for name,w,q,x in (
 ('ref_energy_overflow',W*1e20,Q,X),('activation_energy_overflow',W,Q,X*1e20),('zero_activation_energy',W,Q,X*0),('zero_ref_energy',W*0,Q,X),
 ('residual_overflow',W,Q-3e38,X*2),('reference_signal_overflow',W*1e35,Q,X*1e10),
 ('input_nan',W*float('nan'),Q,X),('empty_feature',W[:,:0],Q[:,:0],X[:,:0])):
 refuse(name,lambda w=w,q=q,x=x:make_sketch(w,q,x,width=1))
for name,bad in (
 ('denom_inf',dataclasses.replace(sk,denominator=torch.tensor(float('inf')))),('denom_nan',dataclasses.replace(sk,denominator=torch.tensor(float('nan')))),
 ('denom_zero',dataclasses.replace(sk,denominator=torch.tensor(0.))),('denom_negative',dataclasses.replace(sk,denominator=torch.tensor(-1.))),
 ('denom_nonscalar',dataclasses.replace(sk,denominator=torch.tensor([1.]))),('denom_integer',dataclasses.replace(sk,denominator=torch.tensor(1))),
 ('sketch_nan_S',dataclasses.replace(sk,S=sk.S*float('nan'))),('sketch_inf_R',dataclasses.replace(sk,R=sk.R*float('inf'))),
 ('sketch_width_mismatch',dataclasses.replace(sk,S=torch.ones(1,2))),('sketch_dim_metadata_mismatch',dataclasses.replace(sk,feature_dim=2)),
 ('sketch_captured_nan',dataclasses.replace(sk,captured_energy=float('nan'))),('sketch_zero_count',dataclasses.replace(sk,row_count=0)),('sketch_wrong_type',None)):
 refuse('S_'+name,lambda bad=bad:anchor_penalty(A,B,bad,2.));refuse('P_'+name,lambda bad=bad:project(A,B,bad,2.,.01));refuse('budget_'+name,lambda bad=bad:budget_from_quant_noise(bad))
for name,bad in [('cast_D_overflow',dataclasses.replace(sk,denominator=torch.tensor(1e100,dtype=torch.float64))),('cast_D_underflow',dataclasses.replace(sk,denominator=torch.tensor(1e-100,dtype=torch.float64))),('cast_S_overflow',dataclasses.replace(sk,S=torch.tensor([[1e100]],dtype=torch.float64)))]:
 refuse(name,lambda bad=bad:anchor_penalty(A,B,bad,2.))
for name,a,b,s in [('finite_residual_squared_overflow',A*1e10,B*1e10,2.),('finite_matmul_overflow',A*1e20,B*1e20,2.),('scale_overflow',A,B,1e100),('scale_nonfinite',A,B,float('inf')),('scale_bool',A,B,True),('scale_hugeint',A,B,10**1000),('factor_nan',A*float('nan'),B,2.),('factor_bad_shape',torch.tensor(1.),B,2.)]:
 refuse(name,lambda a=a,b=b,s=s:anchor_penalty(a,b,sk,s))
refuse('budget_derived_overflow',lambda:budget_from_quant_noise(dataclasses.replace(sk,R=torch.tensor([[1e200]],dtype=torch.float64))))
refuse('projection_metric_overflow',lambda:project(A.double()*1e200,B.double(),sk,2.,.01))
refuse('projection_radial_discriminant_overflow',lambda:project(A.double(),B.double()*1e100,sk,2.,.01))
refuse('projection_initial_drift_overflow',lambda:project(A.double(),B.double()*1e155,dataclasses.replace(sk,denominator=torch.tensor(1e300,dtype=torch.float64)),2.,1e100))
# Ordinary path remains differentiable. FP64 extreme but finite useful signal is accepted.
a=torch.ones(1,1,dtype=torch.float64,requires_grad=True);b=torch.ones_like(a,requires_grad=True)
large=make_sketch(W.double()*1e20,Q.double(),X.double(),width=1);loss=anchor_penalty(a,b,large,2.);loss.backward();assert loss.isfinite() and a.grad.isfinite().all() and b.grad.isfinite().all()
# A manually constructed sketch can carry non-leaf autograd history; the
# penalty must treat it as constant and permit repeated independent backwards.
source=sk.S.clone().requires_grad_(); residual=sk.R.clone().requires_grad_(); denominator=sk.denominator.clone().requires_grad_()
user_sketch=dataclasses.replace(sk,S=source*2,R=residual+1,denominator=denominator*2)
a=A.clone().requires_grad_();b=B.clone().requires_grad_()
for _ in range(2):
    a.grad=b.grad=None
    anchor_penalty(a,b,user_sketch,2.).backward()
    assert a.grad.isfinite().all() and b.grad.isfinite().all()
    assert all(t.grad is None for t in (source,residual,denominator))
assert not any(t.requires_grad for t in (user_sketch.to('cpu').S,user_sketch.to('cpu').R,user_sketch.to('cpu').denominator))
print(json.dumps(dict(refusals=len(results),refused=results,large_finite_fp64_accepted=True,large_finite_loss=float(loss.detach()),sketch_constant_repeat_backward=True),indent=2))

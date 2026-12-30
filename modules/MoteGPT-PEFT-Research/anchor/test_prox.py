import json,torch,math
from mote_anchor import make_sketch,anchor_penalty,Sketch
from mote_anchor_prox import project,budget_from_quant_noise

torch.manual_seed(32181);torch.set_num_threads(1)
errs=[];moves=[];gauge=[];kkt=[];unchanged=0
for i in range(64):
    d=13+i%7;o=17+i%8;r=4+i%3;n=80;k=9
    W=torch.randn(o,d,dtype=torch.float64);Q=W+.05*torch.randn(o,d,dtype=torch.float64);X=torch.randn(n,d,dtype=torch.float64)
    S=make_sketch(W,Q,X,width=k);budget=budget_from_quant_noise(S)
    A=torch.randn(r,d,dtype=torch.float64);B=torch.randn(o,r,dtype=torch.float64)*.7
    P=project(A,B,S,2.,budget);R=project(A,B,S,2.,budget,method='radial');assert P.projected and R.projected
    assert P.after<=budget+1e-7 and R.after<=budget+1e-7 and P.move_sq<=R.move_sq+1e-7
    # In transformed coordinates, same effective proposed matrix and feasible set.
    G=torch.randn(r,r,dtype=torch.float64)+4*torch.eye(r,dtype=torch.float64)
    A2=G@A;B2=B@torch.linalg.inv(G);p2=project(A2,B2,S,2.,budget)
    gauge.append(float((P.B@A-p2.B@A2).abs().max()));assert gauge[-1]<1e-9
    # KKT stationarity in original coordinates, scaling by actual proximal force.
    C=A@A.T;K=2*A@S.S;term=4*(P.B-B)@C;lag=P.mu*(P.B@K-S.R)@K.T
    stat=float((term+lag).norm()/(term.norm()+lag.norm()).clamp_min(1e-20));kkt.append(stat);assert stat<1e-8
    # Independent high-dimensional exact map objective.
    direct=float((2*(P.B-B)@A).square().sum());assert abs(direct-P.move_sq)<1e-8
    # FP32 committed update is also bounded.
    F=project(A.float(),B.float(),S.to('cpu'),2.,budget)
    errs.append(max(0,F.after-budget));moves.append(P.move_sq/R.move_sq)
    if P.move_sq<R.move_sq:unchanged+=1
# Already feasible returns byte-identical update.
A=torch.randn(4,16);B=torch.zeros(8,4);W=torch.randn(8,16);X=torch.randn(64,16);S=make_sketch(W,W,X,width=8)
P=project(A,B,S,2.,.01);assert not P.projected and torch.equal(P.B,B)
# Explicit off-subspace counterexample / assertion of LOCAL-only nature.
W=torch.eye(2);S=Sketch(torch.tensor([[1.],[0.]]),torch.zeros(2,1),torch.tensor(1.),.5,4,2)
A=torch.tensor([[0.,1.]]);B=torch.tensor([[100.],[0.]])
P=project(A,B,S,1.,.01);assert not P.projected and P.after==0.0
assert (B@A@torch.tensor([0.,1.])).norm().item()==100.
print(json.dumps(dict(random_cases=64,float32_max_cap_excess=max(errs),max_gauge_effective_map_error=max(gauge),max_kkt_relative_stationarity=max(kkt),strictly_less_displacement_cases=unchanged,min_move_ratio=min(moves),mean_move_ratio=sum(moves)/len(moves),max_move_ratio=max(moves),feasible_passthrough_exact=True,off_subspace_counterexample=dict(anchor=0.,unseen_feature_drift=100.)),indent=2))

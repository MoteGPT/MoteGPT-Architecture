import json,torch,math
from mote_anchor import make_sketch,Sketch
from mote_anchor_prox import project,budget_from_quant_noise

torch.set_num_threads(1);torch.manual_seed(490172)
res=[];refs=[];comp=[];gauges=[];kkt=[];pyth=[];worst=0.
for typ in ('k_lt_r','rankdef_Z_thin','rankdef_Z_square','k_eq_r','k_gt_r'):
    for i in range(24):
        r=5+i%3;d=2*r+5;o=10+i%6;k={'k_lt_r':r-2,'rankdef_Z_thin':r-2,'rankdef_Z_square':r,'k_eq_r':r,'k_gt_r':r+2}[typ]
        dtype=torch.float64;A=torch.randn(r,d,dtype=dtype);B=torch.randn(o,r,dtype=dtype)*.8
        W=torch.randn(o,d,dtype=dtype);Q=W+.05*torch.randn_like(W);X=torch.randn(60,d,dtype=dtype)
        sk=make_sketch(W,Q,X,width=k)
        if typ.startswith('rankdef_Z'):
            S=sk.S.clone();S[:,1:]=S[:,:1];R=(W-Q)@S;D=(W@S).square().sum();sk=Sketch(S,R,D,1.,60,d)
        budget=budget_from_quant_noise(sk);s=2.
        p=project(A,B,sk,s,budget);rad=project(A,B,sk,s,budget,method='radial');assert p.projected and rad.projected
        assert p.after<=budget+1e-7 and p.move_sq <= rad.move_sq+1e-8
        worst=max(worst,p.after-budget)
        C=A@A.T;L=torch.linalg.cholesky(C);H0=s*B@L;H=s*p.B@L;Z=torch.linalg.solve_triangular(L,A@sk.S,upper=False)
        # Independent exact KKT linear-system oracle; no SVD used in this solve.
        expected=torch.linalg.solve(torch.eye(r,dtype=dtype)+p.mu*Z@Z.T,(H0+p.mu*sk.R@Z.T).T).T
        ref=float((H-expected).abs().max());refs.append(ref);assert ref<1e-8
        N=torch.eye(r,dtype=dtype)-Z@torch.linalg.pinv(Z)
        delta=(H-H0)@N;err=float(delta.abs().max());comp.append(err);assert err<1e-9
        d1=(H-H0);d2=Z@Z.T;dd=d1+p.mu*((H@Z-sk.R)@Z.T);err=float(dd.norm()/(d1.norm()+1e-20));kkt.append(err);assert err<1e-8
        G=torch.randn(r,r,dtype=dtype)+r*torch.eye(r,dtype=dtype)
        p2=project(G@A,B@torch.linalg.inv(G),sk,s,budget);err=float((s*p.B@A-s*p2.B@G@A).abs().max());gauges.append(err);assert err<1e-8
        lhs=(s*(rad.B-B)@A).square().sum();rhs=(s*(p.B-B)@A).square().sum()+(s*(rad.B-p.B)@A).square().sum();pyth.append(float(rhs-lhs));assert rhs<=lhs+1e-8
        pf=project(A.float(),B.float(),sk,s,budget);assert pf.after<=budget+1e-7
        res.append(typ)
# Nullspace preservation exact fixture: k<r, A=I, only first coordinate seen.
A=torch.eye(3,dtype=torch.float64);B=torch.tensor([[3.,100.,-20.]],dtype=torch.float64);S=torch.tensor([[1.],[0.],[0.]],dtype=torch.float64);sk=Sketch(S,torch.zeros(1,1,dtype=torch.float64),torch.tensor(1.,dtype=torch.float64),.33,1,3)
p=project(A,B,sk,1.,.04);assert p.after<=.04 and torch.equal(p.B[:,1:],B[:,1:]);assert p.move_sq<8 and p.radial_move_sq>1000
# A is rank-deficient or ill-conditioned; even a feasible proposal is declined.
refusals=0
for aa in (torch.tensor([[1.,0.],[1.,0.]]), torch.tensor([[1.,0.],[0.,1e-8]])):
    ss=Sketch(torch.eye(2),torch.zeros(1,2),torch.tensor(1.),1.,2,2)
    for bb in (torch.zeros(1,2), torch.ones(1,2)*100):
        for method in ('prox','radial'):
            try:project(aa,bb,ss,1.,.01,method=method)
            except ValueError:refusals+=1
            else:raise AssertionError('rank-deficient or ill-conditioned A accepted')
# Null geometry, non-finite tolerance and wrong dtype refuse cleanly.
for badA,tolerance in ((torch.tensor(1.),1e-7),(A.to(torch.int64),1e-7),(A,float('nan'))):
    try:project(badA,B,sk,1.,.04,tol=tolerance)
    except ValueError:refusals+=1
    else:raise AssertionError('bad geometry/tol accepted')
print(json.dumps(dict(cases={typ:res.count(typ) for typ in sorted(set(res))},total=len(res),max_independent_linear_solve_error=max(refs),max_nullspace_drift=max(comp),max_gauge_effective_map_error=max(gauges),max_kkt_relative=max(kkt),max_pythagorean_violation=max(0,max(pyth)),max_cap_excess=worst,fixture_unconstrained_coordinates_bit_exact=True,fixture_prox_move_sq=p.move_sq,fixture_radial_move_sq=p.radial_move_sq,refusals=refusals),indent=2))

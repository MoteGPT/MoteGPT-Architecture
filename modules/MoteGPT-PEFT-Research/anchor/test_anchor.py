import io, json, math, sys, pathlib
import torch
from mote_anchor import make_sketch,anchor_penalty


def tests():
    torch.manual_seed(8011); torch.set_num_threads(1)
    dt=torch.float64; d,o,r,n=13,17,5,39
    W=torch.randn(o,d,dtype=dt);Q=W+0.07*torch.randn(o,d,dtype=dt);X=torch.randn(n,d,dtype=dt)
    A=torch.randn(r,d,dtype=dt,requires_grad=True);B=torch.randn(o,r,dtype=dt,requires_grad=True);s=2.0
    full=make_sketch(W,Q,X,width=d)
    # Direct empirical old layer-output relative squared error.
    E=(Q+s*B@A-W);ref=(E@X.T).square().sum()/(W@X.T).square().sum()
    got=anchor_penalty(A,B,full,s)
    ga,gb=torch.autograd.grad(got,(A,B),retain_graph=True);ra,rb=torch.autograd.grad(ref,(A,B),retain_graph=True)
    z=s*B@A@full.S-full.R
    anaA=2*s*(B.T@z@full.S.T)/full.denominator
    anaB=2*s*(z@(A@full.S).T)/full.denominator
    torch.testing.assert_close(got,ref,rtol=1e-12,atol=1e-12)
    torch.testing.assert_close(ga,ra,rtol=1e-12,atol=1e-12);torch.testing.assert_close(gb,rb,rtol=1e-12,atol=1e-12)
    torch.testing.assert_close(ga,anaA,rtol=1e-12,atol=1e-12);torch.testing.assert_close(gb,anaB,rtol=1e-12,atol=1e-12)
    # Nonorthogonal, nonscalar gauge: A'=G A, B'=B G^-1.
    G=torch.randn(r,r,dtype=dt)+3*torch.eye(r,dtype=dt)
    Ap=G@A;Bp=B@torch.linalg.inv(G)
    gp=anchor_penalty(Ap,Bp,full,s);torch.testing.assert_close(gp,got,rtol=1e-12,atol=1e-12)
    trunc=make_sketch(W,Q,X,width=4)
    E=E.detach(); nn=(E@X.T).square().sum()/n; nk=(s*B@A@trunc.S-trunc.R).detach().square().sum()
    sigma=torch.linalg.svdvals(X);bound=torch.linalg.matrix_norm(E,ord=2).square()*sigma[4:].square().sum()/n
    assert nk <= nn+1e-12 and nn-nk <= bound+1e-12
    # Zero coefficient exactly preserves ordinary gradients.
    x=torch.randn(11,d,dtype=dt); y=torch.randn(11,o,dtype=dt)
    data=(x@(Q+s*B@A).T-y).square().mean()
    g1=torch.autograd.grad(data,(A,B),retain_graph=True)
    g2=torch.autograd.grad(data+0*anchor_penalty(A,B,trunc,s),(A,B))
    assert all(torch.equal(a,b) for a,b in zip(g1,g2))
    # Real torch AdamW checkpoint/resume toy; save fixed sketch, params and optimizer.
    def fit(restored=None):
        torch.manual_seed(301)
        a=torch.nn.Parameter(torch.randn(r,d));b=torch.nn.Parameter(torch.zeros(o,r));opt=torch.optim.AdamW([a,b],lr=.002)
        sk=make_sketch(W.float(),Q.float(),X.float(),width=6);D=x.float();Y=y.float();F=Q.float()
        if restored is not None:
            with torch.no_grad():a.copy_(restored['A']);b.copy_(restored['B'])
            opt.load_state_dict(restored['optimizer'])
            assert all(torch.equal(t,u) for t,u in zip((sk.S,sk.R,sk.denominator),restored['anchor']))
        return a,b,opt,sk,D,Y,F
    def step(state):
        a,b,opt,sk,D,Y,F=state;opt.zero_grad(set_to_none=True)
        l=(D@(F+2*b@a).T-Y).square().mean()+4*anchor_penalty(a,b,sk,2.)
        l.backward();assert all(p.grad.isfinite().all() for p in (a,b));opt.step();assert all(p.isfinite().all() for p in (a,b));return float(l.detach())
    st=fit();ls=[step(st) for _ in range(3)];a,b,opt,sk,*_=st
    cp=io.BytesIO();torch.save({'A':a.detach(),'B':b.detach(),'optimizer':opt.state_dict(),'anchor':[sk.S,sk.R,sk.denominator]},cp);cp.seek(0)
    st2=fit(torch.load(cp,weights_only=True));l0=step(st);l1=step(st2); assert l0==l1 and all(torch.equal(x,y) for x,y in zip(st[:2],st2[:2]))
    for key in opt.state_dict()['state']:
        assert all(torch.equal(v,st2[2].state_dict()['state'][key][k]) for k,v in opt.state_dict()['state'][key].items())
    failures=0
    for args in ((W[:,:-1],Q,X), (W,Q,X*0), (W,Q*float('nan'),X)):
        try:make_sketch(*args,width=4)
        except ValueError: failures+=1
    assert failures==3
    print(json.dumps(dict(test='anchor unit oracle',pass_checks=9,value_error=float((got-ref).abs().detach()),max_grad_error=max(float((ga-ra).abs().max()),float((gb-rb).abs().max())),manual_grad_error=max(float((ga-anaA).abs().max().detach()),float((gb-anaB).abs().max().detach())),gauge_error=float((gp-got).abs().detach()),truncated_energy=trunc.captured_energy,tail_residual=float(nn-nk),tail_bound=float(bound),zero_coefficient_exact=True,torch_adam_resume_exact=True,malformed_rejected=failures),indent=2))
if __name__=='__main__':tests()

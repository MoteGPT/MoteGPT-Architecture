"""MoteAnchor-P: gauge-covariant rank-preserving projection of a proposed LoRA B.

For fixed full-row-rank A, solve the convex constrained problem
  minimize ||s (B-B0) A||_F^2
  subject to ||s B A S - R||_F^2 <= budget * D,
where D is the fixed old reference activation energy. Zero B must be strictly
feasible; callers derive budget >= inherent NF4 residual energy. Never mutates
factors. Numerical failures are refused, not silently treated as valid caps.
Only the LOCAL sketch constraint is guaranteed, not end-to-end retention.
R2: preserve the nullspace complement for rank > sketch width; reject bad A conditioning before passthrough.
"""
from dataclasses import dataclass
import math
import numpy as np
import torch
from mote_anchor import Sketch,anchor_penalty,validate_sketch,_positive_scalar

@dataclass(frozen=True)
class Projection:
    B: torch.Tensor
    before: float
    after: float
    budget: float
    projected: bool
    move_sq: float
    radial_move_sq: float
    mu: float
    method: str


@torch.no_grad()
def _raw_loss(A,B,sketch,scale):
    z=scale*(B.double()@(A.double()@sketch.S.double()))-sketch.R.double()
    return float(z.square().sum()/sketch.denominator.double())


@torch.no_grad()
def project(A,B0,sketch:Sketch,scale,budget,*,method='prox',tol=1e-7):
    if method not in ('prox','radial'):raise ValueError('invalid projection settings')
    budget=_positive_scalar(budget,'budget');scale=_positive_scalar(scale,'scale');tol=_positive_scalar(tol,'tol')
    validate_sketch(sketch)
    mats=(A,B0,sketch.S,sketch.R)
    if not all(isinstance(v,torch.Tensor) and v.ndim==2 and v.dtype in (torch.float32,torch.float64) for v in mats):
        raise ValueError('expected CPU FP32/64 matrices')
    if not isinstance(sketch.denominator,torch.Tensor) or sketch.denominator.numel()!=1 or sketch.denominator.dtype not in (torch.float32,torch.float64):
        raise ValueError('invalid scalar denominator')
    if any(v.device.type!='cpu' for v in (*mats,sketch.denominator)):
        raise ValueError('research projection tested on CPU only')
    if not all(min(v.shape)>0 for v in mats) or A.shape[0]>A.shape[1] or B0.shape[1]!=A.shape[0] or sketch.S.shape[0]!=A.shape[1] or sketch.R.shape!=(B0.shape[0],sketch.S.shape[1]):
        raise ValueError('bad projection geometry')
    aa=A.detach().double();bb=B0.detach().double();S=sketch.S.double();R=sketch.R.double();D=float(sketch.denominator.double())
    if D<=0 or not math.isfinite(D) or not all(torch.isfinite(v).all() for v in (aa,bb,S,R)):
        raise ValueError('nonfinite projection state')
    C=aa@aa.T
    if not torch.isfinite(C).all().item():raise ValueError('nonfinite factor metric')
    L,info=torch.linalg.cholesky_ex(C)
    if int(info)!=0:raise ValueError('A is not full row rank')
    eig=torch.linalg.eigvalsh(C)
    if eig[0]<=0 or not eig.isfinite().all() or float(eig[-1]/eig[0])>1e10:raise ValueError('A gauge conditioning outside tested range')
    old_out=scale*(bb@(aa@S)); old_resid=old_out-R
    old=float(old_resid.square().sum()/D)
    if not math.isfinite(old):raise ValueError('nonfinite initial drift')
    if old<=budget:return Projection(B0.detach().clone(),old,old,budget,False,0.,0.,0.,method)
    # Tiny interior margin to leave a safe FP32 rounding distance at publication.
    margin=min(budget*1e-4,tol/8); target=(budget-margin)*D
    zero=float(R.square().sum())
    if not all(math.isfinite(v) for v in (target,zero)) or not zero<target:raise ValueError('zero-factor feasibility not established')
    # The radial cap is a feasible same-budget control (B=gamma B0); objective is monotone
    # on the branch after the positive root since gamma=0 is strictly feasible.
    qa=float(old_out.square().sum());qb=-2*float((old_out*R).sum());qc=zero-target
    disc2=qb*qb-4*qa*qc
    if not all(math.isfinite(v) for v in (qa,qb,qc,disc2)) or not qa>0 or not qc<0 or disc2<=0:raise ValueError('invalid radial geometry')
    disc=math.sqrt(disc2)
    divisor=2*qa if qb<0 else qb+disc
    if not math.isfinite(divisor) or divisor<=0:raise ValueError('invalid radial divisor')
    gamma=(-qb+disc)/divisor if qb<0 else (-2*qc)/divisor
    if not math.isfinite(gamma):raise ValueError('nonfinite radial correction')
    gamma=max(0.,min(1.,gamma))
    radial=bb*gamma;rad_move=float(((scale*(radial-bb))@L).square().sum())
    if not math.isfinite(rad_move):raise ValueError('nonfinite radial displacement')
    if method=='radial':out=radial;mu=0.
    else:
        # H=s B L, Z=L^-1 A S. Then objective ||H-H0||^2; constraint ||HZ-R||².
        H0=scale*bb@L; Z=torch.linalg.solve_triangular(L,aa@S,upper=False)
        if not all(torch.isfinite(v).all().item() for v in (H0,Z)):raise ValueError('nonfinite transformed geometry')
        U,sigma,Vh=torch.linalg.svd(Z,full_matrices=False)
        if not all(torch.isfinite(v).all().item() for v in (U,sigma,Vh)):raise ValueError('nonfinite transformed SVD')
        h=H0@U;rr=R@Vh.T;perp=R-rr@Vh
        err=h*sigma-rr; d2=err.square().sum(0).numpy(); sq=sigma.square().numpy()
        if not np.isfinite(d2).all() or not np.isfinite(sq).all():raise ValueError('nonfinite dual coefficients')
        zero_s=sq<=max(float(sq.max())*1e-20,1e-30)
        fixed=float(perp.square().sum())+float(d2[zero_s].sum());target_a=target-fixed
        if not math.isfinite(target_a) or target_a<=0 or zero_s.all():raise ValueError('numerical feasibility failure')
        d2f=d2[~zero_s];sqf=sq[~zero_s]
        # Monotone residual; this analytic bracket is sufficient by smallest active sigma.
        hi=max(1e-16,(math.sqrt(float(d2f.sum())/target_a)-1.)/float(sqf.min()))
        if not math.isfinite(hi) or hi>1e16:raise ValueError('dual multiplier outside stable range')
        def res(v):return float((d2f/(1.+v*sqf)**2).sum())
        # Guard slight error of analytic bound from floating rounding.
        for _ in range(8):
            if res(hi)<=target_a:break
            hi*=2.
        else:raise ValueError('failed dual bracket')
        lo=0.
        for _ in range(40):
            mid=(lo+hi)/2
            if res(mid)>target_a:lo=mid
            else:hi=mid
        mu=hi
        # Avoid a large numerator cancellation: h* = h - mu sigma err /(1+mu sigma²).
        hnew=h-err*(mu*sigma/(1+mu*sigma.square()))
        # When k<r the thin U does not span all row-rank coordinates. The
        # orthogonal complement is unconstrained and MUST retain H0. For the
        # square U case keep R1 arithmetic identical for the archived k>=r fit.
        Hnew=hnew@U.T if U.shape[1]==H0.shape[1] else H0+(hnew-h)@U.T
        out=torch.linalg.solve_triangular(L.T,Hnew.T/scale,upper=True).T.contiguous()
    move=float(((scale*(out-bb))@L).square().sum())
    if not math.isfinite(move):raise ValueError('nonfinite projection displacement')
    if method=='prox' and move>rad_move+1e-10*max(1.,rad_move):raise ValueError('min-distance optimality check failed')
    out=out.to(B0.dtype).contiguous()
    after=_raw_loss(A,out,sketch,scale)
    if not math.isfinite(after) or not torch.isfinite(out).all().item():raise ValueError('non-finite correction')
    if after>budget+tol or after>old+tol:raise ValueError('cast correction violated checked cap')
    # Measured actual map displacement with output rounded to B's dtype.
    move=float(((scale*(out.double()-bb))@L).square().sum())
    if not math.isfinite(move):raise ValueError('nonfinite cast displacement')
    return Projection(out,old,after,budget,True,move,rad_move,mu,method)


def budget_from_quant_noise(residual_sketch:Sketch):
    """Fixed preregistered calibration-only heuristic; not learned on validation/test."""
    validate_sketch(residual_sketch)
    q=float(residual_sketch.R.double().square().sum()/residual_sketch.denominator.double())
    return _positive_scalar(2*q+.005,'budget from quant noise')

"""Optional training kernels for contiguous [B,T,H,64] Q/K and dense CE."""
import torch
import triton
import triton.language as tl

@triton.jit
def _rot(X,C,S,Y,G,H:tl.constexpr,T:tl.constexpr,EPS:tl.constexpr,
         BACK:tl.constexpr,ROWS:tl.constexpr):
    row=tl.program_id(0)*ROWS+tl.arange(0,ROWS)
    col=tl.arange(0,32)
    ix=row[:,None]*64+col[None,:]*2
    x=tl.load(X+ix).to(tl.float32)
    y=tl.load(X+ix+1).to(tl.float32)
    rs=tl.rsqrt(tl.sum(x*x+y*y,1)/64.0+EPS)
    pos=((row//H)%T)[:,None]*32+col[None,:]
    c=tl.load(C+pos)
    s=tl.load(S+pos)
    if BACK:
        a=tl.load(G+ix).to(tl.float32)
        b=tl.load(G+ix+1).to(tl.float32)
        u=a*c+b*s
        v=b*c-a*s
        dot=tl.sum(x*u+y*v,1)*rs*rs/64.0
        ox=(u-x*dot[:,None])*rs[:,None]
        oy=(v-y*dot[:,None])*rs[:,None]
    else:
        ox=(x*c-y*s)*rs[:,None]
        oy=(x*s+y*c)*rs[:,None]
    tl.store(Y+ix,ox)
    tl.store(Y+ix+1,oy)

class Rotate(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,c,s,eps):
        b,t,h,w=x.shape
        assert w==64 and x.is_contiguous() and b*t*h%16==0
        assert c.is_contiguous() and s.is_contiguous() and c.shape==s.shape==(t,32)
        ctx.save_for_backward(x,c,s)
        ctx.eps=eps
        out=torch.empty_like(x)
        _rot[(b*t*h//16,)](x,c,s,out,x,h,t,eps,False,16)
        return out
    @staticmethod
    def backward(ctx,g):
        x,c,s=ctx.saved_tensors
        b,t,h,w=x.shape
        dx=torch.empty_like(x)
        _rot[(b*t*h//16,)](x,c,s,dx,g.contiguous(),h,t,ctx.eps,True,16)
        return dx,None,None,None

@triton.jit
def _cross(X,L,A,D,N:tl.constexpr,V:tl.constexpr,STRIDE:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)
    j=tl.arange(0,B)
    z=tl.load(X+i*STRIDE+j,mask=j<V,other=-float('inf')).to(tl.float32)
    label=tl.load(L+i)
    m=tl.max(z,0)
    e=tl.exp(z-m)
    total=tl.sum(e,0)
    correct=tl.sum(tl.where(j==label,z,0.0),0)
    tl.store(A+i,m-correct+tl.log(total))
    tl.store(D+i*STRIDE+j,(e/total-(j==label).to(tl.float32))/N,mask=j<STRIDE)

class DenseLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,y):
        n,v=x.shape
        assert x.is_contiguous() and y.is_contiguous() and y.numel()==n and v in (30003,30016)
        losses=torch.empty(n,device=x.device,dtype=torch.float32)
        grad=torch.empty_like(x)
        _cross[(n,)](x,y,losses,grad,n,30003,v,32768,num_warps=16)
        ctx.save_for_backward(grad)
        return losses.mean()
    @staticmethod
    def backward(ctx,scale):
        return ctx.saved_tensors[0]*scale,None

@triton.jit
def _norm(X,G,Y,EPS:tl.constexpr,BACK:tl.constexpr):
    i=tl.program_id(0)
    j=tl.arange(0,1024)
    off=i*768+j
    x=tl.load(X+off,mask=j<768,other=0.).to(tl.float32)
    r=tl.rsqrt(tl.sum(x*x,0)/768.+EPS)
    if BACK:
        g=tl.load(G+off,mask=j<768,other=0.).to(tl.float32)
        z=(g-x*tl.sum(x*g,0)*r*r/768.)*r
    else:
        z=x*r
    tl.store(Y+off,z,mask=j<768)

class Norm(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,eps):
        assert x.size(-1)==768 and x.is_contiguous()
        ctx.save_for_backward(x)
        ctx.eps=eps
        out=torch.empty_like(x,dtype=torch.bfloat16)
        _norm[(x.numel()//768,)](x,x,out,eps,False)
        return out
    @staticmethod
    def backward(ctx,g):
        x,=ctx.saved_tensors
        dx=torch.empty_like(x)
        _norm[(x.numel()//768,)](x,g.contiguous(),dx,ctx.eps,True)
        return dx,None

@triton.jit
def _relu(X,G,Y,BACK:tl.constexpr):
    off=tl.program_id(0)*1024+tl.arange(0,1024)
    x=tl.maximum(tl.load(X+off).to(tl.float32),0.)
    if BACK:
        x=2.*x*tl.load(G+off).to(tl.float32)
    else:
        x=x*x
    tl.store(Y+off,x)

class ReluSquare(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x):
        assert x.is_contiguous() and x.numel()%1024==0
        ctx.save_for_backward(x)
        y=torch.empty_like(x)
        _relu[(x.numel()//1024,)](x,x,y,False)
        return y
    @staticmethod
    def backward(ctx,g):
        x,=ctx.saved_tensors
        dx=torch.empty_like(x)
        _relu[(x.numel()//1024,)](x,g.contiguous(),dx,True)
        return dx

@triton.jit
def _mix(X,Base,A,B,Y,G,DX,DBASE,DA,DB,BACK:tl.constexpr):
    i=tl.program_id(0)
    offs=i*1024+tl.arange(0,1024)
    x=tl.load(X+offs)
    x0=tl.load(Base+offs)
    a=tl.load(A)
    b=tl.load(B)
    if BACK:
        grad=tl.load(G+offs)
        tl.store(DX+offs,grad*a)
        tl.store(DBASE+offs,grad*b)
        tl.store(DA+i,tl.sum(grad*x,0))
        tl.store(DB+i,tl.sum(grad*x0,0))
    else:
        tl.store(Y+offs,a*x+b*x0)

class Mix(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,x0,a,b):
        assert x.is_contiguous() and x0.is_contiguous() and x.numel()%1024==0
        ctx.save_for_backward(x,x0,a,b)
        out=torch.empty_like(x)
        _mix[(x.numel()//1024,)](x,x0,a,b,out,x,x,x,a,b,False,enable_fp_fusion=False)
        return out
    @staticmethod
    def backward(ctx,g):
        x,x0,a,b=ctx.saved_tensors
        dx=torch.empty_like(x)
        dx0=torch.empty_like(x)
        n=x.numel()//1024
        da=torch.empty(n,dtype=torch.float32,device=x.device)
        db=torch.empty_like(da)
        _mix[(n,)](x,x0,a,b,x,g.contiguous(),dx,dx0,da,db,True)
        return dx,dx0,da.sum(),db.sum()

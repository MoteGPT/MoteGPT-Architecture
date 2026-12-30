"""Experimental native NF4 CPU first-order tile autograd, no global patch."""
import torch
from torch import nn
import torch.nn.functional as F
from torch.autograd.function import once_differentiable
from types import SimpleNamespace
from nexus import nf4
def view(p,s,t,r,w):
    return SimpleNamespace(packed=p,scales=s,table=t,out_features=r,in_features=w)
def finite(t):return bool(torch.isfinite(t).all())
class _StreamNF4(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,p,s,t,r,w,tile):
        if x.device.type!='cpu' or x.dtype!=torch.float32 or torch.is_autocast_enabled('cpu') or torch.is_inference_mode_enabled():
            raise ValueError('CPU FP32 first-order training only')
        if x.ndim<1 or x.shape[-1]!=w or x.numel()==0 or not finite(x):raise ValueError('bad input')
        ctx.save_for_backward(p,s,t)
        ctx.geometry=(r,w,tile)
        lut=nf4.pair_lut(t);layer=view(p,s,t,r,w)
        y=x.new_empty((*x.shape[:-1],r))
        for lo in range(0,r,tile):
            hi=min(r,lo+tile)
            wt=nf4.dequantize_rows(layer,lo,hi,torch.float32,lut)
            y[...,lo:hi].copy_(F.linear(x,wt))
            del wt
        if not finite(y):raise ValueError('nonfinite output')
        return y
    @staticmethod
    @once_differentiable
    def backward(ctx,grad):
        if not ctx.needs_input_grad[0]:return (None,)*7
        p,s,t=ctx.saved_tensors;r,w,tile=ctx.geometry
        if grad.device.type!='cpu' or grad.dtype!=torch.float32 or torch.is_autocast_enabled('cpu') or not finite(grad):raise ValueError('bad grad/source mode')
        lut=nf4.pair_lut(t);layer=view(p,s,t,r,w)
        dx=grad.new_zeros((*grad.shape[:-1],w))
        for lo in range(0,r,tile):
            hi=min(r,lo+tile)
            wt=nf4.dequantize_rows(layer,lo,hi,torch.float32,lut)
            dx.add_(torch.matmul(grad[...,lo:hi],wt))
            del wt
        if not finite(dx):raise ValueError('nonfinite input VJP')
        return dx,None,None,None,None,None,None
class StreamNF4(nf4.NF4Linear):
    """Additive variant: native packs unchanged; no static rank compatibility."""
    def __init__(self,src,tile=128):
        if type(src) is not nf4.NF4Linear or type(tile)!=int or not 1<=tile<=512:raise ValueError('unsupported source/tile')
        if any(z.device.type!='cpu' or not z.is_contiguous() or z.requires_grad for z in (src.packed,src.scales,src.table)):
            raise ValueError('frozen CPU tensors required')
        if not torch.equal(src.table,torch.tensor(nf4.CODE,dtype=torch.float32)):raise ValueError('codebook changed')
        if src.bias is not None and (src.bias.device.type!='cpu' or src.bias.dtype!=torch.float32 or not finite(src.bias)):raise ValueError('invalid bias')
        super().__init__(src.out_features,src.in_features,src.packed,src.scales,src.bias)
        self.tile=tile;self._bound=self._stamp()
        self.train(src.training)
    def _stamp(self):
        return (self.out_features,self.in_features,tuple((id(z),z.data_ptr(),z._version,z.device,z.dtype,tuple(z.shape),z.stride()) for z in (self.packed,self.scales,self.table)))
    def _validate_bound(self):
        if (type(self.tile)!=int or not 1<=self.tile<=512 or
                type(self.out_features)!=int or type(self.in_features)!=int or
                self._stamp()!=self._bound):
            raise ValueError('frozen source or tile changed; rebind')
    def forward(self,x):
        self._validate_bound()
        # Inference remains the original native API; training/no_grad evaluation
        # uses streamed path unless explicitly under inference_mode.
        if torch.is_inference_mode_enabled():return super().forward(x)
        y=_StreamNF4.apply(x,self.packed,self.scales,self.table,self.out_features,self.in_features,self.tile)
        return y if self.bias is None else y+self.bias
def install_fixture_only(model,tile=7):
    """Only for isolated native generated Tiny fixture, not user assets."""
    from nexus.fixture import Tiny
    from nexus import peft
    if type(model) is not Tiny or getattr(model,'_nexus_rank_map',None) is not None:raise ValueError('native Tiny uniform fixture only')
    todo=[]
    for parent in model.modules():
        for name,child in parent.named_children():
            if type(child) is nf4.NF4Linear:todo.append((parent,name,child))
    if not todo:raise ValueError('no NF4 layers')
    for parent,name,child in todo:setattr(parent,name,StreamNF4(child,tile))
    return len(todo)
def full_lut(x,src):
    """Strong benchmark comparator: full matrix with same LUT decode."""
    return _StreamNF4.apply(x,src.packed,src.scales,src.table,src.out_features,src.in_features,src.out_features)

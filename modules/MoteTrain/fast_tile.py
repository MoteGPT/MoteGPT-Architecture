"""Experimental native NF4 tile decoder, CPU FP32, source pinned."""
import ctypes as C,hashlib
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable
from nexus import nf4
from stream_nf4 import StreamNF4,view,finite
PIN='9691268e502db834b43043a20a6c701c9c016b1a7c330b5b57681a6cb69179e1'
if hashlib.sha256(Path(nf4.__file__).read_bytes()).hexdigest()!=PIN:raise RuntimeError('native source hash mismatch')
class Decoder:
    def __init__(self,mode='auto'):
        if mode not in ('auto','scalar','avx2'):raise ValueError('bad mode')
        self.lib=C.CDLL(str(Path(__file__).with_name('decode.so').resolve()))
        self.lib.tile_has_avx2.argtypes=[];self.lib.tile_has_avx2.restype=C.c_int
        self.lib.tile_decode.argtypes=[C.c_void_p]*4+[C.c_size_t]*4+[C.c_int]
        self.lib.tile_decode.restype=C.c_int
        avx=bool(self.lib.tile_has_avx2())
        if mode=='avx2' and not avx:raise ValueError('AVX2 unavailable')
        self.mode=int(avx and mode!='scalar')
    @staticmethod
    def validate_source(layer):
        p,s,t=layer.packed,layer.scales,layer.table;r,w=layer.out_features,layer.in_features
        if type(r)!=int or type(w)!=int or not 1<=r<=262144 or not 1<=w<=65536:raise ValueError('geometry')
        if any(z.device.type!='cpu' or not z.is_contiguous() or z.requires_grad for z in (p,s,t)):raise ValueError('frozen CPU tensors required')
        nf4.validate(p,s,r,w)
        if t.dtype!=torch.float32 or not torch.equal(t,torch.tensor(nf4.CODE,dtype=torch.float32)):raise ValueError('canonical codebook required')
    def tile(self,layer,lo,hi,*,validated=False):
        if not validated:self.validate_source(layer)
        p,s,t=layer.packed,layer.scales,layer.table;r,w=layer.out_features,layer.in_features
        if (type(r)!=int or type(w)!=int or not 1<=r<=262144 or
                not 1<=w<=65536 or type(lo)!=int or type(hi)!=int or not 0<=lo<hi<=r):
            raise ValueError('tile geometry')
        # Bound actual pointer buffers, even inside autograd where source
        # validity/version was checked before forward and by saved_tensors.
        n=nf4.sizes(r,w)
        if (p.dtype!=torch.uint8 or p.shape!=(n*32,) or s.dtype!=torch.float32 or s.shape!=(n,) or t.dtype!=torch.float32 or t.shape!=(16,)
            or any(type(z) is not torch.Tensor or z.requires_grad or z.device.type!='cpu' or not z.is_contiguous() for z in (p,s,t))):raise ValueError('bad pointer buffer contract')
        out=torch.empty((hi-lo,w),dtype=torch.float32,device='cpu')
        rc=self.lib.tile_decode(p.data_ptr(),s.data_ptr(),t.data_ptr(),out.data_ptr(),r,w,lo,hi,self.mode)
        if rc:raise ValueError('C decode refusal '+str(rc))
        return out
class _CStream(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,p,s,t,r,w,tile,decoder):
        if x.device.type!='cpu' or x.dtype!=torch.float32 or torch.is_autocast_enabled('cpu') or torch.is_inference_mode_enabled():raise ValueError('CPU FP32 first-order only')
        if x.ndim<1 or x.shape[-1]!=w or x.numel()==0 or not finite(x):raise ValueError('bad input')
        ctx.save_for_backward(p,s,t);ctx.geometry=(r,w,tile);ctx.decoder=decoder
        layer=view(p,s,t,r,w);y=x.new_empty((*x.shape[:-1],r))
        for lo in range(0,r,tile):
            hi=min(r,lo+tile);wt=decoder.tile(layer,lo,hi,validated=True)
            y[...,lo:hi].copy_(F.linear(x,wt));del wt
        if not finite(y):raise ValueError('nonfinite output')
        return y
    @staticmethod
    @once_differentiable
    def backward(ctx,grad):
        if not ctx.needs_input_grad[0]:return (None,)*8
        p,s,t=ctx.saved_tensors;r,w,tile=ctx.geometry
        if grad.device.type!='cpu' or grad.dtype!=torch.float32 or torch.is_autocast_enabled('cpu') or not finite(grad):raise ValueError('bad grad/source mode')
        layer=view(p,s,t,r,w);dx=grad.new_zeros((*grad.shape[:-1],w));decoder=ctx.decoder
        for lo in range(0,r,tile):
            hi=min(r,lo+tile);wt=decoder.tile(layer,lo,hi,validated=True)
            dx.add_(torch.matmul(grad[...,lo:hi],wt));del wt
        if not finite(dx):raise ValueError('nonfinite input VJP')
        return dx,None,None,None,None,None,None,None
class CStream(StreamNF4):
    def __init__(self,src,tile=128,decoder=None):
        super().__init__(src,tile);self.decoder=decoder or Decoder();self.decoder.validate_source(self)
    def forward(self,x):
        self._validate_bound()
        if torch.is_inference_mode_enabled():return super().forward(x)
        y=_CStream.apply(x,self.packed,self.scales,self.table,self.out_features,self.in_features,self.tile,self.decoder)
        return y if self.bias is None else y+self.bias
def install_fixture_only_c(model,tile=7):
    from nexus.fixture import Tiny
    if type(model) is not Tiny or getattr(model,'_nexus_rank_map',None) is not None:raise ValueError('native Tiny uniform fixture only')
    todo=[]
    for parent in model.modules():
        for name,child in parent.named_children():
            if type(child) is nf4.NF4Linear:todo.append((parent,name,child))
    if not todo:raise ValueError('no NF4 layers')
    decoder=Decoder()
    for parent,name,child in todo:setattr(parent,name,CStream(child,tile,decoder))
    return len(todo)

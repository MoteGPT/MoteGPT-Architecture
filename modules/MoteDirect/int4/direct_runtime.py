"""Opt-in CPU inference only. Same validated packed artifact, no weight expansion on B1/T1."""
import ctypes as C
from pathlib import Path
import weakref
import torch
from full_qad import PackedLinear, PackedEmbedding, packed_model
from packed_cache import Session
from model_t1 import WIDTH

class DirectKernel:
    def __init__(self, path=None, mode='auto'):
        if mode not in ('auto','scalar','avx2'): raise ValueError('bad mode')
        self.lib=C.CDLL(str(Path(path or Path(__file__).with_name('direct.so')).resolve()))
        self.lib.direct_avx2.argtypes=[];self.lib.direct_avx2.restype=C.c_int
        self.lib.direct_gemv.argtypes=[C.c_void_p]*4+[C.c_size_t,C.c_size_t,C.c_int]
        self.lib.direct_gemv.restype=C.c_int
        avx=bool(self.lib.direct_avx2())
        if mode=='avx2' and not avx: raise RuntimeError('AVX2 unavailable')
        self.mode=int(avx and mode!='scalar')
        self.bound=weakref.WeakKeyDictionary()
    def bind(self,layer):
        if not isinstance(layer,PackedLinear) or layer.training:raise ValueError('expected eval packed layer')
        rows,width=layer.shape;c,s=layer.codes,layer.scales
        if any(type(t) is not torch.Tensor or t.is_inference() or t.requires_grad for t in (c,s)):
            raise ValueError('plain, frozen, versioned packed tensors required')
        if (type(rows)!=int or type(width)!=int or not 1<=rows<=262144 or not 1<=width<=65536 or width%16 or c.device.type!='cpu' or s.device.type!='cpu' or c.dtype!=torch.uint8 or s.dtype!=torch.float32 or c.shape!=(rows*width//2,) or s.shape!=(rows,width//16) or not c.is_contiguous() or not s.is_contiguous()):
            raise ValueError('invalid packed storage geometry')
        if torch.any((c&15)==15) or torch.any((c>>4)==15) or not torch.isfinite(s).all() or torch.any(s<=0) or torch.any(s>torch.finfo(torch.float32).max/8):raise ValueError('invalid packed codes/scales')
        self.bound[layer]=(weakref.ref(c),weakref.ref(s),c.data_ptr(),s.data_ptr(),c._version,s._version,rows,width)
    @torch.inference_mode()
    def gemv(self, x, layer):
        if not isinstance(layer,PackedLinear) or layer.training or type(x) is not torch.Tensor or x.requires_grad or torch.is_autocast_enabled('cpu'): raise ValueError('CPU FP32 eval-only, no gradients/autocast')
        rows,width=layer.shape
        if not (x.device.type=='cpu' and x.dtype==torch.float32 and x.ndim>=1 and x.shape[-1]==width and x.numel()==width):
            raise ValueError('expected CPU FP32 single vector')
        c,s=layer.codes,layer.scales
        if any(type(t) is not torch.Tensor or t.is_inference() or t.requires_grad for t in (c,s)):
            raise ValueError('plain, frozen, versioned packed tensors required')
        stamp=self.bound.get(layer)
        if stamp is None or stamp[0]() is not c or stamp[1]() is not s or stamp[2:]!=(c.data_ptr(),s.data_ptr(),c._version,s._version,rows,width):raise ValueError('unbound or changed packed storage')
        if (c.device.type!='cpu' or s.device.type!='cpu' or c.dtype!=torch.uint8 or s.dtype!=torch.float32
            or c.shape!=(rows*width//2,) or s.shape!=(rows,width//16) or not c.is_contiguous() or not s.is_contiguous()):
            raise ValueError('invalid packed storage geometry')
        # Packed codes/scales validated once by original read_artifact. No externally
        # supplied C pointers; this object owns trusted model and all local buffers.
        x=x.contiguous();y=torch.empty((*x.shape[:-1],rows),dtype=x.dtype,device=x.device)
        rc=self.lib.direct_gemv(c.data_ptr(),s.data_ptr(),x.data_ptr(),y.data_ptr(),rows,width,self.mode)
        if rc:raise ValueError(f'direct kernel refused ({rc})')
        return y

class DirectLinear(PackedLinear):
    def __init__(self, packed, kernel):
        super().__init__(packed);self.kernel=kernel
    @torch.inference_mode()
    def forward(self,x):
        if (self.training or type(x) is not torch.Tensor or x.requires_grad or torch.is_autocast_enabled('cpu') or
                x.device.type!='cpu' or x.dtype!=torch.float32 or x.ndim<1 or x.shape[-1]!=self.shape[1]):
            raise ValueError('CPU FP32 inference-only, no gradients/autocast')
        if x.numel()==self.shape[1]:return self.kernel.gemv(x,self)
        return super().forward(x)

@torch.inference_mode(False)
def load_direct(path, kernel):
    m,n=packed_model(path)
    for name,module in list(m.named_modules()):
        if isinstance(module,PackedLinear) and not isinstance(module,PackedEmbedding):
            p,_,leaf=name.rpartition('.')
            setattr(m.get_submodule(p) if p else m,leaf,DirectLinear((module.codes,module.scales,module.shape),kernel))
    m.eval().requires_grad_(False)
    for module in m.modules():
        if isinstance(module,PackedLinear): kernel.bind(module)
    return m,n

class DirectSession(Session):
    def __init__(self,m,kernel):
        super().__init__(m);self.kernel=kernel
    def _head_logits(self,h):
        if h.numel()==WIDTH:return self.kernel.gemv(h,self.m.embed)
        return super()._head_logits(h)

"""Opt-in runtime for exact pinned native NF4 group64. Inference-only CPU FP32."""
import ctypes as C
import hashlib,weakref
from pathlib import Path
import torch
from nexus import nf4
PIN='9691268e502db834b43043a20a6c701c9c016b1a7c330b5b57681a6cb69179e1'
if hashlib.sha256(Path(nf4.__file__).read_bytes()).hexdigest()!=PIN:raise RuntimeError('NF4 source mismatch; unreviewed runtime not allowed')
class DirectNF4:
    def __init__(self,model,*,mode='auto',tile_rows=128):
        if mode not in ('auto','scalar','avx2'):raise ValueError('bad mode')
        self.lib=C.CDLL(str(Path(__file__).with_name('nf4_direct.so').resolve()))
        self.lib.nf4_has_avx2.argtypes=[];self.lib.nf4_has_avx2.restype=C.c_int
        self.lib.nf4_direct_gemv.argtypes=[C.c_void_p]*5+[C.c_size_t,C.c_size_t,C.c_int]
        self.lib.nf4_direct_gemv.restype=C.c_int
        avx=bool(self.lib.nf4_has_avx2())
        if mode=='avx2' and not avx:raise ValueError('AVX2 unavailable')
        self.mode=int(avx and mode!='scalar')
        self.fallback=nf4.RequestRuntime(model,tile_rows=tile_rows,cache_bytes=0,expected_dtype=torch.float32)
        self.stamps=weakref.WeakKeyDictionary();self.direct_calls=0;self.fallback_calls=0
        for layer in self.fallback.layers:
            tensors=(layer.packed,layer.scales,layer.table)
            if any(type(t) is not torch.Tensor or t.is_inference() or t.requires_grad or t.device.type!='cpu' or not t.is_contiguous() for t in tensors):
                raise ValueError('plain, frozen, versioned CPU contiguous packed tensors required')
            r,w=layer.out_features,layer.in_features
            if type(r)!=int or type(w)!=int or not 1<=r<=262144 or not 1<=w<=65536:raise ValueError('bad shape')
            nf4.validate(layer.packed,layer.scales,r,w)
            if layer.table.dtype!=torch.float32 or not torch.equal(layer.table,torch.tensor(nf4.CODE,dtype=torch.float32)):raise ValueError('canonical NF4 table required')
            self.stamps[layer]=self.stamp(layer)
        # The zero-cache fallback only needs membership checks. Retaining its
        # original strong layer sets here would keep every packed buffer alive
        # after the caller disposes of a model but retains the request runtime.
        self.fallback.layers=weakref.WeakSet(self.fallback.layers)
        self.fallback.selected=weakref.WeakSet(self.fallback.selected)
    @staticmethod
    def stamp(layer):
        ts=(layer.packed,layer.scales,layer.table)
        return (layer.out_features,layer.in_features,tuple((id(t),t.data_ptr(),t._version,t.dtype,t.device,tuple(t.shape),t.stride()) for t in ts))
    def clear(self):self.fallback.clear()
    def linear(self,layer,x):
        if not torch.is_inference_mode_enabled() or layer.training or type(x) is not torch.Tensor or x.requires_grad or torch.is_autocast_enabled('cpu') or x.device.type!='cpu' or x.dtype!=torch.float32:
            raise ValueError('CPU FP32 inference-mode only')
        if layer not in self.stamps or any(type(t) is not torch.Tensor or t.is_inference() or t.requires_grad for t in (layer.packed,layer.scales,layer.table)) or self.stamp(layer)!=self.stamps[layer]:
            raise ValueError('unbound or changed NF4 storage')
        r,w=layer.out_features,layer.in_features
        if x.ndim<1 or x.shape[-1]!=w:raise ValueError('input width')
        if x.numel()!=w:
            self.fallback_calls+=1;return self.fallback.linear(layer,x)
        x=x.contiguous();y=x.new_empty((*x.shape[:-1],r));rc=self.lib.nf4_direct_gemv(layer.packed.data_ptr(),layer.scales.data_ptr(),layer.table.data_ptr(),x.data_ptr(),y.data_ptr(),r,w,self.mode)
        if rc:raise ValueError('NF4 direct refusal '+str(rc))
        self.direct_calls+=1;return y

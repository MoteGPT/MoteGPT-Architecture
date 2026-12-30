"""Native PyTorch blockwise NF4, packed two 4-bit values per uint8.
No dense frozen weight is retained in the module or its autograd saved state.
The codebook is the standard NormalFloat4 quantiles from QLoRA / bitsandbytes.
"""
import math
import re
from contextlib import contextmanager
from contextvars import ContextVar
import torch
from torch import nn
import torch.nn.functional as F

FORMAT="nexus-nf4-g64-v1"
BLOCK=64
_RUNTIME=ContextVar("nexus_nf4_request_runtime",default=None)
MIB=1024**2
CODE=(-1.0,-0.6961928009986877,-0.5250730514526367,-0.39491748809814453,
      -0.28444138169288635,-0.18477343022823334,-0.09105003625154495,0.0,
      0.07958029955625534,0.16093020141124725,0.24611230194568634,0.33791524171829224,
      0.44070982933044434,0.5626170039176941,0.7229568362236023,1.0)


def sizes(out_features,in_features):
    return math.ceil(out_features*in_features/BLOCK)


@torch.no_grad()
def quantize(weight):
    if weight.ndim!=2 or not torch.is_floating_point(weight) or not torch.isfinite(weight).all().item():
        raise ValueError("NF4 requires a finite dense matrix")
    flat=weight.detach().float().reshape(-1).cpu()
    groups=sizes(*weight.shape)
    flat=F.pad(flat,(0,groups*BLOCK-flat.numel())).reshape(groups,BLOCK)
    scales=flat.abs().amax(-1)
    normalized=flat/scales.clamp_min(torch.finfo(torch.float32).tiny)[:,None]
    table=torch.tensor(CODE,dtype=torch.float32)
    boundaries=(table[:-1]+table[1:])*.5
    # Bucket search is exact nearest codebook value, without [N,16] allocations.
    indices=torch.bucketize(normalized.contiguous(),boundaries,out_int32=True).to(torch.uint8).flatten()
    packed=(indices[0::2] | (indices[1::2]<<4)).contiguous()
    return packed,scales.contiguous()


def validate(packed,scales,out_features,in_features):
    n=sizes(out_features,in_features)
    if type(packed) is not torch.Tensor or packed.shape!=(n*BLOCK//2,) or packed.dtype!=torch.uint8:
        raise ValueError("Invalid NF4 codes")
    if type(scales) is not torch.Tensor or scales.shape!=(n,) or scales.dtype!=torch.float32:
        raise ValueError("Invalid NF4 block scales")
    if not torch.isfinite(scales).all().item() or not (scales>=0).all().item():
        raise ValueError("Non-finite or negative NF4 scales")


def dequantize(packed,scales,table,out_features,in_features,dtype):
    # Decode on the target device. Only this layer's matrix is transiently
    # materialized. Keep scale math FP32, then round to the compute dtype.
    pairs=torch.stack((torch.bitwise_and(packed,15),torch.bitwise_right_shift(packed,4)),dim=-1)
    values=table[pairs.reshape(-1).long()].reshape(-1,BLOCK)
    values=(values*scales[:,None]).flatten()[:out_features*in_features]
    return values.reshape(out_features,in_features).to(dtype).contiguous()


def compute_dtype(x):
    # Explicit AMP on either supported device should match the dense linear
    # compute dtype. Ordinary CPU inference remains FP32.
    return torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else x.dtype


class _FrozenNF4Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,packed,scales,table,out_features,in_features):
        dtype=compute_dtype(x)
        # The frozen matrix is NOT saved for backward; neither is x necessary.
        ctx.save_for_backward(packed,scales,table)
        ctx.geometry=(out_features,in_features)
        ctx.input_dtype=x.dtype
        ctx.compute_dtype=dtype
        with torch.autocast(x.device.type,enabled=False):
            weight=dequantize(packed,scales,table,out_features,in_features,dtype)
            return F.linear(x.to(dtype),weight)

    @staticmethod
    def backward(ctx,grad_output):
        if not ctx.needs_input_grad[0]:
            return (None,)*6
        packed,scales,table=ctx.saved_tensors
        out_features,in_features=ctx.geometry
        with torch.autocast(grad_output.device.type,enabled=False):
            weight=dequantize(packed,scales,table,out_features,in_features,ctx.compute_dtype)
            dx=torch.matmul(grad_output.to(ctx.compute_dtype),weight).to(ctx.input_dtype)
        return dx,None,None,None,None,None


class NF4Linear(nn.Module):
    def __init__(self,out_features,in_features,packed,scales,bias=None):
        super().__init__()
        validate(packed,scales,out_features,in_features)
        self.out_features=out_features
        self.in_features=in_features
        self.register_buffer("packed",packed)
        self.register_buffer("scales",scales)
        self.register_buffer("table",torch.tensor(CODE,dtype=torch.float32,device=packed.device),persistent=False)
        self.register_buffer("bias",bias.detach().clone() if bias is not None else None)

    @classmethod
    def from_linear(cls,layer,packed=None,scales=None):
        if not isinstance(layer,nn.Linear) or layer.weight.requires_grad:
            raise ValueError("NF4 replacement requires a frozen nn.Linear")
        if packed is None:
            packed,scales=quantize(layer.weight)
        return cls(layer.out_features,layer.in_features,packed,scales,
                   layer.bias.detach().cpu() if layer.bias is not None else None)

    def dense(self,dtype=torch.float32):
        return dequantize(self.packed,self.scales,self.table,self.out_features,self.in_features,dtype)

    def forward(self,x):
        if x.size(-1)!=self.in_features:
            raise ValueError("Bad NF4 linear input width")
        runtime=_RUNTIME.get()
        y=runtime.linear(self,x) if runtime is not None else _FrozenNF4Linear.apply(x,self.packed,self.scales,self.table,self.out_features,self.in_features)
        if self.bias is not None:
            y=y+self.bias.to(y.dtype)
        return y

    @property
    def packed_bytes(self):
        return self.packed.numel()+4*self.scales.numel()



def pair_lut(table):
    """Exact 2-nibble decode table; FP32 original NF4 codebook."""
    if table.dtype!=torch.float32 or table.shape!=(16,):
        raise ValueError("NF4 codebook must remain canonical FP32 geometry")
    index=torch.arange(256,device=table.device,dtype=torch.long)
    return torch.stack((table[index&15],table[index>>4]),1)


def dequantize_rows(layer,lo,hi,dtype,lut):
    """Decode only complete flattened g64 blocks intersecting output rows.

    Handles odd row width, partial final block, zero scales and arbitrary tile
    boundary. Exact NF4 values/scales before optional compute-dtype cast.
    """
    if not 0<=lo<hi<=layer.out_features or dtype not in (torch.float32,torch.bfloat16):
        raise ValueError("Invalid NF4 row tile")
    if layer.packed.dtype!=torch.uint8 or layer.scales.dtype!=torch.float32 or lut.dtype!=torch.float32 or lut.shape!=(256,2):
        raise ValueError("Invalid NF4 tiled storage/codebook dtype")
    first=lo*layer.in_features
    last=hi*layer.in_features
    g0=first//BLOCK
    g1=(last+BLOCK-1)//BLOCK
    packed=layer.packed[g0*(BLOCK//2):g1*(BLOCK//2)]
    # One int32 index per packed byte rather than int64 per decoded nibble.
    values=lut.index_select(0,packed.to(torch.int32)).reshape(g1-g0,BLOCK)
    values.mul_(layer.scales[g0:g1,None])
    return values.flatten()[first-g0*BLOCK:last-g0*BLOCK].reshape(hi-lo,layer.in_features).to(dtype).contiguous()


def tiled_workspace_bound(layer,tile_rows):
    """Conservative logical temporary dequant tensor bytes, not allocator peak.

    Includes block alignment, int32 byte indices, FP32 values/optional dtype
    cast, LUT construction. Excludes input/output and linear-kernel workspace.
    """
    aligned=min(tile_rows,layer.out_features)*layer.in_features+2*(BLOCK-1)
    return 16*aligned+8192


@contextmanager
def use_runtime(runtime):
    if runtime is not None and not torch.is_inference_mode_enabled():
        raise ValueError("NF4 request runtime is inference-mode only")
    token=_RUNTIME.set(runtime)
    try:
        yield
    finally:
        _RUNTIME.reset(token)


class RequestRuntime:
    """Optional exact-value NF4 tiled inference + bounded pinned dense subset.

    Weight-only cache is owned by a single request; no activations, text, KV
    or mutable LoRA weights. Static admission prioritizes the reused blocks
    3..10; no sequential-scan LRU thrash. Default runtime remains reference.
    """
    def __init__(self,model,*,tile_rows=128,cache_bytes=0,expected_dtype=torch.float32):
        if type(tile_rows) is not int or not 1<=tile_rows<=512 or type(cache_bytes) is not int or not 0<=cache_bytes<=256*MIB or expected_dtype not in (torch.float32,torch.bfloat16):
            raise ValueError("Unsupported NF4 runtime tile/cache budget")
        if not isinstance(model,nn.Module) or model.training:
            raise ValueError("NF4 runtime requires eval model")
        self.tile_rows=tile_rows
        self.cache_budget=cache_bytes
        self.cache={}
        self.selected=set()
        self.resident_bytes=0
        layers=[]
        elem=2 if expected_dtype==torch.bfloat16 else 4
        for name,layer in model.named_modules():
            if isinstance(layer,NF4Linear):
                if layer.training:raise ValueError("NF4 runtime cannot use training modules")
                match=re.search(r"(?:^|\.)blocks\.(\d+)(?:\.|$)",name)
                reuse=2 if match and 3<=int(match.group(1))<=10 else 1
                nbytes=layer.out_features*layer.in_features*elem
                layers.append((-reuse,-nbytes,name,layer,nbytes))
        if not layers:
            raise ValueError("NF4 runtime requires an attached packed backbone")
        self.layers={t[3] for t in layers}
        remaining=cache_bytes
        for _,_,_,layer,nbytes in sorted(layers,key=lambda t:t[:3]):
            if nbytes<=remaining:
                self.selected.add(layer);remaining-=nbytes

    @staticmethod
    def _signature(layer,dtype):
        fields=[]
        for t in (layer.packed,layer.scales,layer.table):
            try:version=t._version
            except RuntimeError:return None  # inference tensors lack mutation counters
            fields.append((id(t),t.data_ptr(),t.device,t.dtype,tuple(t.shape),version))
        return dtype,tuple(fields)

    def clear(self):
        self.cache.clear()
        self.resident_bytes=0

    def _discard(self,layer):
        previous=self.cache.pop(layer,None)
        if previous is not None:
            dense=previous[1]
            self.resident_bytes-=dense.numel()*dense.element_size()

    def _fill(self,layer,dtype,lut):
        dense=layer.table.new_empty((layer.out_features,layer.in_features),dtype=dtype)
        for lo in range(0,layer.out_features,self.tile_rows):
            hi=min(layer.out_features,lo+self.tile_rows)
            dense[lo:hi].copy_(dequantize_rows(layer,lo,hi,dtype,lut))
        return dense

    def linear(self,layer,x):
        if not torch.is_inference_mode_enabled() or layer.training:
            raise ValueError("NF4 tiled runtime is inference-only")
        if layer not in self.layers:
            raise ValueError("NF4 request runtime belongs to a different or reloaded model")
        if x.device!=layer.packed.device or layer.scales.device!=x.device or layer.table.device!=x.device:
            raise ValueError("NF4 runtime device mismatch")
        dtype=compute_dtype(x)
        if dtype not in (torch.float32,torch.bfloat16):
            raise ValueError("NF4 runtime requires FP32/BF16 compute")
        with torch.autocast(x.device.type,enabled=False):
            work=x.to(dtype)
            signature=self._signature(layer,dtype)
            item=self.cache.get(layer)
            if item is not None:
                if signature is not None and item[0]==signature:
                    return F.linear(work,item[1])
                self._discard(layer)
                # The local tuple is itself a strong reference. Release it
                # before allocating a replacement under the exact cache cap.
                del item
            lut=pair_lut(layer.table)
            nbytes=layer.out_features*layer.in_features*(2 if dtype==torch.bfloat16 else 4)
            if layer in self.selected and signature is not None and self.resident_bytes+nbytes<=self.cache_budget:
                dense=self._fill(layer,dtype,lut)
                self.cache[layer]=(signature,dense)
                self.resident_bytes+=dense.numel()*dense.element_size()
                return F.linear(work,dense)
            # Output tiles are disjoint. Materialization and linear workspace
            # never need the entire dense frozen matrix simultaneously.
            out=work.new_empty((*work.shape[:-1],layer.out_features))
            for lo in range(0,layer.out_features,self.tile_rows):
                hi=min(layer.out_features,lo+self.tile_rows)
                weight=dequantize_rows(layer,lo,hi,dtype,lut)
                out[...,lo:hi].copy_(F.linear(work,weight))
                del weight
            return out

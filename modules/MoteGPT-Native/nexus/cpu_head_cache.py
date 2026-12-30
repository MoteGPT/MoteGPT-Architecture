"""Process-private frozen features for the native CPU/reference trainer, never a disk cache."""
from collections import OrderedDict
from contextlib import contextmanager
import hashlib
import os
import platform
import struct
import threading
import weakref
import torch

PROFILE = "cpu-frozen-head-singleton-v1"
MIB = 1024**2
MAX_MIB = 256
MAX_ROWS = 65536
MAX_ENTRIES = 4096

def _row_stamp(row):
    ids, start = row
    if (type(ids) is not list or type(start) is not int or not 1 <= start < len(ids) <= 8193 or
            any(type(x) is not int or not 0 <= x < 30003 for x in ids)):
        raise ValueError("Invalid cache admission row")
    return hashlib.sha256(struct.pack(f"<{len(ids)+1}H", start, *ids)).digest()

def _runtime():
    if (torch.is_inference_mode_enabled() or torch.is_autocast_enabled("cpu") or
            torch.get_default_dtype() != torch.float32 or torch.get_float32_matmul_precision() != "highest" or
            torch.get_num_threads() != 1):
        raise ValueError("Cache requires single-thread eager FP32 CPU, highest precision, no autocast")
    return dict(torch=str(torch.__version__),cpu=torch.backends.cpu.get_cpu_capability(),
                machine=platform.machine(),interop=torch.get_num_interop_threads(),intraop=1,
                mkldnn=torch.backends.mkldnn.enabled,deterministic=torch.are_deterministic_algorithms_enabled(),
                denormals=bool((torch.tensor(2.**-126, device="cpu")*.5).item()))

def _source(base):
    from . import base as frozen
    from . import peft, tied_w8
    # The pinned production loader is the only public route; tests use its exact reviewed Tiny analogue.
    if type(base) is not frozen.MoteGPT:
        from .fixture import Tiny
        if type(base) is not Tiny: raise ValueError("Unknown frozen encoder")
    elif getattr(base,"_nexus_verified_source",None)!=frozen.BASE_ID:
        raise ValueError("Cache requires verified dense Pilot20 source")
    if type(base).forward is not frozen.MoteGPT.forward or type(base)._experts is not frozen.MoteGPT._experts:
        raise ValueError("Unknown encoder equations")
    tied_w8.require_original(base)
    if base.extended is not None or base.fp8 or peft.metadata(base)[0]["mode"]!="head":
        raise ValueError("Cache is for original dense head-only training")
    # Guard state that affects reference forward but is not in state_dict, including RoPE buffers.
    # Hash raw bytes to detect even unversioned .data writes. No allocation proportional to model size.
    modules = []
    digest = hashlib.sha256()
    pool = torch.nn.modules.module
    if any(getattr(pool,k,None) for k in ("_global_forward_hooks","_global_forward_pre_hooks")):
        raise ValueError("Global hooks not supported with frozen cache")
    for name,m in base.named_modules():
        if m.training or m._forward_hooks or m._forward_pre_hooks or "forward" in vars(m) or getattr(m,"_compiled_call_impl",None) is not None:
            raise ValueError("Cache requires unmodified eval-only backbone")
        scalars=tuple(sorted((k,v) for k,v in vars(m).items() if type(v) in (str,int,bool,float) and k!="last_passes"))
        cfg=getattr(m,"cfg",None)
        config=tuple(sorted(vars(cfg).items())) if cfg is not None else ()
        modules.append((name,id(m),scalars,config))
    leaves=[]
    for name,t in (*base.named_parameters(),*base.named_buffers()):
        if t.requires_grad or t.is_inference() or t.device.type!="cpu" or t.dtype!=torch.float32 or not t.is_contiguous():
            raise ValueError("Cache requires contiguous frozen CPU FP32 parameters and buffers")
        leaves.append((name,id(t),t.data_ptr(),t._version,tuple(t.shape)))
        digest.update(memoryview(t.detach().reshape(-1).numpy()).cast("B"))
    return (tuple(modules),tuple(leaves),digest.hexdigest())

class CPUHeadCache:
    def __init__(self, base, execution, source, limit):
        if type(limit) is not int or not 0 < limit <= MAX_MIB*MIB:
            raise ValueError("Invalid cache payload limit")
        if type(source) not in (tuple,list) or not 0<len(source)<=MAX_ROWS:
            raise ValueError("Invalid cache train-row inventory")
        # Execution owns this cache; weak ownership avoids an execution/cache cycle
        # and a stale retained cache cannot keep an entire backbone alive.
        self._base_ref,self._execution_ref=weakref.ref(base),weakref.ref(execution)
        self._thread=threading.get_ident()
        self._closed=False
        self._pid=os.getpid()
        self._limit=limit
        self._runtime=_runtime()
        self._stamp=_source(base)
        self._geometry=execution.geometry()
        self._profile(base,execution,"cpu")
        self._rows={id(r):(r,_row_stamp(r)) for r in source}
        self._entries=OrderedDict()
        self._active=False
        self.bytes=self.hits=self.misses=self.bypassed=self.evicted=0

    @property
    def limit(self):return self._limit

    def receipt(self):
        return dict(profile=PROFILE,payload_bytes=self.limit,entry_cap=MAX_ENTRIES,
                    source_tensor_sha256=self._stamp[2],runtime=dict(self._runtime),
                    admission="verified-train-row-object+contents",backbone="reference",microbatch=1,
                    passes=2,persistence="none",integrity="full-source-hash-per-logical-step")

    def stats(self):
        return dict(hits=self.hits,misses=self.misses,bypassed=self.bypassed,evicted=self.evicted,
                    entries=len(self._entries),payload_bytes=self.bytes,limit=self.limit)

    def close(self):
        """Release all owned payload and admitted row references; idempotent."""
        if self._closed:return
        if self._active:raise ValueError("Cannot close cache during a training step")
        self._entries.clear()
        self._rows.clear()
        self.bytes=0
        self._closed=True

    def _profile(self,base,execution,device):
        if self._closed or self._base_ref() is None or self._execution_ref() is None:
            raise ValueError("Frozen cache closed or its owner was released")
        if (base is not self._base_ref() or execution is not self._execution_ref() or device!="cpu" or
                execution.head_precision!="fp32" or execution.backbone_mode!="reference" or
                execution.peft_train or execution.microbatch!=1 or execution.geometry()!=self._geometry):
            raise ValueError("Cache execution/base identity changed; require frozen singleton CPU reference FP32")

    @contextmanager
    def step(self,base,execution,device):
        self._profile(base,execution,device)
        if os.getpid()!=self._pid or threading.get_ident()!=self._thread or self._active or _runtime()!=self._runtime:
            raise ValueError("Cache thread/runtime identity changed")
        if _source(base)!=self._stamp:raise ValueError("Frozen backbone changed since cache admission")
        self._active=True
        try:yield
        finally:self._active=False

    def _key(self,row):
        if not self._active or threading.get_ident()!=self._thread:raise ValueError("Cache outside training step")
        key=id(row)
        binding=self._rows.get(key)
        if binding is None:return None
        if binding[0] is not row or _row_stamp(row)!=binding[1]:raise ValueError("Admitted training row changed")
        return key

    def get(self,row):
        key=self._key(row)
        if key is None:self.bypassed+=1;return None
        value=self._entries.get(key)
        if value is None:self.misses+=1;return None
        self._entries.move_to_end(key);self.hits+=1
        # The consumer never sees writable cache-owned storage.
        return value.clone()

    def put(self,row,hidden):
        key=self._key(row)
        if key is None:return
        if (hidden.device.type!="cpu" or hidden.dtype!=torch.float32 or hidden.requires_grad or
                tuple(hidden.shape)!=(len(row[0])-1,self._base_ref().base.cfg.d_model)):
            raise ValueError("Cache returned incompatible projected feature geometry")
        n=hidden.numel()*hidden.element_size()
        if n>self.limit or key in self._entries:return
        while self.bytes+n>self.limit or len(self._entries)>=MAX_ENTRIES:
            _,old=self._entries.popitem(last=False);self.bytes-=old.numel()*old.element_size();self.evicted+=1
        self._entries[key]=hidden.detach().clone(memory_format=torch.contiguous_format)
        self.bytes+=n

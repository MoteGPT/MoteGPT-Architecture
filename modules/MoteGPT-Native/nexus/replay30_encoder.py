"""Research only: exact CPU flat grouped checkpoint replay.

Same reviewed frozen encoder equations, layer order, recurrent gates, grouped
attention and MoE. Changes ONLY checkpoint boundaries; no production CLI, GPU
claim or shared workspace mutation.
"""
import hashlib
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

PROFILES=("layer-reference","flat-groups-v1")
N28_SOURCE_PINS={
    "nexus/encoder.py":"c4d95f9f20a53d02d2bdf37cef7183b0f941a289cd09ddfddefa6c6dd3b7448a",
    "nexus/base.py":"0886e5da32a87988d7ca5f1e7fcb70a7180f928adfcdc0972b8b97c3d4ea62b1",
    "nexus/peft.py":"7b23b395c40131706124362bbd55154f05958f6ec025fb9b663f6665b50b4f14",
    "nexus/nf4.py":"9691268e502db834b43043a20a6c701c9c016b1a7c330b5b57681a6cb69179e1",
    "nexus/tied_w8.py":"3ab09eaee8692c1cc4c2b49e91a7af1cd2b4e70d7b64f675a589aa7dcd99f13f",
    "nexus/rank_profile.py":"4d0c87fd37111699d143fdbf1aad35f861f1deb621cac4ab66b7afba5ddcbd17",
    "v2/architecture.py":"3c5a793fb427a50169361402906a11b3bea378ced727dbba21d78dd4226b1597",
    "model.py":"cc7e85067a8101a28d683b9f9c6f629aa6d4418b695b11b05fa9b855d86553cb",
    "kernels100.py":"68f84410c98ce4723d0ecf940b5c1317e5dce0ce846df25dfa967cb72048ec34",
}

class ReplayMutationError(RuntimeError):
    """No checkpoint replay of changed parameters, buffers, flags or math mode."""


def verify_source(root):
    root=Path(root).absolute()
    for rel,expected in N28_SOURCE_PINS.items():
        p=root/rel
        if p.resolve()!=p or hashlib.sha256(p.read_bytes()).hexdigest()!=expected:
            raise ValueError("Replay experiment requires exact reviewed N28 encoder source and kernels")


def _stamp(t):
    try:v=t._version
    except RuntimeError as exc:raise ValueError("Replay needs tracked tensor versions") from exc
    return (id(t),t.data_ptr(),v,t.device,t.dtype,tuple(t.shape),tuple(t.stride()),t.requires_grad)


def _ftz_signature():
    # Torch exposes set_flush_denormal, not a portable getter. Observe both
    # subnormal input and output arithmetic as integer bit patterns without
    # modifying any hardware/backend setting or consuming RNG.
    with torch.autocast("cpu",enabled=False):
        sub=torch.tensor([0x00400000],dtype=torch.int32,device="cpu").view(torch.float32)
        normal=torch.tensor([0x00800000],dtype=torch.int32,device="cpu").view(torch.float32)
        return (int((sub*1.).view(torch.int32).item()),int((normal*.5).view(torch.int32).item()))


def _check_no_hooks(model):
    # Arbitrary hooks may contain mutable state, RNG or external effects; a
    # different replay schedule must not run them a different number of times.
    from torch.nn.modules import module as module_impl
    global_names=("_global_forward_pre_hooks","_global_forward_hooks","_global_backward_hooks","_global_backward_pre_hooks")
    if any(getattr(module_impl,n,{}) for n in global_names):
        raise ReplayMutationError("Replay experimental profile disallows global model hooks")
    for module in model.modules():
        if any(getattr(module,n,{}) for n in ("_forward_pre_hooks","_forward_hooks","_backward_pre_hooks","_backward_hooks")):
            raise ReplayMutationError("Replay experimental profile disallows local model hooks")
    for t in model.parameters():
        if getattr(t,"_backward_hooks",None) or getattr(t,"_post_accumulate_grad_hooks",None):
            raise ReplayMutationError("Replay experimental profile disallows parameter hooks")


class ReplayGuard:
    """Fail closed on mid-graph source/adapter/context changes.

    Module flags include active LoRA dropout (child train mode while model
    eval), rates/scales, and teacher/runtime context. No tensor clone/storage
    alias is introduced. This is a trusted process guard, not security against
    arbitrary concurrent malicious local tensor writes.
    """
    def __init__(self,model):
        self.model=model;self.initial=self._signature();self.amp=self._amp_signature()
    @staticmethod
    def _amp_signature():
        return (torch.is_autocast_enabled("cpu"),torch.get_autocast_dtype("cpu") if torch.is_autocast_enabled("cpu") else None,torch.is_autocast_cache_enabled())
    def _signature(self):
        from nexus import peft,nf4
        m=self.model;_check_no_hooks(m)
        tensors=tuple((kind,name,_stamp(t)) for kind,named in (("parameter",m.named_parameters()),("buffer",m.named_buffers())) for name,t in named)
        modes=tuple((name,id(module),type(module),module.training,
                     (module.p,module.inplace) if isinstance(module,torch.nn.Dropout) else None,
                     module.scale if isinstance(module,peft.LoRALinear) else None)
                    for name,module in m.named_modules())
        cfg=tuple(sorted(vars(m.base.cfg).items()))
        geometry=(m.base._eps,tuple((block._eps,block.attn.n_head,block.attn.n_kv_head,block.attn.head_dim,
                      block.attn.cfg.eps,block.attn.cfg.d_model,getattr(block.attn,"fast_train",False)) for block in m.base.blocks),
                  tuple((name,getattr(module,"in_features",None),getattr(module,"out_features",None),
                         getattr(module,"num_embeddings",None),getattr(module,"embedding_dim",None))
                         for name,module in m.named_modules()))
        switches=(m.window,m.memory,m.moe,m.fp8,id(m.extended),getattr(m,"_nexus_peft",None),
                  getattr(m,"_nexus_quant_id",None),peft._TEACHER.get(),id(nf4._RUNTIME.get()),
                  torch.get_float32_matmul_precision(),torch.get_num_threads(),torch.get_num_interop_threads(),
                  torch.backends.mkldnn.enabled,torch.are_deterministic_algorithms_enabled(),torch.get_default_dtype(),str(torch.get_default_device()),
                  torch.backends.cuda.flash_sdp_enabled(),torch.backends.cuda.mem_efficient_sdp_enabled(),
                  torch.backends.cuda.math_sdp_enabled(),torch.backends.cuda.cudnn_sdp_enabled(),
                  torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed(),_ftz_signature())
        return tensors,modes,cfg,geometry,switches
    def verify(self,*,check_amp=True):
        if self._signature()!=self.initial or (check_amp and self._amp_signature()!=self.amp):raise ReplayMutationError("Frozen backbone, LoRA/NF4, dropout or CPU replay context changed")


class ReplayStats:
    """Structural observations, not allocator usage or throughput.

    Store only metadata (no tensor objects). Top-level boundary refs represent
    checkpoint inputs held in the original autograd graph, uniquely counted by
    underlying storage pointer. Nested checkpointing is deliberately not callable in this candidate.
    """
    def __init__(self):
        self.stack=[];self.top=[];self.initial_layers=[];self.replay_layers=[]
        self.recompute_contexts=0;self.max_outer_replay_layers=0;self.rng_after_forward=None;self.context_cleanup_anomalies=0
    @property
    def in_replay(self):return any(which=="recompute" for _,_,which in self.stack)
    def checkpoint_entered(self,kind,indices,x,root):
        if not self.stack:
            assert not self.in_replay
            self.top.append({"kind":kind,"indices":tuple(indices),"input":self.tensor_meta(x),"root":self.tensor_meta(root)})
        else:raise ReplayMutationError("Nested checkpoint entry is not admitted")
    @staticmethod
    def tensor_meta(x):
        return {"shape":tuple(x.shape),"dtype":str(x.dtype),"device":str(x.device),
                "ptr":x.untyped_storage().data_ptr(),"storage_bytes":x.untyped_storage().nbytes(),"numel_bytes":x.numel()*x.element_size()}
    def contexts(self,kind,indices):
        # A non-reentrant frame can replay in more than one graph task. Use
        # reusable contexts, not a single-entry generator contextmanager.
        owner=self
        class Phase:
            def __init__(self,which):self.which=which;self.entries=[]
            def __enter__(self):
                token=object();self.entries.append(token);owner.stack.append((token,kind,self.which))
                if self.which=="recompute":
                    owner.recompute_contexts+=1
                    owner.max_outer_replay_layers=max(owner.max_outer_replay_layers,len(indices))
                return self
            def __exit__(self,*_):
                # PyTorch exception/finalizer order may differ from semantic
                # nesting. Never throw IN a context exit and obscure the real
                # error; token-specific cleanup plus an observation.
                if not self.entries:owner.context_cleanup_anomalies+=1;return False
                token=self.entries.pop()
                for i in range(len(owner.stack)-1,-1,-1):
                    if owner.stack[i][0] is token:
                        if i!=len(owner.stack)-1:owner.context_cleanup_anomalies+=1
                        del owner.stack[i];break
                else:owner.context_cleanup_anomalies+=1
                return False
        return Phase("forward"),Phase("recompute")
    def layer(self,i):
        (self.replay_layers if self.in_replay else self.initial_layers).append(i)
    def report(self):
        uniq={}
        for call in self.top:
            for tag in ("input","root"):
                t=call[tag];key=(t["device"],t["ptr"])
                if key in uniq:assert uniq[key]==t["storage_bytes"]
                uniq[key]=t["storage_bytes"]
        return {"top_level_checkpoints":len(self.top),"top_level_input_refs":2*len(self.top),
                "unique_top_level_boundary_storages":len(uniq),"unique_boundary_storage_bytes":sum(uniq.values()),
                "boundary_input_shapes":[list(c["input"]["shape"]) for c in self.top],
                "boundary_input_dtypes":[c["input"]["dtype"] for c in self.top],
                "top_level_segment_lengths":[len(c["indices"]) for c in self.top],
                "initial_physical_layer_entries":len(self.initial_layers),"replay_physical_layer_entries":len(self.replay_layers),
                "recompute_contexts":self.recompute_contexts,
                "max_outer_replay_segment_layers":self.max_outer_replay_layers,"context_cleanup_anomalies":self.context_cleanup_anomalies,
                "note":"Layer entries (not completed FLOPs), boundary storages only. Inputs may also be retained by other ops; not total peak RAM/VRAM."}


def _segments(band,span):
    return [tuple(band[i:i+span]) for i in range(0,len(band),span)]


def boundary_plan(passes,profile,span,B,T,D,element_bytes):
    """Analytical checkpoint boundary starts, shared root counted only once."""
    if type(passes) is not int or not 1<=passes<=4 or profile not in PROFILES:
        raise ValueError("Invalid replay geometry")
    if type(span) is not int or (profile=="layer-reference" and span!=1) or (profile!="layer-reference" and not 2<=span<=11):
        raise ValueError("Invalid replay span")
    if any(type(x) is not int or x<1 for x in (B,T,D,element_bytes)):raise ValueError("Invalid boundary geometry")
    bands=[tuple(range(11)),*(tuple(range(3,11)) for _ in range(passes-1)),tuple(range(11,14))]
    segments=[c for band in bands for c in _segments(band,span)]
    return dict(B=B,T=T,D=D,element_bytes=element_bytes,passes=passes,physical_calls=sum(map(len,bands)),
                top_level_checkpoints=len(segments),top_level_input_refs=2*len(segments),
                unique_boundary_storages_assuming_distinct_outputs=len(segments),
                boundary_storage_bytes_assuming_distinct_outputs=len(segments)*B*T*D*element_bytes,
                note="Each checkpoint takes x and shared root x0; first x is root, every later boundary assumed distinct. Excludes gate/expert/output/other saved activations and replay workspace.")


def forward_replay(model,ids,passes=2,*,checkpoint_layers=False,use_grouped=True,profile="flat-groups-v1",span=4,poll=None,stats=None):
    """Mirror reviewed encoder.forward with only checkpoint schedule replaced.

    CPU research, eval backbone (LoRA child dropout may be active), first-order
    training. head-only no-grad bypasses checkpoint schedule. Caller handles
    StepCancelled and ReplayMutationError before optimizer, restores RNG/grads.
    """
    from nexus import encoder,base,tied_w8,peft,nf4
    from model import rms_norm
    verify_source(base.ROOT)
    boundary_plan(passes,profile,span,max(1,ids.size(0)) if ids.ndim else 1,ids.size(1) if ids.ndim==2 else 1,1,1)
    if str(torch.__version__)!="2.11.0+cpu" or ids.device.type!="cpu" or torch.get_float32_matmul_precision()!="highest":
        raise ValueError("Replay lab supports tested PyTorch 2.11.0+cpu highest accumulation only")
    if torch.is_autocast_enabled("cpu") and torch.get_autocast_dtype("cpu")!=torch.bfloat16:
        raise ValueError("Replay lab admits only FP32 or explicit CPU BF16 autocast analog")
    if poll is not None and not callable(poll):raise ValueError("poll must be callable")
    if stats is not None and type(stats) is not ReplayStats:raise ValueError("Invalid replay stats")
    stats=ReplayStats() if stats is None else stats
    if stats.top or stats.stack or stats.initial_layers or stats.replay_layers:raise ValueError("Replay stats are per invocation")
    tied_w8.require_original(model)
    if torch.is_grad_enabled() or checkpoint_layers:peft.require_training_source(model)
    peft.require_complete(model);peft.require_rank_profile(model)
    if model.training or model.fp8 or model.extended is not None or len(model.base.blocks)!=14:
        raise ValueError("Unsupported frozen grouped encoder")
    if ids.ndim!=2 or ids.dtype!=torch.long or ids.size(0)<1 or not 1<=ids.size(1)<=2048:raise ValueError("Unsupported prefix geometry")
    if any(t.device.type!="cpu" or (t.is_floating_point() and t.dtype!=torch.float32)
           or t.is_complex() or t.is_meta for t in (*model.parameters(),*model.buffers())):
        raise ValueError("Replay admits CPU FP32 source and original integer NF4 buffers only")
    if torch.is_autocast_enabled("cpu") and use_grouped and model.window and ids.size(1)>model.window:
        # Original N28 CPU CausalBias lower-right dispatcher checks mixed
        # Q/K FP32 and V BF16 before autocast. Never enter a checkpoint for a
        # known unsupported baseline path; this is not a GPU statement.
        raise ValueError("N28 CPU BF16 grouped lower-right baseline unsupported")
    if checkpoint_layers:
        peft.validate_adapter_leaves(model)
        if not any(t.requires_grad for t in model.parameters()):
            raise ValueError("Replay requires active independent LoRA/QLoRA factors; head-only uses no checkpoint")
    if checkpoint_layers and (not torch.is_grad_enabled() or peft._TEACHER.get() or nf4._RUNTIME.get() is not None):
        raise ValueError("Training replay cannot use frozen teacher or inference runtime")
    guard=ReplayGuard(model) if checkpoint_layers else None
    b=model.base;T=ids.size(1)
    if poll is not None:poll()
    z=b.embed(ids)
    x0=rms_norm(z+F.pad(z[:,:-1],(0,0,1,0))*b.smear,b._eps)
    if model.memory:
        h=ids
        key=h*1000003+F.pad(h[:,:-1],(1,0))*9176+F.pad(h,(2,0))[:,:T]
        x0=x0+model.read(model.mem(key%model.mem.num_embeddings))
    c,s=b.cos[:T],b.sin[:T]
    def actual(i,x,root):
        stats.layer(i)
        if poll is not None:poll()
        if guard is not None:guard.verify()
        block=b.blocks[i];win=model.window if i%4!=3 and i!=13 else 0
        if not use_grouped and not (win and T>win):return block(x,root,c,s)
        x=x*block.lam_resid+root*block.lam_x0
        if use_grouped:y=encoder.attention(block.attn,rms_norm(x,b._eps),c,s,win)
        else:
            from architecture import local_attention
            y=local_attention(block.attn,rms_norm(x,b._eps),c,s,win)
        x=x+y
        return x+block.mlp(rms_norm(x,b._eps))
    def check_fn(kind,indices,body,x,root):
        stats.checkpoint_entered(kind,indices,x,root)
        return checkpoint(body,x,root,use_reentrant=False,preserve_rng_state=True,
                          context_fn=lambda:stats.contexts(kind,indices))
    def one_checkpoint(i,x,root):
        # i is function-local immutable value; no late closure binding.
        return check_fn("layer",(i,),lambda z,xx:actual(i,z,xx),x,root)
    def band(indices,x):
        if not checkpoint_layers:
            for i in indices:x=actual(i,x,x0)
            return x
        if profile=="layer-reference":
            for i in indices:x=one_checkpoint(i,x,x0)
            return x
        for g in _segments(tuple(indices),span):
            # Bind immutable segment per checkpoint. Do not capture mutable loop
            # variable without a default argument.
            def body(z,root,segment=g):
                for i in segment:z=actual(i,z,root)
                return z
            x=check_fn("flat",g,body,x,x0)
        return x
    x=band(range(11),x0)
    for _ in range(1,passes):
        if poll is not None:poll()
        gate=.25*torch.tanh(model.gate(rms_norm(x,b._eps)))
        before=x
        x=band(range(3,11),x)
        x=before+(x-before)*gate
    if poll is not None:poll()
    x=encoder.dense_experts(model,x) if use_grouped else model._experts(x,None)[0]
    x=band(range(11,14),x)
    if poll is not None:poll()
    if guard is not None:guard.verify()
    out=rms_norm(x,b._eps)
    if guard is not None and out.requires_grad:
        # Catch between-forward-and-backward mutations at this graph boundary,
        # BEFORE entering checkpoint replay frames. Caller may legitimately
        # have closed its AMP context; internal checkpoint reentry still checks.
        def pre_backward(grad):
            guard.verify(check_amp=False)
            return grad
        out.register_hook(pre_backward)
    return out,None

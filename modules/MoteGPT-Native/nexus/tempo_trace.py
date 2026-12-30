"""TempoTrace v1: bounded multiscale state of causally observed hidden events.

A separate side residual on the generation branch. The original associative
pointer, its gate and its teacher objectives do not consume TempoTrace output.
There is no oracle read address, answer, elapsed wall time, or token label.
"""
from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F
from nexus.head import DecodeMemory
from nexus.inference import RequestGuard

PROFILE="tempo-trace-contrast-v1"

@dataclass(frozen=True)
class TempoConfig:
    width:int=768
    rank:int=32
    half_lives:tuple=(4,32,256,2048)
    block:int=64
    def __post_init__(self):
        if (type(self.width) is not int or not 1<=self.width<=4096 or
            type(self.rank) is not int or not 1<=self.rank<=min(256,self.width) or
            type(self.block) is not int or not 1<=self.block<=256 or
            type(self.half_lives) is not tuple or not 2<=len(self.half_lives)<=8 or
            any(type(x) is not int or not 1<=x<=16384 for x in self.half_lives) or
            tuple(sorted(set(self.half_lives)))!=self.half_lives):
            raise ValueError("Invalid TempoTrace geometry")

class TempoTrace(nn.Module):
    """Four time scales by default; last coordinate is unnormalized mass.

    h[t] may encode only input through t. A write is inclusive of h[t] and
    predicts the *next* token. Masks skip the entire transition (no aging).
    Life is measured in accepted writes, not prompt positions.
    """
    def __init__(self,cfg=TempoConfig()):
        super().__init__();self.cfg=cfg
        w,r,b=cfg.width,cfg.rank,len(cfg.half_lives)
        self.value=nn.Linear(w,r,bias=False,device="cpu",dtype=torch.float32)
        self.rate=nn.Linear(w,b,bias=False,device="cpu",dtype=torch.float32)
        self.contrast=nn.Linear(w,b-1,bias=False,device="cpu",dtype=torch.float32)
        self.output=nn.Linear(r,w,bias=False,device="cpu",dtype=torch.float32)
        # Integer bit patterns survive module-wide bf16/float round trips.
        # Viewing as FP32 is allocation-free. These constants are derived
        # exclusively from the declared half-lives (not trainable weights).
        self.register_buffer("_decay_bits",self._bits(cfg),persistent=False)
        nn.init.zeros_(self.rate.weight)
        nn.init.zeros_(self.contrast.weight)
        nn.init.zeros_(self.output.weight)

    @staticmethod
    def _bits(cfg):
        return torch.tensor([-math.log(2)/t for t in cfg.half_lives],dtype=torch.float32,device="cpu").view(torch.int32)
    @property
    def log_decay(self):
        return self._decay_bits.view(torch.float32)
    def validate_constants(self):
        w,r,b=self.cfg.width,self.cfg.rank,len(self.cfg.half_lives)
        shapes={"value.weight":(r,w),"rate.weight":(b,w),"contrast.weight":(b-1,w),"output.weight":(w,r)}
        if (self._decay_bits.dtype!=torch.int32 or not torch.equal(self._decay_bits.detach().cpu(),self._bits(self.cfg)) or
            {k:tuple(v.shape) for k,v in self.named_parameters()}!=shapes):
            raise ValueError("TempoTrace declared geometry/decay differs from live layers")
    def geometry(self):
        return dict(profile=PROFILE,width=self.cfg.width,rank=self.cfg.rank,
                    half_lives=list(self.cfg.half_lives),block=self.cfg.block)

    def zero(self):
        return self.value.weight.new_zeros((len(self.cfg.half_lives),self.cfg.rank+1))

    def _check(self,h,mask,state):
        if (h.ndim!=2 or h.shape[1]!=self.cfg.width or not h.is_floating_point()
            or mask.shape!=(len(h),) or mask.dtype!=torch.bool or mask.device!=h.device
            or h.device!=self.value.weight.device or self.value.weight.dtype!=torch.float32
            or state.shape!=(len(self.cfg.half_lives),self.cfg.rank+1) or state.device!=h.device or state.dtype!=torch.float32):
            raise ValueError("Bad TempoTrace input/state")

    def _events(self,h,mask):
        # Remove padded/ineligible payload *before* projecting it: excludes
        # stale NaNs from the write stream instead of multiplying them by 0.
        clean=torch.where(mask[:,None],h.float(),0.)
        x=F.rms_norm(clean,(self.cfg.width,),eps=1e-6)
        value=torch.tanh(self.value(x))
        values=F.pad(value,(0,1),value=1.)
        # Content clock in [1/4, 7/4], initial rate=1. Use expm1 to
        # preserve small injection coefficients at the slowest half-life.
        speed=.25+1.5*torch.sigmoid(self.rate(x))
        ell=torch.where(mask[:,None],speed*self.log_decay,0.)
        return ell.exp().unsqueeze(-1),(-ell.expm1()).unsqueeze(-1)*values[:,None,:]

    def _scan_block(self,h,mask,state):
        # Inclusive parallel associative affine scan, bounded by block.
        # Compose newer (a,b) after older (c,d): (ac, b+ad).
        a,b=self._events(h,mask)
        stride=1
        while stride<len(h):
            a,b=torch.cat((a[:stride],a[stride:]*a[:-stride])),torch.cat((b[:stride],b[stride:]+a[stride:]*b[:-stride]))
            stride*=2
        return b+a*state

    def scan(self,h,mask,state=None,*,all_rows=True):
        """FP32 carry; no module-owned request state. Blocks may be repartitioned
        with numerical (not bitwise) equivalence. all_rows=False never keeps
        an output tape across blocks in inference mode.
        """
        state=self.zero() if state is None else state
        self._check(h,mask,state)
        tape=[]
        with torch.autocast(h.device.type,enabled=False):
            for start in range(0,len(h),self.cfg.block):
                v=self._scan_block(h[start:start+self.cfg.block],mask[start:start+self.cfg.block],state)
                state=v[-1]
                if all_rows:tape.append(v)
            # Do not keep whole final block backing storage in a live stream.
            state=state.clone()
        rows=(torch.cat(tape) if tape else state.new_empty((0,*state.shape))) if all_rows else None
        return rows,state

    def delta(self,h,states):
        """Slow level + query-conditioned signed adjacent-scale contrasts."""
        if states.shape!=(len(h),len(self.cfg.half_lives),self.cfg.rank+1) or h.shape!=(len(states),self.cfg.width):
            raise ValueError("Bad TempoTrace read shapes")
        with torch.autocast(h.device.type,enabled=False):
            mean=states[:,:,:-1]/states[:,:,-1:].clamp_min(1e-9)
            x=F.rms_norm(h.float(),(self.cfg.width,),eps=1e-6)
            weight=self.contrast(x).tanh().unsqueeze(-1)
            feature=mean[:,-1]+(weight*(mean[:,:-1]-mean[:,1:])).sum(1)/math.sqrt(weight.size(1))
            return self.output(feature)

def teacher_rows(side,head,h,ids,positions):
    """Exact N24 generation hidden + side residual, unchanged ptr/gate/IDs.
    Supports training through side and N24. Use N24 mixed_probs to project.
    """
    if (h.ndim!=2 or ids.ndim!=1 or ids.dtype!=torch.long or not h.is_floating_point() or
        not 1<=len(ids)<=min(16384,head.cfg.context) or h.shape!=(len(ids),head.cfg.width) or h.shape[1]!=side.cfg.width or
        positions.ndim!=1 or positions.dtype!=torch.long or not 1<=len(positions)<=128 or
        ids.device!=h.device or positions.device!=h.device or ids.min()<0 or ids.max()>=head.cfg.vocab):
        raise ValueError("Invalid TempoTrace teacher row inputs")
    if len(positions) and (positions.min()<0 or positions.max()>=len(h)):
        raise ValueError("Invalid query positions")
    bank=head.transitions(h,ids)
    mod,ptr,gate=head.rows_from_bank(h,ids,positions,bank)
    trace,_=side.scan(h,head.eligible(ids))
    return (mod+side.delta(h[positions],trace[positions]),ptr,gate),bank.successors

def side_nll(side,head,h,ids,positions,labels,project):
    """Target-only loss, without materializing a dense pointer vocabulary."""
    if (labels.shape!=positions.shape or labels.dtype!=torch.long or not labels.numel() or labels.device!=h.device or
        labels.min()<0 or labels.max()>=head.cfg.vocab):
        raise ValueError("Invalid labels")
    (mod,ptr,gate),successors=teacher_rows(side,head,h,ids,positions)
    gen=project(mod).float().log_softmax(-1).gather(1,labels[:,None])
    mass=(ptr*(successors[None]==labels[:,None])).sum(-1,keepdim=True)
    tiny=torch.finfo(torch.float32).tiny
    copy=(gate.clamp_min(tiny).log()+mass.clamp_min(tiny).log()).masked_fill((gate==0)|(mass==0),-torch.inf)
    return -torch.logaddexp(gen+torch.log1p(-gate),copy).mean()

class TempoMemory(DecodeMemory):
    """Inference-only extension: uses the original N24 streaming pointer bank."""
    def __init__(self,head,hidden,ids,capacity,storage_dtype=torch.float32,compact=False,*,side):
        if getattr(head,"_nexus_banktiles_anchor",False):raise ValueError("BankTiles-trained/derived anchor cannot use TempoTrace")
        if torch.is_grad_enabled() or side.training or head.training or side.cfg.width!=head.cfg.width:
            raise ValueError("Tempo decode needs matching eval-only modules and gradients disabled")
        super().__init__(head,hidden,ids,capacity,storage_dtype,compact)
        self.side=side
        _,self.state=side.scan(hidden,head.eligible(ids),all_rows=False)

    def append_chunk(self,h,ids):
        old=self.length
        super().append_chunk(h,ids)
        _,self.state=self.side.scan(h,self.valid[old-1:self.length-1],self.state,all_rows=False)

    def append(self,h,token):
        super().append(h,token)
        _,self.state=self.side.scan(h,self.valid[self.length-2:self.length-1],self.state,all_rows=False)

    def probabilities(self,project):
        extra=self.side.delta(self.latest,self.state.unsqueeze(0))
        return super().probabilities(lambda h:project(h+extra))

def side_stamp(side,head,device,*,first=False):
    if getattr(head,"_nexus_banktiles_anchor",False):raise ValueError("BankTiles-trained/derived anchor cannot use TempoTrace")
    if (type(side) is not TempoTrace or head is None or head.cfg.width!=side.cfg.width or
        any(m.training for m in side.modules()) or any(x.dtype!=torch.float32 or x.device!=device for x in side.parameters()) or side._decay_bits.device!=device):
        raise ValueError("TempoTrace must be explicit, unmerged, same-device FP32 eval architecture")
    if first:side.validate_constants()
    return side.geometry(),RequestGuard._tensor_stamp(side)

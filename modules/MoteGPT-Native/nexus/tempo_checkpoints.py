"""Portable sidecar *payload* contract. Does not publish files or modify N24.

The integrating caller obtains/pins trusted source-chain, exact adapter and tokenizer
digests independently and verifies the whole sidecar's external SHA before parsing.
This module checks that those identities and every shape agree; it cannot establish
the trustworthiness of a digest supplied by an untrusted artifact itself.
"""
from dataclasses import dataclass,asdict
import re
import torch
from .tempo_trace import TempoConfig,TempoTrace,PROFILE

BASELINE_RELEASE_SHA="ed2e42ee0e6d0facc0fccca68d54b902ed1684b5717ee120dba48e68d1a19898"
SCHEMA="motegpt-n25-tempo-side-state-v1"

@dataclass(frozen=True)
class Binding:
    source_chain_sha:str
    adapter_sha:str
    tokenizer_sha:str
    copy_policy:str
    reader_policy:str
    fixture:bool=False
    def __post_init__(self):
        if (any(type(x) is not str or re.fullmatch(r"[a-f0-9]{64}",x) is None for x in
                (self.source_chain_sha,self.adapter_sha,self.tokenizer_sha)) or
            self.copy_policy not in ("all","source") or self.reader_policy not in ("mixed-v1","source-first-v1") or
            self.reader_policy=="source-first-v1" and self.copy_policy!="source" or type(self.fixture) is not bool):
            raise ValueError("Invalid trusted sidecar binding")

def _checked_cpu_weights(side):
    weights={}
    for k,t in side.named_parameters():
        if t.dtype!=torch.float32 or not torch.isfinite(t).all():raise ValueError("Nonfinite or non-FP32 TempoTrace parameters")
        weights[k]=t.detach().to(device="cpu",copy=True).contiguous()
    return weights

def pack(side,binding):
    if type(side) is not TempoTrace or type(binding) is not Binding:raise ValueError("Unknown architecture/binding")
    side.validate_constants()
    return dict(schema=SCHEMA,base_release=BASELINE_RELEASE_SHA,geometry=side.geometry(),
                binding=asdict(binding),weights=_checked_cpu_weights(side))

def restore(payload,*,binding,config):
    """No mutation of existing model; validate a new CPU module strictly.

    Config and binding must be supplied by the trained-run manifest, never by
    simply copying the incoming payload. Fixture identities are disjoint.
    """
    if type(binding) is not Binding or type(config) is not TempoConfig or type(payload) is not dict or set(payload)!={"schema","base_release","geometry","binding","weights"}:
        raise ValueError("Bad TempoTrace sidecar schema")
    b=payload["binding"];g=payload["geometry"]
    if (payload["schema"]!=SCHEMA or payload["base_release"]!=BASELINE_RELEASE_SHA or type(b) is not dict or
        set(b)!=set(asdict(binding)) or any(type(b[k]) is not type(v) or b[k]!=v for k,v in asdict(binding).items()) or
        type(g) is not dict or set(g)!={"profile","width","rank","block","half_lives"} or g["profile"]!=PROFILE or
        type(g["half_lives"]) is not list or any(type(v) is not int for v in g["half_lives"]) or
        any(type(g[k]) is not int or g[k]!=getattr(config,k) for k in ("width","rank","block")) or tuple(g["half_lives"])!=config.half_lives):
        raise ValueError("TempoTrace profile or trusted lineage mismatch")
    w,r,B=config.width,config.rank,len(config.half_lives)
    shapes={"value.weight":(r,w),"rate.weight":(B,w),"contrast.weight":(B-1,w),"output.weight":(w,r)}
    data=payload["weights"]
    if type(data) is not dict or set(data)!=set(shapes):raise ValueError("TempoTrace parameter set mismatch")
    for k,shape in shapes.items():
        t=data[k]
        if (type(t) is not torch.Tensor or t.layout!=torch.strided or t.dtype!=torch.float32 or t.device.type!="cpu" or
            t.shape!=shape or not torch.isfinite(t).all()):raise ValueError("Invalid TempoTrace weights")
    # Module default layers draw init noise which will be immediately replaced.
    # Do not consume the caller's CPU RNG when restoring a checkpoint.
    with torch.random.fork_rng(devices=[]):
        side=TempoTrace(config)
    side.load_state_dict(data,strict=True)
    return side

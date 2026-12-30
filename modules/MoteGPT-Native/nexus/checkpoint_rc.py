"""Strict, additive RC save/resume for the native dense AdamW trainer.

Source weights, original manifest/optimizer contracts and rotating atomic writer
are unchanged. Only RC-tagged checkpoints are accepted; no cross-profile resume.
Preflight rejects malformed inputs before writing into the live model. A device
or filesystem failure during commit is fatal: exit and reload the last on-disk
snapshot in a fresh process. This is not a GPU OOM rollback mechanism.
"""
from pathlib import Path
import copy
import json
import math
import re
import torch
from . import train as native
from . import peft
from .rc_lifecycle import require_usable,commit_guard

CONTRACT = 'motegpt-rc-adamw-v2'
LIMIT = 8 * 1024**2

def _need(x, message):
    if not x:
        raise ValueError('RC checkpoint: ' + message)

def _literal(x):
    """JSON-only, no nonfinite values, non-string keys, tuples or subclasses."""
    if type(x) is dict:
        return all(type(k) is str and _literal(v) for k,v in x.items())
    if type(x) is list: return all(_literal(v) for v in x)
    if type(x) is float: return math.isfinite(x)
    return type(x) in (str,int,bool,type(None))

def _same(a,b):
    # In particular False != 0, True != 1 and 2.0 != 2 for a typed contract.
    return (_literal(a) and _literal(b) and
            json.dumps(a,sort_keys=True,allow_nan=False)==json.dumps(b,sort_keys=True,allow_nan=False))

def _strict_meta(config):
    _need(type(config) is dict and _literal(config) and config.get('checkpoint_contract')==CONTRACT,
          'not this RC contract')
    _need(not any(k in config for k in ('training_backend','replay_profile','warm_start')),
          'RC checkpoint requires the fresh native dense reference path')

def _unique(items):
    pairs={}
    for k,v in items:
        _need(k not in pairs,'duplicate key in receipt')
        pairs[k]=v
    return pairs

def _receipt(path):
    path=Path(path)/'latest.json'
    _need(path.resolve()==path.absolute() and path.is_file(), 'invalid receipt path')
    with path.open('rb') as f: data=f.read(LIMIT+1)
    _need(0<len(data)<=LIMIT,'receipt exceeds bound')
    obj=json.loads(data,object_pairs_hook=_unique)
    _need(type(obj) is dict and _literal(obj),'invalid receipt type')
    fields={'arch','base','training','step','targets','slot','sha256'}
    _need(set(obj)==fields or set(obj)==fields|{'sampler'},'unexpected receipt fields')
    _need(obj['arch']==native.ARCH and _same(obj['base'],native.frozen.BASE_ID),'base identity/types differ')
    _strict_meta(obj['training'])
    for k in ('step','targets'):
        _need(type(obj[k]) is int and obj[k]>0,'invalid receipt '+k)
    _need(type(obj['slot']) is int and obj['slot'] in (0,1),'invalid slot')
    _need(type(obj['sha256']) is str and re.fullmatch('[a-f0-9]{64}',obj['sha256']) is not None,'invalid payload digest')
    return obj

def adapter_info(path):
    first=_receipt(path)
    _need(_same(first,native.adapter_info(path)), 'receipt changed while checking; retry')
    return first

def read_checkpoint(path,allow_fixture=False):
    first=_receipt(path)
    info,ck=native.read_checkpoint(path,allow_fixture=allow_fixture)
    _need(_same(first,info),'receipt changed while reading; retry')
    for k in ('arch','base','training','step','targets','sampler'):
        _need((k in ck)==(k in info) and _same(ck.get(k),info.get(k)),'typed receipt/payload mismatch: '+k)
    _active(ck.get("optimizer"))
    return info,ck

def _active(saved):
    _need(type(saved) is dict and set(saved)=={"state","param_groups","rc_active_slots"} and type(saved["state"]) is dict,
          "missing RC active-slot receipt")
    active=saved["rc_active_slots"]
    _need(type(active) is list and all(type(i) is int and i>=0 for i in active) and active==sorted(set(active)),
          "malformed RC slot history")
    _need(all(type(i) is int for i in saved["state"]) and set(active)==set(saved["state"]) and bool(active),
          "AdamW active slot missing or unexpected")
    return active

def _number_tree(v):
    # PyTorch's optimizer group betas are a tuple in state_dict, not JSON.
    if type(v) is tuple:return ('tuple',tuple(_number_tree(x) for x in v))
    _need(type(v) in (bool,int,float,str,type(None)) and (type(v) is not float or math.isfinite(v)),'bad optimizer option')
    return (type(v).__name__,repr(v))

def _optimizer(opt,head,model,saved,step):
    _need(type(opt) is torch.optim.AdamW and type(step) is int and step>=1,'expected native AdamW/positive step')
    native.adapters.validate_head_storage(model,head)
    named=list(head.named_parameters())
    if model is not None: named += [(n,p) for n,p in model.named_parameters() if p.requires_grad]
    params=[p for _,p in named]
    groups=opt.param_groups
    _need(len(groups)==1 and len(groups[0]['params'])==len(params) and
          all(p.requires_grad and q is p for p,q in zip(params,groups[0]['params'])) and
          len(set(map(id,params)))==len(params),'optimizer parameter set/order differs from head + A/B')
    _active(saved)
    _need(type(saved['param_groups']) is list and len(saved['param_groups'])==1,'unsupported optimizer schema')
    g=saved['param_groups'][0]; live=groups[0]
    _need(type(g) is dict and set(g)==set(live),'optimizer group fields differ')
    _need(type(g['params']) is list and all(type(i) is int for i in g['params'])
          and g['params']==list(range(len(params))),'invalid optimizer index order')
    for k in g:
        if k!='params': _need(_number_tree(g[k])==_number_tree(live[k]),'optimizer option differs: '+k)
    slots=saved['state']
    _need(bool(slots),'trained checkpoint has no AdamW slots')
    expected_keys={'step','exp_avg','exp_avg_sq'}
    if live['amsgrad']: expected_keys.add('max_exp_avg_sq')
    for i,slot in slots.items():
        _need(type(i) is int and 0<=i<len(params) and type(slot) is dict and set(slot)==expected_keys,
              'invalid AdamW slot/index or missing fields')
        p=params[i]; count=slot['step']
        _need(type(count) is torch.Tensor and count.layout==torch.strided and count.shape==()
              and count.dtype in (torch.float32,torch.float64) and not count.requires_grad,'bad AdamW step tensor')
        n=count.item()
        _need(math.isfinite(n) and n.is_integer() and 1<=n<=step,'invalid per-parameter AdamW counter')
        for k in expected_keys-{'step'}:
            v=slot[k]
            _need(type(v) is torch.Tensor and v.layout==torch.strided and not v.requires_grad
                  and v.shape==p.shape and v.dtype==p.dtype and bool(torch.isfinite(v).all()),
                  'bad AdamW moment: '+k+' / '+named[i][0])
            if k.endswith('avg_sq'): _need(bool((v>=0).all()),'negative second moment')
        if live['amsgrad']: _need(bool((slot['max_exp_avg_sq']>=slot['exp_avg_sq']).all()),'invalid AMSGrad maximum')

def _weights(saved, live, name):
    native.validate_tensors(saved,live)
    for k,v in saved.items(): _need(v.dtype==live[k].dtype and not v.requires_grad,'tensor dtype/role differs: '+name+'.'+k)

def save_state(path,head,opt,config,step,targets,base_model=None,sampler=None):
    _need(not any(getattr(x,"_nexus_rc_unusable",False) for x in (head,opt,base_model)),"optimizer update failed; discard this in-memory run")
    _strict_meta(config)
    _need(type(step) is int and step>=1 and type(targets) is int and targets>=1,'bad progress')
    path=Path(path)
    if (path/'latest.json').exists():
        prev=_receipt(path)
        # Native OOM can reduce grouping geometry during a healthy run.
        a={k:v for k,v in prev['training'].items() if k!='geometry'}
        b={k:v for k,v in config.items() if k!='geometry'}
        _need(_same(a,b) and prev['step']<step and prev['targets']<targets,'refusing unrelated or non-monotone save')
    active=getattr(opt,"_nexus_rc_active_slots",None)
    _need(type(active) is tuple,"train only through the RC transactional optimizer")
    state=opt.state_dict()
    state["rc_active_slots"]=list(active)
    _optimizer(opt,head,base_model,state,step)
    h=head.state_dict();_weights(h,h,'head')
    if base_model is not None and config.get('peft',{}).get('mode','head')!='head':
        a=peft.state_dict(base_model);_weights(a,a,'lora')
    class ReceiptOptimizer:
        def state_dict(self):return state
    return native.save_state(path,head,ReceiptOptimizer(),config,step,targets,base_model=base_model,sampler=sampler)

def load_state(path,head,*,optimizer=None,configuration=None,base_model=None,sampler=None,
               allow_fixture=False,receipt_stop=None,expected_receipt=None):
    require_usable(head,optimizer,base_model)
    info,ck=read_checkpoint(path,allow_fixture=allow_fixture)
    # The caller may have chosen mode, shape and provenance from an earlier
    # receipt. Bind those choices to the exact authenticated payload before
    # touching any live parameter, even if a concurrent trainer advanced.
    if expected_receipt is not None:
        _need(_same(info,expected_receipt),'selected receipt changed before load; retry')
    staged=sampler
    if optimizer is not None:
        _strict_meta(configuration)
        _need(_same(ck['training'],configuration),'requested configuration differs in value or type')
        _optimizer(optimizer,head,base_model,ck['optimizer'],ck['step'])
        if sampler is not None:
            _need(type(sampler) is native.curriculum.Sampler and _same(sampler.manifest,configuration.get('curriculum')),
                  'unsupported/different curriculum sampler')
            # Regeneration/STOP may fail even when validate_state() accepted.
            # Dry-run it on isolated mutable members; only install on success.
            trial=copy.copy(sampler)
            if sampler.state_mixer is not None: trial.state_mixer=copy.copy(sampler.state_mixer)
            trial.restore(ck['sampler'],ck['step'],ck['targets'],stop=receipt_stop)
            class PreparedSampler:
                manifest=trial.manifest
                def validate_state(self,*args): return trial.state
                def restore(self,*args,**kwargs): pass
            staged=PreparedSampler()
    else:
        _need(configuration is None and sampler is None,'configuration/sampler without optimizer')
    _weights(ck['adapter'],head.state_dict(),'head')
    if ck['training'].get('peft',{}).get('mode','head')!='head':
        _need(base_model is not None,'adapter-bearing checkpoint needs matching base')
        _weights(ck['lora'],peft.state_dict(base_model),'lora')
    if receipt_stop is not None and receipt_stop(): raise RuntimeError('Stopped before checkpoint application')
    active=tuple(_active(ck["optimizer"]))
    staged_ck=dict(ck)
    staged_ck["optimizer"]={k:v for k,v in ck["optimizer"].items() if k!="rc_active_slots"}
    # Native application writes A/B, head and optimizer sequentially. A failure
    # once it is entered may leave any of those updated; refuse reuse without
    # requiring an expensive second full copy of the live model.
    with commit_guard(head,optimizer,base_model):
        result=native.apply_checkpoint(staged_ck,head,optimizer=optimizer,configuration=configuration,base_model=base_model,
                                      sampler=staged,allow_fixture=allow_fixture,receipt_stop=receipt_stop)
        if optimizer is not None:
            optimizer._nexus_rc_active_slots=active
        if optimizer is not None and sampler is not None:
            sampler.state=trial.state;sampler._cf_verified_key=None
    return result

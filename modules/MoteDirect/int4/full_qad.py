"""Full-weight T1 QAD/QAT for an actual trained public-domain byte-LM.
Same tied embedding is quantized once and used as both input/output.
CPU reference packed INT4 [-7,7], groups of 16, fixed FP32 scales.
No NVFP4/NF4/GGUF compatibility, no claimed accelerator kernel.
"""
import argparse,hashlib,io,json,math,re,time,zipfile
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.func import functional_call
from model_t1 import MicroDecoder
G=16; SEEDS=(501,509);STEPS=128;B=4;T=128;LR=0.00015
DATA_SHA="922e2a12ccb43a4c9544c260b2166c6ad2097aeb5957faeee113f173bb857cd0"
SPLIT_SHA=["8692fe35f231da1b8c24663415287ee8123412bdd4dead06eebc80828ddf7a4c","97ad33e9582179d08b8cbc9cad6841a1e04cd1e4c6d9143ce112bfdfd5700a53","01c953cd7a9cbf492c9d5253979134bd3db65d810b1b99b881b351463cdfb423"]
TEACHER_SHA={501:"501e0d4a47f05f76985db1564489936bba3d57988f9a7904d2dd60e74e207f21",509:"84af7af64351f1323fcffab868d0dcaf111617cbac7c731dd80a3f29684ab0f9"}
BOOKS=(("pg11.txt","Alice was beginning"),("pg1342.txt","It is a truth universally acknowledged"))
def sha(b):return hashlib.sha256(b).hexdigest()
def fsha(p):return sha(p.read_bytes())
def read_data(path):
    raw=path.read_bytes()
    if sha(raw)!=DATA_SHA:raise ValueError("wrong T1 text SHA")
    text=raw.decode('utf-8-sig').replace('\r\n','\n')
    text=text[:text.index('*** END OF THE PROJECT GUTENBERG EBOOK')]
    ms=list(re.finditer(r"(?m)^[IVX]+\. [A-Z][A-Z ’'\-]{7,}$",text))
    if len(ms)!=12:raise ValueError("wrong story partition")
    groups=[[],[],[]]
    for i,m in enumerate(ms):
        s=text[m.start():ms[i+1].start() if i+1<len(ms) else len(text)].strip().encode()
        groups[0 if i<9 else 1 if i==9 else 2].extend(s[j:j+T+1] for j in range(0,len(s)-T,T+1))
    seen=set();arr=[None]*3
    for i in (2,1,0):
        rows=[]
        for r in groups[i]:
            if r not in seen:seen.add(r);rows.append(r)
        arr[i]=np.array([np.frombuffer(r,dtype=np.uint8) for r in rows],np.int64)
    if [sha(x.astype('uint8').tobytes()) for x in arr]!=SPLIT_SHA:raise ValueError("wrong split SHA")
    return arr
def books(path,base):
    receipt=json.loads((path/'RESULTS.json').read_text())
    forbidden={r.astype('uint8').tobytes() for rs in base for r in rs}
    out={}
    for name,marker in BOOKS:
        raw=(path/name).read_bytes()
        meta=receipt['books'][name]
        if sha(raw)!=meta['source_sha']:raise ValueError('book SHA mismatch')
        s=raw.decode('utf-8-sig').replace('\r\n','\n')
        body=s[s.index(marker):s.index('*** END OF THE PROJECT GUTENBERG EBOOK')].encode()
        rows=[];seen=set()
        for i in range(512):
            r=body[i*(T+1):(i+1)*(T+1)]
            if len(r)!=T+1:raise ValueError('short external block')
            if r not in forbidden and r not in seen:seen.add(r);rows.append(r)
        if sha(b''.join(rows))!=meta['eval_sha']:raise ValueError('book split SHA mismatch')
        out[name]=np.array([np.frombuffer(r,dtype=np.uint8) for r in rows],np.int64)
    return out
def load_teacher(root,seed):
    p=root/f't{seed}'/'weights.npz'
    if fsha(p)!=TEACHER_SHA[seed]:raise ValueError('teacher SHA mismatch')
    m=MicroDecoder('transformer');state=m.state_dict()
    with np.load(p,allow_pickle=False) as z:
        if set(z.files)!=set(state):raise ValueError('teacher keys mismatch')
        for k,v in state.items():
            a=z[k]
            if a.dtype!=np.float32 or tuple(a.shape)!=tuple(v.shape) or not np.isfinite(a).all():raise ValueError('invalid tensor '+k)
            state[k]=torch.from_numpy(a.copy())
    m.load_state_dict(state);return m.eval().requires_grad_(False)
def scales_for(w):
    if w.ndim!=2 or w.shape[1]%G or not torch.isfinite(w).all():raise ValueError('invalid quant weight')
    return w.detach().reshape(w.shape[0],-1,G).abs().amax(-1).clamp_min(1e-12)/7
def fake(w,s):
    z=(w.reshape(w.shape[0],-1,G)/s[...,None]).clamp(-7,7)
    dq=(z.round()*s[...,None])
    # Straight-through on clipped weight; no gradient to quant scales.
    u=z*s[...,None]
    return (u+(dq-u).detach()).reshape(w.shape)
def encode(w,s):
    q=(w.detach().reshape(w.shape[0],-1,G)/s[...,None]).round().clamp(-7,7).to(torch.int16).flatten()+7
    return (q[::2]|(q[1::2]<<4)).to(torch.uint8)
def unpack_signed(codes):
    # Write both nibbles directly into one signed destination: avoid the
    # intermediate stacked uint8 array and separate subtraction result.
    u=torch.empty((*codes.shape[:-1],codes.shape[-1]*2),dtype=torch.int16,device=codes.device)
    u[...,0::2].copy_(codes&15)
    u[...,1::2].copy_(codes>>4)
    return u.sub_(7)
def decode(codes,s,shape):
    u=unpack_signed(codes).flatten()
    return (u.reshape(shape[0],shape[1]//G,G)*s[...,None]).reshape(shape)
def keys_for(m):
    return {k:p.detach().clone() for k,p in m.named_parameters()}
def fake_params(params,scales):
    return {k:fake(v,scales[k]) if k in scales else v for k,v in params.items()}
def pack_artifact(path,params,scales):
    data={}
    for k,w in params.items():
        if not torch.isfinite(w).all():raise ValueError('nonfinite parameter '+k)
        if k in scales:
            if not torch.isfinite(scales[k]).all() or torch.any(scales[k]<=0):raise ValueError('invalid scale '+k)
            data[k+'.codes']=encode(w,scales[k]).cpu().numpy()
            data[k+'.scales']=scales[k].cpu().numpy().astype(np.float32,copy=False)
        else:data[k+'.fp32']=w.detach().cpu().numpy().astype(np.float32,copy=False)
    np.savez(path,**data)
    return sum(a.nbytes for a in data.values())
def _read_packed_array(archive,key,expected_shape,expected_dtype):
    # Validate the untrusted NPY header before allocating an array. A small ZIP
    # member can declare an enormous logical shape even when its byte count
    # is capped. Parse only the numeric formats produced by np.savez.
    name=key+'.npy'
    with archive.open(name) as f:
        version=np.lib.format.read_magic(f)
        if version==(1,0):header=np.lib.format.read_array_header_1_0
        elif version==(2,0):header=np.lib.format.read_array_header_2_0
        else:raise ValueError('unsupported NPY header version '+key)
        shape,fortran,dtype=header(f)
        if shape!=expected_shape or dtype!=np.dtype(expected_dtype):
            raise ValueError('packed header geometry/dtype mismatch '+key)
        nbytes=math.prod(expected_shape)*dtype.itemsize
        if f.tell()+nbytes!=archive.getinfo(name).file_size:
            raise ValueError('packed member byte count mismatch '+key)
        raw=f.read(nbytes+1)
        if len(raw)!=nbytes:raise ValueError('truncated/extra packed member '+key)
        return np.frombuffer(raw,dtype=dtype).reshape(shape,order='F' if fortran else 'C')
def read_artifact(path,m):
    params=dict(m.named_parameters());out={};expected=set()
    for k,w in params.items():
        expected.update([k+'.codes',k+'.scales'] if w.ndim==2 else [k+'.fp32'])
    if isinstance(path,bytes):
        blob=path
    else:
        with Path(path).open('rb') as f:blob=f.read(1_000_001)
    if len(blob)>1_000_000:raise ValueError('oversized packed file')
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        entries=zf.infolist()
        if len(entries)!=len(expected) or {e.filename for e in entries}!={k+'.npy' for k in expected} or sum(e.file_size for e in entries)>1_000_000:raise ValueError('packed archive geometry mismatch')
        if any(e.flag_bits&1 for e in entries):raise ValueError('encrypted artifact unsupported')
        for k,w in params.items():
            if w.ndim==2:
                c=_read_packed_array(zf,k+'.codes',(w.numel()//2,),np.uint8)
                s=_read_packed_array(zf,k+'.scales',(w.shape[0],w.shape[1]//G),np.float32)
                if np.any((c&15)==15) or np.any((c>>4)==15):raise ValueError('bad packed codes '+k)
                if not np.isfinite(s).all() or np.any(s<=0) or np.any(s>np.finfo(np.float32).max/8):raise ValueError('bad packed scales '+k)
                out[k]=(torch.from_numpy(c.copy()),torch.from_numpy(s.copy()),tuple(w.shape))
            else:
                x=_read_packed_array(zf,k+'.fp32',tuple(w.shape),np.float32)
                if not np.isfinite(x).all():raise ValueError('bad FP32 norm '+k)
                out[k]=torch.from_numpy(x.copy())
    return out
class PackedLinear(nn.Module):
    def __init__(self,packed):
        super().__init__();c,s,self.shape=packed;self.register_buffer('codes',c);self.register_buffer('scales',s)
    @property
    def weight(self):return decode(self.codes,self.scales,self.shape)
    def forward(self,x):return F.linear(x,self.weight)
class PackedEmbedding(PackedLinear):
    def forward(self,ids):return F.embedding(ids,self.weight)
def packed_model(path):
    m=MicroDecoder('transformer').eval()
    p=read_artifact(path,m)
    # Replace all linear + embedding modules with packed buffers; embedding stays one
    # module and its .weight property is used both in embed() and F.linear output.
    expected={name+'.weight' for name,module in m.named_modules() if isinstance(module,(nn.Linear,nn.Embedding))}
    if expected!={k for k,v in p.items() if isinstance(v,tuple)}:raise ValueError('unsupported topology')
    for name,module in list(m.named_modules()):
        if isinstance(module,(nn.Linear,nn.Embedding)):
            parent,_,child=name.rpartition('.')
            dest=m.get_submodule(parent) if parent else m
            setattr(dest,child,(PackedEmbedding if isinstance(module,nn.Embedding) else PackedLinear)(p[name+'.weight']))
    with torch.no_grad():
        for k,v in m.named_parameters():
            v.copy_(p[k]);v.requires_grad_(False)
    # Replacement modules start in training mode regardless of the parent.
    m.eval()
    return m, sum(x.numel()*x.element_size() for k,x in m.state_dict().items())
@torch.inference_mode()
def metrics(teacher,models,rows):
    accum={k:[0.,0.,0,0] for k in models};n=0
    for i in range(0,len(rows),16):
        z=torch.from_numpy(rows[i:i+16]);x=z[:,:-1];y=z[:,1:]
        t=teacher(x,True);tl=t.log_softmax(-1);tp=tl.exp();targ=t.argmax(-1);n+=y.numel()
        for key,m in models.items():
            logits=t if m is teacher else m(x,True)
            if not torch.isfinite(logits).all():raise ValueError('nonfinite logits '+key)
            lp=logits.log_softmax(-1)
            accum[key][0]+=float((tp*(tl-lp)).sum(dtype=torch.float64))
            accum[key][1]+=float(-lp.gather(-1,y.unsqueeze(-1)).sum(dtype=torch.float64))
            accum[key][2]+=int((logits.argmax(-1)==y).sum())
            accum[key][3]+=int((logits.argmax(-1)==targ).sum())
    return {k:dict(kl=v[0]/n,nll=v[1]/n,accuracy=v[2]/n,agreement=v[3]/n,correct=v[2],teacher_agreement_count=v[3],byte_targets=n) for k,v in accum.items()}
def train(teacher,rows,order,mode,scales):
    if mode not in ('qad','qat'):raise ValueError('unknown tune mode')
    ps=keys_for(teacher)
    for k,p in ps.items():p.requires_grad_(k in scales)
    opt=torch.optim.AdamW([p for p in ps.values() if p.requires_grad],lr=LR,betas=(.9,.98),weight_decay=0)
    losses=[];start=time.perf_counter()
    for i in range(STEPS):
        z=torch.from_numpy(rows[order[i*B:(i+1)*B]]);x=z[:,:-1];y=z[:,1:]
        opt.zero_grad(set_to_none=True)
        s=functional_call(teacher,fake_params(ps,scales),(x,True))
        if mode=='qad':
            with torch.no_grad():t=teacher(x,True).log_softmax(-1)
            loss=F.kl_div(s.log_softmax(-1),t,log_target=True,reduction='sum')/y.numel()
        else:loss=F.cross_entropy(s.reshape(-1,256),y.reshape(-1))
        if not torch.isfinite(loss):raise RuntimeError('invalid loss')
        loss.backward();torch.nn.utils.clip_grad_norm_([p for p in ps.values() if p.requires_grad],1.,error_if_nonfinite=True);opt.step()
        losses.append(float(loss.detach()))
    return ps,losses,time.perf_counter()-start
def run(t1,transfer,out):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    out.mkdir(exist_ok=False)
    data=read_data(t1/'pg1661.txt');all_data={'test_doyle':data[2],**books(transfer,data)}
    result=dict(protocol="fixed signed int4, group16 FP32, full 2D embedding+linear weights, freeze FP32 RMS norm, one tied embedding, compare PTQ/QAT/QAD; actual packed CPU runtime with transient dequant",teacher_params=301728,group=G,seeds=[],steps=STEPS,batch=B,context=T,lr=LR,train_bytes_per_arm=STEPS*B*T,split_sha=SPLIT_SHA,gate="QAD KL >=20% below PTQ on all 3 holdouts for both seeds; NLL <=PTQ+0.02; raw bytes <=22% original; packed forward exact reference")
    for seed in SEEDS:
        teacher=load_teacher(t1,seed);base=keys_for(teacher)
        assert sum(x.numel() for x in base.values())==301728
        scales={k:scales_for(v) for k,v in base.items() if v.ndim==2}
        order=np.random.default_rng(seed+27000).permutation(len(data[0]))[:STEPS*B]
        d=out/f'seed{seed}';d.mkdir()
        ptq_path=d/'ptq.npz';raw=pack_artifact(ptq_path,base,scales)
        models={'fp32':teacher};arts={};trace={}
        for mode in ('ptq','qat','qad') if seed==501 else ('ptq','qad','qat'):
            p=d/(mode+'.npz')
            if mode=='ptq':ps=base;seconds=0.;losses=[]
            else:
                ps,losses,seconds=train(teacher,data[0],order,mode,scales)
                assert pack_artifact(p,ps,scales)==raw
            m,count=packed_model(p)
            if count!=raw:raise RuntimeError('resident state bytes mismatch')
            # Full inference reference from exact fake quant math, no dense parameters in packed runtime.
            x=torch.from_numpy(data[0][order[:4],:-1])
            with torch.no_grad():
                logits=functional_call(teacher,fake_params(ps,scales),(x,True))
                live=m(x,True)
                if not torch.equal(logits,live):raise RuntimeError(f'packed forward mismatch {mode}: {float((logits-live).abs().max())}')
            models[mode]=m
            trace[mode]=losses
            arts[mode]=dict(sha=fsha(p),state_bytes=count,file_bytes=p.stat().st_size,seconds=seconds,trained_params=sum(v.numel() for k,v in ps.items() if k in scales) if mode!='ptq' else 0)
        by_split={k:metrics(teacher,models,rows) for k,rows in all_data.items()}
        for k,v in by_split.items():
            v['qad_kl_reduction']=1-v['qad']['kl']/v['ptq']['kl']
            v['gate']=bool(v['qad_kl_reduction']>=.20 and v['qad']['nll']<=v['ptq']['nll']+.02)
        fp32=sum(v.numel()*v.element_size() for v in teacher.state_dict().values())
        if raw>fp32*.22:raise RuntimeError('packed geometry gate')
        rec=dict(seed=seed,teacher_sha=TEACHER_SHA[seed],order_sha=sha(order.astype('<i8').tobytes()),fp32_state_bytes=fp32,packed_state_bytes=raw,ratio=fp32/raw,raw_reduction=1-raw/fp32,arts=arts,metrics=by_split,passed=all(v['gate'] for v in by_split.values()))
        (d/'TRACE.json').write_text(json.dumps(trace,indent=2,allow_nan=False));(d/'RESULT.json').write_text(json.dumps(rec,indent=2,allow_nan=False))
        result['seeds'].append(rec)
        print(json.dumps(rec,allow_nan=False),flush=True)
    result['passed']=all(r['passed'] for r in result['seeds'])
    (out/'RESULT.json').write_text(json.dumps(result,indent=2,allow_nan=False))
def generate(path,text,limit):
    if not 1<=limit<=128:raise ValueError('limit 1..128')
    m,bytes_=packed_model(path);ids=list(text.encode('utf-8'))
    if not ids:raise ValueError('empty prompt')
    continuation=[]
    with torch.inference_mode():
        for _ in range(limit):
            x=torch.tensor([ids[-T:]],dtype=torch.long)
            logits=m(x)
            if not torch.isfinite(logits).all():raise ValueError('nonfinite generation logits')
            token=int(logits.argmax(-1)[0]);ids.append(token);continuation.append(token)
    return dict(packed_state_bytes=bytes_,continuation=bytes(continuation).decode('utf-8','replace'),ids=continuation)
def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='cmd',required=True)
    t=sub.add_parser('train');t.add_argument('--t1',required=True,type=Path);t.add_argument('--transfer',required=True,type=Path);t.add_argument('--out',required=True,type=Path)
    g=sub.add_parser('generate');g.add_argument('--weights',required=True,type=Path);g.add_argument('--text',required=True);g.add_argument('--limit',type=int,default=32)
    a=p.parse_args()
    if a.cmd=='train':run(a.t1,a.transfer,a.out)
    else:
        torch.set_num_threads(1);print(json.dumps(generate(a.weights,a.text,a.limit),ensure_ascii=False))
if __name__=='__main__':main()

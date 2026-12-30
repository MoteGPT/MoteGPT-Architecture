"""Experimental exact-real-arithmetic CPU source-tiled associative read.

The original N24/N25 head and engine are untouched. Primitive preserves global
causal/lexical attention, aggregate, pointer max/entropy and target mass without
materializing [H,Q,N] scores or [Q,N] pointers. First order only.
"""
import math
import hashlib
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

PROFILE="banktiles-cpu-fp32-v1"
SCORE_ERROR_BUDGET=0.002
EPS=1e-8
N25_PINS={"head.py":"55b3c999c50304f9856386b827a2722f0425ab118b345448463c278cedff3402",
          "engine.py":"56f2dc74617ac5592745e3c029e92d450fde9254bdd8b6bef3436bb09e30c7f8",
          "base.py":"0886e5da32a87988d7ca5f1e7fcb70a7180f928adfcdc0972b8b97c3d4ea62b1"}

def _verify_source(module):
    p=Path(module.__file__).absolute()
    if p.resolve()!=p or p.name not in N25_PINS or hashlib.sha256(p.read_bytes()).hexdigest()!=N25_PINS[p.name]:
        raise ValueError("BankTiles needs exact reviewed N24/N25 head/engine/base source")

class BankTilesRefusal(RuntimeError):
    """A numerical guard refuses the optimized read before any VJP."""
    reason="unclassified"
    def __init__(self,rows,queries):
        self.rows=rows;self.queries=queries
        super().__init__(f"BankTiles {self.reason} in {rows}/{queries} queries; use explicit original dense fallback or stop")

class AmbiguousPeakError(BankTilesRefusal):
    reason="ambiguous pointer maximum"

class ScoreDomainError(BankTilesRefusal):
    reason="dot-product conditioning outside admitted numerical domain"
class NonfiniteBankVJP(RuntimeError):
    """Abort before optimizer; never switch to dense after backward began."""

class Usage:
    """Observed loss dispatch decisions, including aborted/repeated rematerialization."""
    def __init__(self):
        self.tiled_calls=0;self.fallback_calls=0;self.rejected_calls=0;self.ambiguous_rows=0;self.conditioning_rows=0
    def report(self):return dict(tiled_calls=self.tiled_calls,fallback_calls=self.fallback_calls,
                                 rejected_calls=self.rejected_calls,ambiguous_rows=self.ambiguous_rows,
                                 conditioning_rows=self.conditioning_rows)


def _ranges(n,t):
    for lo in range(0,n,t):yield lo,min(n,lo+t)


def _math_policy(x):
    if x.device.type!="cpu" or torch.get_float32_matmul_precision()!="highest":
        raise ValueError("BankTiles needs CPU with highest FP32 accumulation")


def _ordinary(ids):
    mask=torch.ones_like(ids,dtype=torch.bool)
    for token in (7374,7375,7376,30000,30001,30002):mask=mask&ids.ne(token)
    return mask


def _tile_meta(pos,qid,prev,kid,kprev,regular,source,source_rows,lo,hi):
    index=torch.arange(lo,hi,device=pos.device)
    allowed=(index[None,:]<pos[:,None]) & torch.where(source_rows[:,None],source[lo:hi][None,:],regular[lo:hi][None,:])
    lexical=(qid[:,None]==kid[None,lo:hi]) & _ordinary(qid)[:,None]
    pair=lexical & (prev[:,None]==kprev[None,lo:hi]) & prev.ge(0)[:,None] & _ordinary(prev)[:,None]
    return index,allowed,lexical,pair


def _score(q,k,weights,meta):
    _,valid,lex,pair=meta
    bias=lex.to(q.dtype)*weights[0]+pair.to(q.dtype)*weights[1]
    scores=torch.matmul(q,k.transpose(-1,-2))/math.sqrt(q.shape[-1])+bias[None,:,:]
    return scores.masked_fill(~valid[None,:,:],-torch.inf)


def _prob(scores,m,inv):
    return (scores-m[:,:,None]).exp()*inv[:,:,None]


def _score_error(q,weights,eligible_k_norm):
    """Conservative score-order perturbation estimate on visible keys only.

    Standard summation gamma_D=(D+8)*eps/(1-(D+8)*eps); compare two dot
    accumulation orders bounded by sum(abs(q_i*k_i)) <= ||q||·||k||, plus
    explicit bias/division/rounding allowance. This is a conservative admitted
    numerical domain, NOT a proof of bit identity for every Torch kernel.
    """
    eps=torch.finfo(q.dtype).eps
    d_round=(q.shape[-1]+8)*eps
    if d_round>=.25:return q.new_full((q.shape[1],),math.inf)
    gd=d_round/(1-d_round)
    dot=torch.linalg.vector_norm(q,dim=-1)*eligible_k_norm/math.sqrt(q.shape[-1])
    return (2*gd*dot+8*eps*(dot+weights.abs().sum()+1.)).amax(0)


def _peak_margin(score_error,pos,peak):
    # The number of causal positions, NOT future bank length, bounds the
    # normalization error per query. No guard decision sees future keys.
    eps=torch.finfo(peak.dtype).eps
    nr=(pos.to(peak.dtype)+8)*eps
    gn=torch.where(nr<.25,nr/(1-nr),torch.full_like(nr,math.inf))
    relative=4*gn+4*score_error+64*eps
    return peak*relative


class _BankTiles(torch.autograd.Function):
    @staticmethod
    def forward(ctx,q,k,v,weights,pos,qid,prev,kid,kprev,successors,regular,source,source_rows,labels,summary_rows,t,poll):
        _math_policy(q)
        with torch.autocast("cpu",enabled=False):
            return _BankTiles._forward(ctx,q,k,v,weights,pos,qid,prev,kid,kprev,successors,regular,source,source_rows,labels,summary_rows,t,poll)

    @staticmethod
    def _forward(ctx,q,k,v,weights,pos,qid,prev,kid,kprev,successors,regular,source,source_rows,labels,summary_rows,t,poll):
        H,Q,D=q.shape;N=k.size(1)
        # Exact global softmax max/sum, with an explicit observed-valid bit
        # rather than treating a genuinely nonfinite valid score as empty.
        m=q.new_full((H,Q),-math.inf);s=q.new_zeros((H,Q))
        seen=pos.new_zeros((Q,),dtype=torch.bool)
        selected_count=pos.new_zeros(Q)
        k_norm=q.new_zeros((H,Q))
        summary=labels is not None
        for lo,hi in _ranges(N,t):
            if poll is not None:poll()
            meta=_tile_meta(pos,qid,prev,kid,kprev,regular,source,source_rows,lo,hi)
            z=_score(q,k[:,lo:hi,:],weights,meta)
            if summary:selected_count+=meta[1].sum(-1)
            kn=torch.linalg.vector_norm(k[:,lo:hi,:],dim=-1)
            # Guard EVERY causal/eligible read, including unlabeled latent
            # hops and no-source fallback. Future/ineligible keys cannot
            # influence the guard. Largest intermediate remains [H,Q,T].
            visible_norm=kn[:,None,:].expand(-1,Q,-1).masked_fill(~meta[1][None,:,:],0.)
            k_norm=torch.maximum(k_norm,visible_norm.amax(-1))
            new_seen=seen|meta[1].any(-1)
            hi_m=torch.maximum(m,z.amax(-1))
            safe=torch.where(new_seen[None,:],hi_m,torch.zeros_like(hi_m))
            old_factor=torch.where(seen[None,:],(m-safe).exp(),torch.zeros_like(m))
            s=s*old_factor+(z-safe[:,:,None]).exp().sum(-1)
            m=hi_m;seen=new_seen
        score_error=_score_error(q,weights,k_norm)
        ill_conditioned=seen & ((score_error>SCORE_ERROR_BUDGET) | ~torch.isfinite(score_error))
        if bool(ill_conditioned.any()):raise ScoreDomainError(int(ill_conditioned.sum()),Q)
        m=torch.where(seen[None,:],m,torch.zeros_like(m))
        inv=torch.where(seen[None,:],s.reciprocal(),torch.ones_like(s))
        aggregate=torch.zeros_like(q)
        peak=q.new_zeros(Q);arg=pos.new_zeros(Q);entropy=q.new_zeros(Q);copied=q.new_zeros(Q)
        greatest=q.new_full((Q,),-math.inf);runner=greatest.clone()
        for lo,hi in _ranges(N,t):
            if poll is not None:poll()
            meta=_tile_meta(pos,qid,prev,kid,kprev,regular,source,source_rows,lo,hi)
            p=_prob(_score(q,k[:,lo:hi,:],weights,meta),m,inv)
            aggregate+=torch.matmul(p,v[:,lo:hi,:])
            if summary:
                pp=p.mean(0)
                val,idx=pp.max(-1)
                top2=pp.topk(min(2,hi-lo),dim=-1).values
                second=top2[:,1] if hi-lo>1 else pp.new_full((Q,),-math.inf)
                top=torch.stack((greatest,runner,top2[:,0],second),-1).topk(2,-1).values
                greatest,runner=top[:,0],top[:,1]
                # torch.max(dim) gives its entire gradient to the FIRST
                # equal maximum. Strict > across tiles preserves that tie.
                better=val>peak
                peak=torch.where(better,val,peak);arg=torch.where(better,idx+lo,arg)
                entropy-=(pp*pp.clamp_min(EPS).log()).sum(-1)
                copied+=(pp*(successors[None,lo:hi]==labels[:,None])).sum(-1)
        if summary:
            # Scalar max values are continuous; their selected subgradient is
            # not. Quantitatively tiny rounding can choose a different index.
            # Guard BEFORE any VJP; only the full ORIGINAL dense query chunk
            # may safely resolve an ambiguous native tie.
            margin=_peak_margin(score_error,pos,peak)
            ambiguous=summary_rows & selected_count.gt(1) & (((peak-runner)<=margin) | ~torch.isfinite(margin) | ~torch.isfinite(peak) | ~torch.isfinite(runner))
            if bool(ambiguous.any()):raise AmbiguousPeakError(int(ambiguous.sum()),Q)
            peak=peak.masked_fill(~summary_rows,0.)
            entropy=entropy.masked_fill(~summary_rows,0.)
            copied=copied.masked_fill(~summary_rows,0.)
        ctx.save_for_backward(q,k,v,weights,pos,qid,prev,kid,kprev,successors,regular,source,source_rows,labels,summary_rows,m,inv,arg)
        ctx.t=t;ctx.poll=poll;ctx.set_materialize_grads(False)
        return aggregate,peak,entropy,copied

    @staticmethod
    @once_differentiable
    def backward(ctx,ga,gpeak,gentropy,gcopied):
        q,k,v,weights,pos,qid,prev,kid,kprev,successors,regular,source,source_rows,labels,summary_rows,m,inv,arg=ctx.saved_tensors
        _math_policy(q)
        with torch.autocast("cpu",enabled=False):
            return _BankTiles._vjp(ctx,q,k,v,weights,pos,qid,prev,kid,kprev,successors,regular,source,source_rows,labels,summary_rows,m,inv,arg,
                                   ga,gpeak,gentropy,gcopied)

    @staticmethod
    def _vjp(ctx,q,k,v,weights,pos,qid,prev,kid,kprev,successors,regular,source,source_rows,labels,summary_rows,m,inv,arg,
             ga,gpeak,gentropy,gcopied):
        H,Q,D=q.shape;N=k.size(1);scale=math.sqrt(D)
        summary=labels is not None
        if summary:
            if gpeak is not None:gpeak=gpeak.masked_fill(~summary_rows,0.)
            if gentropy is not None:gentropy=gentropy.masked_fill(~summary_rows,0.)
            if gcopied is not None:gcopied=gcopied.masked_fill(~summary_rows,0.)
        def tile(lo,hi):
            meta=_tile_meta(pos,qid,prev,kid,kprev,regular,source,source_rows,lo,hi)
            p=_prob(_score(q,k[:,lo:hi,:],weights,meta),m,inv)
            gp=q.new_zeros((H,Q,hi-lo)) if ga is None else torch.matmul(ga,v[:,lo:hi,:].transpose(-1,-2))
            if summary and (gpeak is not None or gentropy is not None or gcopied is not None):
                pp=p.mean(0);gpp=q.new_zeros((Q,hi-lo))
                if gpeak is not None:gpp+=gpeak[:,None]*(meta[0][None,:]==arg[:,None])
                if gentropy is not None:
                    # d[-p*log(max(p,eps))] = -log(max(p,eps))-I(p>=eps),
                    # including PyTorch's clamp boundary derivative.
                    gpp+=gentropy[:,None]*(-pp.clamp_min(EPS).log()-pp.ge(EPS).to(pp.dtype))
                if gcopied is not None:gpp+=gcopied[:,None]*(successors[None,lo:hi]==labels[:,None])
                gp+=gpp[None,:,:]/H
            # Mask BEFORE the global VJP reduction. A causally forbidden
            # finite huge value can overflow ga·V, and 0*inf is NaN rather
            # than a zero softmax adjoint. Never let a hidden tail matter.
            gp=gp.masked_fill(~meta[1][None,:,:],0.)
            if not bool(torch.isfinite(gp).all()):raise NonfiniteBankVJP("Nonfinite visible BankTiles probability adjoint")
            return meta,p,gp
        # Exact softmax VJP dS = p*(dP - sum_all(p*dP)). Stream
        # the full reduction first; no per-tile independent normalization.
        mu=q.new_zeros((H,Q))
        for lo,hi in _ranges(N,ctx.t):
            if ctx.poll is not None:ctx.poll()
            _,p,gp=tile(lo,hi)
            mu+=(p*gp).sum(-1)
        if not bool(torch.isfinite(mu).all()):raise NonfiniteBankVJP("Nonfinite BankTiles global adjoint")
        gq=torch.zeros_like(q) if ctx.needs_input_grad[0] else None
        gk=torch.zeros_like(k) if ctx.needs_input_grad[1] else None
        gv=torch.zeros_like(v) if ga is not None and ctx.needs_input_grad[2] else None
        gw=torch.zeros_like(weights) if ctx.needs_input_grad[3] else None
        for lo,hi in _ranges(N,ctx.t):
            if ctx.poll is not None:ctx.poll()
            meta,p,gp=tile(lo,hi)
            ds=p*(gp-mu[:,:,None])
            if gq is not None:gq+=torch.matmul(ds,k[:,lo:hi,:])/scale
            if gk is not None:
                kg=torch.matmul(ds.transpose(-1,-2),q)/scale
                if not bool(torch.isfinite(kg).all()):raise NonfiniteBankVJP("Nonfinite BankTiles key gradient")
                gk[:,lo:hi,:].copy_(kg)
            if gv is not None:
                vg=torch.matmul(p.transpose(-1,-2),ga)
                if not bool(torch.isfinite(vg).all()):raise NonfiniteBankVJP("Nonfinite BankTiles value gradient")
                gv[:,lo:hi,:].copy_(vg)
            if gw is not None:
                db=ds.sum(0)
                gw[0]+=(db*meta[2]).sum()
                gw[1]+=(db*meta[3]).sum()
        if any(x is not None and not bool(torch.isfinite(x).all()) for x in (gq,gw)):
            raise NonfiniteBankVJP("Nonfinite BankTiles returned gradient")
        return gq,gk,gv,gw,None,None,None,None,None,None,None,None,None,None,None,None,None


def read_tiles(q,k,v,weights,pos,qid,prev,kid,kprev,successors,regular,source,source_rows,labels=None,*,tile=512,poll=None,summary_rows=None):
    """One exact global associative read with optional reduced pointer details.

    q,k,v are [H,Q,D]/[H,N,D], [H,N,D]. weights are the already softplus'ed
    lexical unigram / bigram biases (2 scalars), position = first forbidden
    transition index. Source_rows chooses one of two explicit eligibility masks
    per query. Labels only enter copied output, never query/aggregate/peak/entropy.
    """
    _math_policy(q)
    if torch.is_autocast_enabled("cpu"):raise ValueError("BankTiles v1 forward requires explicit non-AMP CPU")
    if type(tile) is not int or not 1<=tile<=4096:raise ValueError("BankTiles tile 1..4096")
    if q.ndim!=3 or k.ndim!=3 or v.shape!=k.shape or min(*q.shape,k.size(1))<1 or (k.size(0),k.size(2))!=(q.size(0),q.size(2)):
        raise ValueError("Invalid bank/query geometry")
    if q.dtype not in (torch.float32,torch.float64) or any(t.dtype!=q.dtype or t.device!=q.device for t in (k,v,weights)) or weights.shape!=(2,):
        raise ValueError("Expected matched CPU FP32/FP64 query, bank, bias")
    Q,N=q.size(1),k.size(1)
    for x,n,dtype in ((pos,Q,torch.long),(qid,Q,torch.long),(prev,Q,torch.long),(kid,N,torch.long),
                      (kprev,N,torch.long),(successors,N,torch.long),(regular,N,torch.bool),
                      (source,N,torch.bool),(source_rows,Q,torch.bool)):
        if x.device!=q.device or x.shape!=(n,) or x.dtype!=dtype:raise ValueError("Invalid bank metadata")
    if pos.min()<0 or pos.max()>N:raise ValueError("Invalid causal query position")
    if labels is not None and (labels.device!=q.device or labels.shape!=(Q,) or labels.dtype!=torch.long):
        raise ValueError("Invalid target label vector")
    if labels is not None and summary_rows is None:summary_rows=torch.ones_like(pos,dtype=torch.bool)
    if summary_rows is not None and (labels is None or summary_rows.device!=q.device or summary_rows.shape!=(Q,) or summary_rows.dtype!=torch.bool):
        raise ValueError("Summary row mask requires explicit labels and boolean query vector")
    if poll is not None and not callable(poll):raise ValueError("poll must be callable")
    return _BankTiles.apply(q,k,v,weights,pos,qid,prev,kid,kprev,successors,regular,source,source_rows,labels,summary_rows,tile,poll)


def _prefix_count(valid,positions):
    # Number of eligible transitions j strictly less than each query position.
    return F.pad(valid.long().cumsum(0),(1,0)).index_select(0,positions)[:,None]


def rows_tiled(head,hidden,ids,positions,labels,bank,*,tile,poll=None):
    """Canonical train-only NexusHead rows, reduced pointer mass instead of QxN."""
    from nexus import head as head_source
    from nexus.head import NexusHead,Memory,norm,ordinary,LEGACY_READER,SOURCE_READER
    _verify_source(head_source);_math_policy(hidden)
    if type(head) is not NexusHead or head.answerability is not None or hidden.dtype!=torch.float32 or torch.is_autocast_enabled("cpu"):
        raise ValueError("BankTiles v1 needs canonical CPU FP32 NexusHead without status head")
    if head.copy_policy not in ("all","source") or head.reader_policy not in (LEGACY_READER,SOURCE_READER):
        raise ValueError("Unexpected reader/copy profile")
    if head.reader_policy==SOURCE_READER and head.copy_policy!="source":raise ValueError("Source-first needs source copy")
    if (type(bank) is not Memory or ids.ndim!=1 or hidden.ndim!=2 or hidden.shape!=(len(ids),head.cfg.width) or ids.dtype!=torch.long or ids.device!=hidden.device or
        positions.ndim!=1 or positions.numel()<1 or positions.dtype!=torch.long or positions.device!=hidden.device or
        positions.min()<0 or positions.max()>=len(ids) or labels is None or labels.shape!=positions.shape or
        labels.dtype!=torch.long or labels.device!=hidden.device or labels.min()<0 or labels.max()>=head.cfg.vocab or
        bank.keys.shape!=(head.cfg.heads,len(ids)-1,head.cfg.head_dim) or bank.values.shape!=bank.keys.shape or
        bank.keys.dtype!=torch.float32 or bank.values.dtype!=torch.float32 or bank.keys.device!=hidden.device or bank.values.device!=hidden.device or
        bank.successors.shape!=(len(ids)-1,) or bank.successors.device!=hidden.device or bank.successors.dtype!=torch.long):
        raise ValueError("Invalid canonical training row or bank geometry/target labels")
    depth=head.refine_steps
    if type(depth) is not int or not 0<=depth<=head.refine_limit:raise ValueError("Invalid refinement")
    h=hidden.index_select(0,positions).float()
    if bank.successors.numel()==0:
        return h,h.new_zeros((len(h),1)),h.new_zeros((len(h),1))
    qid=ids[positions];prev=ids[(positions-1).clamp_min(0)].masked_fill(positions.eq(0),-1)
    copy_valid=bank.valid if bank.valid is not None else ordinary(bank.successors)
    if head.copy_policy=="source" and bank.valid is None:raise ValueError("Source copy needs exact role eligibility")
    if head.copy_policy=="source":
        regular=bank.read_valid if bank.read_valid is not None else ordinary(bank.successors)
    else:regular=copy_valid
    counts=_prefix_count(copy_valid,positions)
    copy_exists=counts.gt(0)
    source_first=head.copy_policy=="source" and head.reader_policy==SOURCE_READER
    source_rows=copy_exists[:,0] if source_first else torch.zeros_like(positions,dtype=torch.bool)
    exists=torch.where(source_rows[:,None],counts,_prefix_count(regular,positions)).gt(0)
    same_pointer=(head.copy_policy=="all" or source_first)
    nh=norm(h)
    if depth:
        initial_state=head.state(nh).float();z=initial_state
    initial=head.query(nh).float();delta=torch.zeros_like(initial)
    weights=F.softplus(head.match)
    def read(q,regular,selection,summary):
        agg,peak,entropy,copied=read_tiles(q,bank.keys,bank.values,weights,positions,qid,prev,bank.key_ids,
            bank.prev_ids,bank.successors,regular,copy_valid,selection,labels if summary else None,tile=tile,poll=poll,
            summary_rows=copy_exists[:,0] if summary else None)
        return agg.transpose(0,1).reshape(len(h),head.cfg.inner),peak[:,None],entropy[:,None],copied[:,None]
    for i in range(max(1,depth)):
        q=(initial+delta).reshape(len(h),head.cfg.heads,head.cfg.head_dim).transpose(0,1)
        aggregate,peak,entropy,copied=read(q,regular,source_rows,same_pointer and i==max(1,depth)-1)
        if depth:
            update=head.update(torch.cat((norm(z),aggregate),-1))
            delta=torch.tanh(update.float()+head.hop[i])
            z=z+0.5*delta*exists
    output_state=z-initial_state if depth else aggregate
    modified=h+head.output(output_state).float()*exists
    if head.copy_policy=="source":
        if source_first:
            # Absent-source rows may use ordinary memory for latent read but
            # they have exactly zero pointer aggregate and pointer summaries.
            aggregate=torch.where(copy_exists,aggregate,torch.zeros_like(aggregate))
            peak=torch.where(copy_exists,peak,torch.zeros_like(peak))
            entropy=torch.where(copy_exists,entropy,torch.zeros_like(entropy))
            copied=torch.where(copy_exists,copied,torch.zeros_like(copied))
        else:
            # Legacy mixed reader's pointer independently softmaxes final q
            # against the source-only mask, never the ordinary-reader mask.
            aggregate,peak,entropy,copied=read(q,copy_valid,torch.zeros_like(source_rows),True)
        count=counts.clamp_min(1).float()
        peak=torch.log1p(peak*count)
        entropy=(count.log()-entropy).clamp_min(0.)
    gate_logits=head.copy_gate(torch.cat((nh,aggregate,peak,entropy),-1)).float()
    gate=torch.sigmoid(gate_logits).clamp_max(.98)*copy_exists
    return modified,copied,gate


class HeadViewBankTiles:
    """One-call loss view; dense tied vocabulary path and other model ops unchanged."""
    def __init__(self,head,tile,poll,ambiguity,usage):
        if ambiguity not in ("reject","dense-fallback") or (usage is not None and type(usage) is not Usage) or (ambiguity=="dense-fallback" and usage is None):
            raise ValueError("Explicit BankTiles ambiguity policy; dense fallback requires a Usage receipt")
        self._head=head;self._tile=tile;self._poll=poll;self._ambiguity=ambiguity;self._usage=usage
    def __getattr__(self,key):return getattr(self._head,key)
    def loss_projected(self,all_hidden,ids,positions,labels,bank,project,anchor=.08):
        ambiguity=None
        try:h,copied,gate=rows_tiled(self._head,all_hidden,ids,positions,labels,bank,tile=self._tile,poll=self._poll)
        except BankTilesRefusal as exc:ambiguity=(type(exc),exc.rows,exc.queries)
        # Exit exception scope before dense fallback: no traceback retains a
        # partial tiled forward graph, no backward/optimizer has run.
        if ambiguity is not None:
            if self._usage is not None:
                if ambiguity[0] is AmbiguousPeakError:self._usage.ambiguous_rows+=ambiguity[1]
                else:self._usage.conditioning_rows+=ambiguity[1]
                if self._ambiguity=="reject":self._usage.rejected_calls+=1
            if self._ambiguity=="reject":raise ambiguity[0](*ambiguity[1:])
            if self._poll is not None:self._poll()
            if self._usage is not None:self._usage.fallback_calls+=1
            return self._head.loss_projected(all_hidden,ids,positions,labels,bank,project,anchor)
        if self._usage is not None:self._usage.tiled_calls+=1
        logp=project(h).float().log_softmax(-1)
        gen=logp.gather(1,labels[:,None])
        tiny=torch.finfo(torch.float32).tiny
        log_copy=(gate.clamp_min(tiny).log()+copied.clamp_min(tiny).log()).masked_fill((gate==0)|(copied==0),-torch.inf)
        loss=-torch.logaddexp(gen+torch.log1p(-gate),log_copy).sum()
        if anchor:
            with torch.no_grad():old=project(all_hidden[positions].float()).float().softmax(-1)
            loss=loss+anchor*F.kl_div(logp,old,reduction="sum")
        return loss


def optimize_step_banktiles(base,head,optimizer,rows,device,execution,stop=None,*,tile=512,ambiguity="reject",usage=None,**kwargs):
    """Separate research backend: exact baseline head loss only, no StripeCE or aux."""
    from nexus import engine,base as frozen,head as head_source
    from nexus.head import NexusHead
    for module in (engine,frozen,head_source):_verify_source(module)
    if (device!="cpu" or type(head) is not NexusHead or head.answerability is not None or
        execution is None or execution.head_precision!="fp32" or torch.is_autocast_enabled("cpu") or
        any(getattr(execution,k,0) for k in ("teacher_weight","status_weight","counterfactual_weight","depth_weight","retrieval_weight"))):
        raise ValueError("BankTiles v1 CPU FP32 canonical baseline-only; no auxiliary full distributions or combined backend")
    if type(tile) is not int or not 1<=tile<=4096:raise ValueError("BankTiles tile 1..4096")
    any_head=next(head.parameters())
    _math_policy(any_head)
    if any(p.dtype!=torch.float32 or p.device.type!="cpu" for p in head.parameters()):raise ValueError("Expected CPU FP32 head")
    if ambiguity not in ("reject","dense-fallback") or (usage is not None and type(usage) is not Usage) or (ambiguity=="dense-fallback" and usage is None):
        raise ValueError("Explicit BankTiles ambiguity policy; dense fallback requires a Usage receipt")
    poll=(lambda:engine.check_stop(stop)) if stop is not None else None
    rng=torch.get_rng_state()
    try:return engine.optimize_step(base,HeadViewBankTiles(head,tile,poll,ambiguity,usage),optimizer,rows,device,execution,stop,**kwargs)
    except (BankTilesRefusal,NonfiniteBankVJP,engine.StepCancelled):
        # Earlier query chunks might have accumulated partial gradients, but
        # existing engine updates only after the whole logical batch succeeds.
        optimizer.zero_grad(set_to_none=True)
        torch.set_rng_state(rng)
        raise

"""Nexus: causal associative memory and shared latent refinement on a frozen LM.

No targets enter the reader. A transition indexed j has key h[j], value h[j+1]
and token ids[j+1]. It is visible only to queries i >= j+1. Copy probability
is mixed with the vocabulary distribution, not added as unconstrained logits.
"""
from dataclasses import dataclass
import math
import torch
from torch import nn
import torch.nn.functional as F

SPECIAL = (7374, 7375, 7376, 30000, 30001, 30002)
ARCH = "nexus-transition-refiner-v1"
LEGACY_READER="mixed-v1"
SOURCE_READER="source-first-v1"
READER_POLICIES=(LEGACY_READER,SOURCE_READER)


@dataclass(frozen=True)
class Config:
    width: int = 768
    heads: int = 4
    head_dim: int = 64
    iterations: int = 2
    vocab: int = 30003
    context: int = 16384

    @property
    def inner(self):
        return self.heads * self.head_dim


def norm(x):
    return F.rms_norm(x, (x.shape[-1],), eps=1e-6)


def ordinary(ids):
    mask = torch.ones_like(ids, dtype=torch.bool)
    for token in SPECIAL:
        mask = mask & ids.ne(token)
    return mask


@dataclass
class Memory:
    keys: torch.Tensor       # [heads, transitions, head_dim]
    values: torch.Tensor     # [heads, transitions, head_dim]
    key_ids: torch.Tensor    # [transitions]
    prev_ids: torch.Tensor   # [transitions]
    successors: torch.Tensor # [transitions]
    valid: torch.Tensor | None = None  # optional precomputed copy eligibility
    read_valid: torch.Tensor | None = None  # optional ordinary-token eligibility


class NexusHead(nn.Module):
    def __init__(self, cfg=Config(), copy_policy="all", refine_steps=None, answerability=False, reader_policy=LEGACY_READER):
        super().__init__()
        self.cfg = cfg
        if copy_policy not in ("all","source"):
            raise ValueError("Invalid copy policy")
        self.copy_policy=copy_policy
        if reader_policy not in READER_POLICIES or (reader_policy==SOURCE_READER and copy_policy!="source"):
            raise ValueError("Source-first latent reader requires explicit source-copy policy")
        self.reader_policy=reader_policy
        self.refine_limit=cfg.iterations if refine_steps is None else refine_steps
        if type(self.refine_limit) is not int or not 0<=self.refine_limit<=min(2,cfg.iterations):
            raise ValueError("Invalid refinement budget")
        self.set_refine_steps(self.refine_limit)
        d, w = cfg.width, cfg.inner
        self.key = nn.Linear(d, w, bias=False)
        self.value = nn.Linear(d, w, bias=False)
        self.query = nn.Linear(d, w, bias=False)
        self.state = nn.Linear(d, w, bias=False)
        self.update = nn.Sequential(nn.Linear(2*w, 2*w), nn.SiLU(), nn.Linear(2*w, w))
        self.output = nn.Linear(w, d, bias=False)
        self.copy_gate = nn.Linear(d + w + 2, 1)
        self.match = nn.Parameter(torch.tensor([0.75, 0.75]))
        self.hop = nn.Parameter(torch.zeros(cfg.iterations, w))
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.copy_gate.weight)
        nn.init.constant_(self.copy_gate.bias, -5.)
        if type(answerability) is not bool or (answerability and copy_policy!="source"):
            raise ValueError("Answerability diagnostic requires explicit source policy")
        self.answerability=nn.Linear(d+4,3) if answerability else None
        if self.answerability is not None:
            # Uniform untrained prior. Diagnostic never steers token selection.
            nn.init.zeros_(self.answerability.weight);nn.init.zeros_(self.answerability.bias)

    def set_refine_steps(self,steps):
        if type(steps) is not int or not 0<=steps<=self.refine_limit:
            raise ValueError("Refinement exceeds declared/trained maximum")
        self.refine_steps=steps

    def project_normalized(self, layer, h):
        return layer(h).reshape(-1, self.cfg.heads, self.cfg.head_dim).transpose(0, 1)

    def proj(self, layer, h):
        return self.project_normalized(layer,norm(h.float()))

    def eligible(self,ids,ordinary_mask=None):
        valid=ordinary(ids) if ordinary_mask is None else ordinary_mask
        if self.copy_policy=="source":
            # Canonical prompt: BOS, optional CONTEXT, source, END, USER,
            # question, END, ASSISTANT. Once the source closes, later text
            # never becomes a source even if the generated token is CONTEXT.
            valid=valid & ids.eq(30002).cumsum(0).eq(1) & ids.eq(7376).cumsum(0).eq(0)
        return valid

    def transitions(self, hidden, ids):
        if hidden.ndim != 2 or hidden.shape != (len(ids), self.cfg.width):
            raise ValueError("Bad memory input")
        if ids.ndim != 1 or len(ids) == 0:
            raise ValueError("Empty memory")
        normalized = norm(hidden.float())
        keys = self.project_normalized(self.key,normalized[:-1]).float()
        values = self.project_normalized(self.value,normalized[1:]).float()
        before = F.pad(ids[:-2], (1, 0), value=-1) if len(ids)>1 else ids[:0]
        ordinary_mask=ordinary(ids)
        return Memory(keys,values,ids[:-1],before,ids[1:],self.eligible(ids,ordinary_mask)[1:],ordinary_mask[1:])

    def read(self, h, q_ids, prev_ids, bank, allowed, normalized=None, no_copy=False, capture_scores=False, log_pointer=False, refine_depth=None):
        """Refine query with bounded shared-weight hops and read probability."""
        n = len(h)
        depth=self.refine_steps if refine_depth is None else refine_depth
        if type(depth) is not int or not 0<=depth<=self.refine_limit:
            raise ValueError("Refinement exceeds declared/trained maximum")
        if self.reader_policy not in READER_POLICIES or (self.reader_policy==SOURCE_READER and self.copy_policy!="source"):
            raise ValueError("Invalid latent reader runtime profile")
        if allowed.shape != (n, bank.successors.numel()):
            raise ValueError("Bad causal mask")
        h = h.float()
        if log_pointer and (capture_scores or no_copy):
            raise ValueError("Retention log-pointer is separate from trace/compact read")
        if capture_scores and (self.copy_policy!="source" or no_copy):
            raise ValueError("Retrieval trace requires explicit source reader")
        if no_copy and self.copy_policy!="source":
            raise ValueError("Source-free read optimization requires source-only policy")
        if self.copy_policy=="source":
            if bank.valid is None:
                raise ValueError("Source copy requires role-aware eligibility")
            copy_allowed=None if no_copy else allowed & bank.valid[None,:]
            allowed=allowed & (bank.read_valid if bank.read_valid is not None else ordinary(bank.successors))[None,:]
            if self.reader_policy==SOURCE_READER and not no_copy:
                # Explicit source exists at this query -> latent hops use the
                # same strictly causal source mask as the pointer. No source
                # -> exact legacy ordinary memory, not blanket refusal.
                source_exists=copy_allowed.any(-1,keepdim=True)
                allowed=torch.where(source_exists,copy_allowed,allowed)
        else:
            # Preserve the cached ordinary mask in legacy mode.
            copy_allowed=allowed & (bank.valid if bank.valid is not None else ordinary(bank.successors))[None,:]
            allowed=copy_allowed
        exists = allowed.any(-1, keepdim=True)
        if bank.successors.numel() == 0:
            if log_pointer:return h,h.new_empty((n,0)),h.new_full((n,1),-torch.inf),h.new_zeros((n,1))
            return ((),copy_allowed) if capture_scores else (h,h.new_zeros((n,0)),h.new_zeros((n,1)))
        if normalized is None:
            nh=norm(h)
        else:
            if normalized.shape!=h.shape or normalized.dtype!=torch.float32 or normalized.device!=h.device:
                raise ValueError("Invalid cached normalized query")
            nh=normalized
        if depth:
            initial_state=self.state(nh).float()
            z=initial_state
        lexical = (q_ids[:, None] == bank.key_ids[None, :]) & ordinary(q_ids)[:, None]
        pair = lexical & (prev_ids[:, None] == bank.prev_ids[None, :]) & prev_ids[:, None].ge(0) & ordinary(prev_ids)[:, None]
        bias = lexical.float()*F.softplus(self.match[0]) + pair.float()*F.softplus(self.match[1])
        initial = self.query(nh).float()
        delta = torch.zeros_like(initial)
        trace=[] if capture_scores else None
        # Zero latent iterations still makes one associative read. It bypasses
        # state and tied FFN, directly projecting the aggregate. One/two depth
        # use exactly the legacy update; parameter shapes never change.
        for i in range(max(1,depth)):
            q = (initial + delta).reshape(n, self.cfg.heads, self.cfg.head_dim).transpose(0, 1)
            # Keep compressed inference banks compressed, including at the kernel boundary.
            score_input=q.to(bank.keys.dtype)
            scores = torch.matmul(score_input,bank.keys.transpose(-1,-2)).float()/math.sqrt(self.cfg.head_dim)
            scores = scores + bias[None, :, :]
            if trace is not None:trace.append(scores)
            # Keep genuinely masked positions out even for very negative valid scores.
            masked=scores.masked_fill(~allowed[None],-torch.inf)
            masked=torch.where(exists[None],masked,torch.zeros_like(masked))
            a = masked.softmax(-1) * allowed[None].float()
            aggregate = torch.matmul(a.to(bank.values.dtype),bank.values).float().transpose(0,1).reshape(n,self.cfg.inner)
            # One tied latent block, no replay of the expensive frozen transformer.
            if depth:
                update = self.update(torch.cat((norm(z), aggregate), -1))
                delta = torch.tanh(update.float()+self.hop[i])
                z = z + 0.5 * delta * exists
        if trace is not None:
            # No oracle indices, labels or answerability enter this computation.
            return tuple(trace),copy_allowed
        output_state=z-initial_state if depth else aggregate
        modified=h+self.output(output_state).float()*exists
        # Compact DecodeMemory tracks whether the observed explicit source
        # contains any eligible tokens. When it cannot copy, the regular source
        # gate is identically zero; skip the redundant pointer pass/MLP.
        if no_copy:
            return modified,h.new_zeros((n,0)),h.new_zeros((n,1))
        # The source-restricted pointer is normalized independently of the
        # latent reader; closed/ineligible source positions cannot receive mass.
        copy_exists=exists
        if self.copy_policy=="source":
            if self.reader_policy==SOURCE_READER:
                # The final latent softmax/aggregate ALREADY used the exact
                # pointer mask for source-bearing rows; reuse it, not another
                # score reduction or K/V read. For absent source, zero these
                # pointer-only outputs without touching the latent fallback.
                copy_exists=source_exists
                selected=masked
                a=a.masked_fill(~copy_exists[None],0.)
                aggregate=torch.where(copy_exists,aggregate,torch.zeros_like(aggregate))
            else:
                copy_exists=copy_allowed.any(-1,keepdim=True)
                selected=scores.masked_fill(~copy_allowed[None],-torch.inf)
                selected=torch.where(copy_exists[None],selected,torch.zeros_like(selected))
                a=selected.softmax(-1)*copy_allowed[None].float()
                aggregate=torch.matmul(a.to(bank.values.dtype),bank.values).float().transpose(0,1).reshape(n,self.cfg.inner)
        prob=a.mean(0)
        # The gate sees memory certainty, not the unknown target. In source
        # mode compare concentration against uniform mass for the visible
        # number of eligible positions, rather than raw peak/entropy alone.
        peak = prob.max(-1, keepdim=True).values
        entropy = -(prob * prob.clamp_min(1e-8).log()).sum(-1, keepdim=True)
        if self.copy_policy=="source":
            count=copy_allowed.sum(-1,keepdim=True).clamp_min(1).float()
            peak=torch.log1p(peak*count)
            entropy=(count.log()-entropy).clamp_min(0.)
        gate_logits=self.copy_gate(torch.cat((nh, aggregate, peak, entropy), -1)).float()
        gate = torch.sigmoid(gate_logits).clamp_max(.98) * copy_exists
        if log_pointer:
            # Teacher-only mathematically equivalent log distribution. Start
            # from raw final masked scores, not log of (possibly subnormal or
            # underflowed) FP32 pointer probabilities. All-masked positions
            # are made finite before logsumexp, then strictly masked again.
            mask=copy_allowed[None]
            raw=selected if self.copy_policy=="source" else masked
            log_heads=raw.log_softmax(-1).masked_fill(~mask,0.)
            log_ptr=(torch.logsumexp(log_heads,dim=0)-math.log(self.cfg.heads)).masked_fill(~copy_allowed,-torch.inf)
            log_gate=F.logsigmoid(gate_logits).clamp_max(math.log(.98)).masked_fill(~copy_exists,-torch.inf)
            return modified,log_ptr,log_gate,torch.log1p(-log_gate.exp())
        return modified, prob, gate

    def rows_from_bank(self,hidden,ids,positions,bank,*,log_pointer=False,refine_depth=None):
        # Only completed transitions at or before the query are readable.
        where=torch.arange(len(ids)-1,device=ids.device)
        allowed=where[None,:]<positions[:,None]
        prev=ids[(positions-1).clamp_min(0)].masked_fill(positions.eq(0),-1)
        kwargs={} if refine_depth is None else {"refine_depth":refine_depth}
        return self.read(hidden.index_select(0,positions),ids[positions],prev,bank,allowed,log_pointer=log_pointer,**kwargs)

    def status_logits(self,modified,ptr,source_mask):
        """Observable final-prompt hidden and normalized pointer certainty.

        No raw source count, target, span, class, answer or candidate override.
        Empty/single source remains finite. Logits are diagnostics only.
        """
        if self.answerability is None or self.copy_policy!="source" or ptr.shape!=source_mask.shape or source_mask.dtype!=torch.bool:
            raise ValueError("Invalid source answerability diagnostic")
        n=modified.shape[0];ptr=ptr.float();count=source_mask.sum(-1,keepdim=True).float()
        exists=count.gt(0)
        if ptr.shape[-1]:
            p=ptr.masked_fill(~source_mask,0.)
            top=p.topk(min(2,p.shape[-1]),dim=-1).values
            peak=top[:,:1];second=top[:,1:2] if top.shape[-1]>1 else torch.zeros_like(peak)
            entropy=-(p*p.clamp_min(1e-8).log()).sum(-1,keepdim=True)
        else:
            peak=second=entropy=modified.new_zeros((n,1),dtype=torch.float32)
        choice=count.gt(1.)
        logn=count.clamp_min(2.).log()
        # Uniform attention => zero concentration, certainty and margin at
        # every source length. A single item has no comparative certainty.
        concentration=((peak*count-1.)/(count-1.).clamp_min(1.)).clamp(0.,1.)*choice
        certainty=(1.-entropy/logn).clamp(0.,1.)*choice
        margin=(peak-second)*count;margin=margin/(1.+margin)*choice
        features=torch.cat((norm(modified.float()),exists.float(),concentration,certainty,margin),-1)
        return self.answerability(features).float()

    def status_from_bank(self,hidden,ids,position,bank):
        if position.ndim!=1 or position.numel()!=1 or bank.valid is None:
            raise ValueError("Status diagnostic expects one final prompt query")
        modified,ptr,_=self.rows_from_bank(hidden,ids,position,bank)
        allowed=torch.arange(len(ids)-1,device=ids.device)[None,:]<position[:,None]
        return self.status_logits(modified,ptr,allowed & bank.valid[None,:])

    def retrieval_trace(self,hidden,ids,position,bank):
        """Observable attention trace at one completed prompt position."""
        if position.ndim!=1 or position.numel()!=1:
            raise ValueError("Retrieval trace needs exactly one prompt query")
        where=torch.arange(len(ids)-1,device=ids.device)
        allowed=where[None,:]<position[:,None]
        prev=ids[(position-1).clamp_min(0)].masked_fill(position.eq(0),-1)
        return self.read(hidden.index_select(0,position),ids[position],prev,bank,allowed,capture_scores=True)

    def rows(self, hidden, ids, positions):
        bank=self.transitions(hidden,ids)
        return self.rows_from_bank(hidden,ids,positions,bank),bank.successors

    def mixed_probs(self,modified,ptr,gate,successors,project):
        probs=project(modified).float().softmax(-1)*(1-gate)
        if successors.numel():
            probs.scatter_add_(1,successors[None,:].expand(probs.shape[0],-1),gate*ptr)
        return probs

    def logprobs(self,modified,ptr,gate,successors,project):
        return self.mixed_probs(modified,ptr,gate,successors,project).clamp_min(1e-30).log()

    def loss_projected(self,all_hidden,ids,positions,labels,bank,project,anchor=.08):
        h,ptr,gate=self.rows_from_bank(all_hidden,ids,positions,bank)
        logp=project(h).float().log_softmax(-1)
        gen=logp.gather(1,labels[:,None])
        copied=(ptr*(bank.successors[None,:]==labels[:,None])).sum(-1,keepdim=True)
        # Work in log-space even for a very unlikely generated token.
        # Guard logarithms before masking: 0*infinity would corrupt gradients.
        tiny=torch.finfo(torch.float32).tiny
        log_copy=(gate.clamp_min(tiny).log()+copied.clamp_min(tiny).log()).masked_fill((gate==0)|(copied==0),-torch.inf)
        loss=-torch.logaddexp(gen+torch.log1p(-gate),log_copy).sum()
        if anchor:
            # Local vocabulary-head residual regularizer, NOT a frozen Pilot20
            # teacher. In PEFT mode all_hidden already reflects the current
            # LoRA; the copy mixture is deliberately not included in this term.
            with torch.no_grad():
                old=project(all_hidden[positions].float()).float().softmax(-1)
            loss=loss+anchor*F.kl_div(logp,old,reduction="sum")
        return loss

    def loss_rows(self,all_hidden,ids,positions,labels,project,anchor=.08):
        bank=self.transitions(all_hidden,ids)
        return self.loss_projected(all_hidden,ids,positions,labels,bank,project,anchor)


class DecodeMemory:
    """Preallocated request-local memory; never saved or shared across users."""
    def __init__(self,head,hidden,ids,capacity,storage_dtype=torch.float32,compact=False):
        if not 1 <= len(ids) <= capacity <= head.cfg.context:
            raise ValueError("Invalid memory capacity")
        if storage_dtype not in (torch.float32,torch.bfloat16) or ids.dtype!=torch.long or ids.ndim!=1 or hidden.device!=ids.device or hidden.shape!=(len(ids),head.cfg.width):
            raise ValueError("Invalid memory storage/shape/device")
        self.head = head
        self.compact=bool(compact)
        self._generated=False
        self._copy_possible=True
        self.capacity = capacity
        self.length = len(ids)
        self.ids = ids.new_empty(capacity)
        self.ids[:self.length].copy_(ids)
        h = hidden.float()
        self.latest = h[-1:].clone()
        bank = head.transitions(h, ids)
        shape = (head.cfg.heads, capacity-1, head.cfg.head_dim)
        self.keys=h.new_empty(shape,dtype=storage_dtype)
        self.values=h.new_empty(shape,dtype=storage_dtype)
        self.valid=ids.new_empty((capacity-1,),dtype=torch.bool)
        self.read_valid=ids.new_empty((capacity-1,),dtype=torch.bool)
        self.previous_ids=ids.new_empty((capacity-1,))
        self.keys[:,:self.length-1].copy_(bank.keys)
        self.values[:,:self.length-1].copy_(bank.values)
        self.valid[:self.length-1].copy_(bank.valid)
        self.read_valid[:self.length-1].copy_(bank.read_valid)
        self.previous_ids[:self.length-1].copy_(bank.prev_ids)
        if self.compact:
            self.latest_norm=norm(self.latest)
            self.latest_key=self.head.project_normalized(self.head.key,self.latest_norm).to(storage_dtype)
            if self.head.copy_policy=="source":
                self._context_count=ids.eq(30002).sum()
                self._end_count=ids.eq(7376).sum()
                self._copy_possible=bool(bank.valid.any().item())
        else:
            self.latest_norm=self.latest_key=None

    def append(self, hidden, token):
        if self.length >= self.capacity or hidden.shape != self.latest.shape or hidden.device!=self.latest.device or type(token) is not int or not 0<=token<self.head.cfg.vocab:
            raise ValueError("Invalid incremental memory append")
        j = self.length - 1
        if self.compact:
            current_norm=norm(hidden.float())
            self.keys[:,j:j+1].copy_(self.latest_key)
            self.values[:,j:j+1].copy_(self.head.project_normalized(self.head.value,current_norm))
            self.latest_norm=current_norm
            self.latest_key=self.head.project_normalized(self.head.key,current_norm).to(self.keys.dtype)
        else:
            self.keys[:,j:j+1].copy_(self.head.proj(self.head.key, self.latest))
            self.values[:,j:j+1].copy_(self.head.proj(self.head.value, hidden))
        self.ids[self.length] = token
        self.previous_ids[j] = self.ids[j-1] if j else -1
        self.read_valid[j]=token not in SPECIAL
        self.valid[j] = self.head.copy_policy=="all" and token not in SPECIAL
        self.latest = hidden.float().clone()
        self._generated=True
        self.length += 1

    def append_chunk(self,hidden,ids):
        """Add a complete observed segment, without retaining full-document hidden states."""
        if self._generated and self.head.copy_policy=="source":
            raise ValueError("Source prefill chunks cannot follow generated continuation")
        if ids.ndim!=1 or ids.dtype!=torch.long or hidden.ndim!=2 or hidden.shape!=(len(ids),self.head.cfg.width) or not len(ids):
            raise ValueError("Invalid memory segment")
        old=self.length
        end=old+len(ids)
        if end>self.capacity or ids.device!=self.ids.device or hidden.device!=self.latest.device:
            raise ValueError("Memory segment capacity/device mismatch")
        start=old-1
        finish=end-1
        # The boundary transition uses the real preceding observed token.
        self.ids[old:end].copy_(ids)
        if self.compact:
            # One norm for the newly observed segment, no concat of previous
            # hidden vector and no repeated projection of boundary key.
            normalized=norm(hidden.float())
            self.keys[:,start:start+1].copy_(self.latest_key)
            if finish>start+1:
                self.keys[:,start+1:finish].copy_(self.head.project_normalized(self.head.key,normalized[:-1]))
            self.values[:,start:finish].copy_(self.head.project_normalized(self.head.value,normalized))
            self.latest_norm=normalized[-1:].clone()
            self.latest_key=self.head.project_normalized(self.head.key,self.latest_norm).to(self.keys.dtype)
            valid=ordinary(ids)
        else:
            combined=torch.cat((self.latest,hidden.float()),0)
            bank=self.head.transitions(combined,self.ids[start:end])
            self.keys[:,start:finish].copy_(bank.keys)
            self.values[:,start:finish].copy_(bank.values)
            valid=bank.read_valid
        self.read_valid[start:finish].copy_(valid)
        if self.head.copy_policy=="source":
            if self.compact:
                # Carry only control-token counts across source prefill
                # segments. No repeated cumsum over the entire 16K request.
                ctx=ids.eq(30002).cumsum(0)+self._context_count
                ends=ids.eq(7376).cumsum(0)+self._end_count
                eligible=valid & ctx.eq(1) & ends.eq(0)
                self.valid[start:finish].copy_(eligible)
                if not self._copy_possible:
                    # At most once per prefill segment, never per token.
                    self._copy_possible=bool(eligible.any().item())
                self._context_count=ctx[-1].clone()
                self._end_count=ends[-1].clone()
            else:
                self.valid[start:finish].copy_(self.head.eligible(self.ids[:end])[old:end])
        else:
            self.valid[start:finish].copy_(valid)
        if start:
            self.previous_ids[start:finish].copy_(self.ids[start-1:finish-1])
        else:
            self.previous_ids[start:finish].copy_(F.pad(self.ids[:finish-1],(1,0),value=-1))
        self.latest=hidden[-1:].float().clone()
        self.length=end

    def source_status(self):
        """Only final observed prompt, never generated text or a new request."""
        if self._generated or self.head.answerability is None or self.head.copy_policy!="source":
            raise ValueError("Status diagnostic is available only at prefill of a status adapter")
        n=self.length;ids=self.ids[:n]
        bank=Memory(self.keys[:,:n-1],self.values[:,:n-1],ids[:-1],self.previous_ids[:n-1],ids[1:],self.valid[:n-1],self.read_valid[:n-1])
        prev=ids[-2:-1] if n>1 else ids.new_full((1,),-1)
        allowed=torch.ones((1,n-1),dtype=torch.bool,device=ids.device)
        modified,ptr,_=self.head.read(self.latest,ids[-1:],prev,bank,allowed,self.latest_norm)
        return self.head.status_logits(modified,ptr,allowed & bank.valid[None,:])

    def probabilities(self,project):
        n = self.length
        ids = self.ids[:n]
        bank=Memory(self.keys[:,:n-1],self.values[:,:n-1],ids[:-1],
                    self.previous_ids[:n-1],ids[1:],self.valid[:n-1],self.read_valid[:n-1])
        prev = ids[-2:-1] if n>1 else ids.new_full((1,),-1)
        allowed = torch.ones((1,n-1),dtype=torch.bool,device=ids.device)
        no_copy=self.compact and self.head.copy_policy=="source" and not self._copy_possible
        h, ptr, gate = self.head.read(self.latest,ids[-1:],prev,bank,allowed,self.latest_norm,no_copy=no_copy)
        if no_copy:
            return project(h).float().softmax(-1)
        return self.head.mixed_probs(h,ptr,gate,bank.successors,project)

    def predict(self,project):
        return self.probabilities(project).clamp_min(1e-30).log()

    def next_token(self,project,forbidden=()):
        probs=self.probabilities(project)
        if forbidden:
            # Structural frame tokens are not assistant text. Leave EOS/EOT
            # unmasked; only Nexus chat requests this inference policy.
            invalid=[t for t in forbidden if 0<=t<probs.shape[-1]]
            if invalid:probs[...,invalid]=-torch.inf
        return probs.argmax(-1)

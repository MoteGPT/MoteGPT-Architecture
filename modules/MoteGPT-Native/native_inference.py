"""Maintained inference entry points for the source catalogue.

Historical model.py and V2/V2.5 paths remain untouched for their SHA-pinned
reproduction contracts. This module adds inference-only cache ownership,
portable ring storage, and a last-token projection path. No weight format or
training equation is changed.
"""
from __future__ import annotations

import math
import weakref
from itertools import chain
from contextlib import nullcontext

import torch
import torch.nn.functional as F

from model import Nano1M as HistoricalNano1M, apply_rope, rms_norm
from v2.incremental import RequestKV as HistoricalRequestKV


def _inference_only(model):
    if model.training or torch.is_grad_enabled():
        raise RuntimeError("Cache inference requires eval() and no_grad/inference_mode")


def _precision_signature(weight):
    device = weight.device
    enabled = torch.is_autocast_enabled(device.type)
    return (device, weight.dtype, enabled,
            torch.get_autocast_dtype(device.type) if enabled else None)


def _model_signature(model, base, extra=()):
    """Cheap metadata-only check for ordinary PyTorch parameter mutations.

    Requests assume exclusive read-only model ownership. Parameter versions
    detect optimizer / load_state_dict / normal in-place changes; identity and
    data pointer detect replacement/migration. Deliberate .data writes and a
    concurrent mutation racing a step cannot be made safe by metadata checks.
    """
    tensors = []
    try:
        for t in chain(model.parameters(), model.buffers()):
            tensors.append((id(t), t._version, t.data_ptr()))
    except RuntimeError as exc:
        # Tensors created inside inference_mode have no version counters.
        raise RuntimeError("Cache requests require versioned model tensors; construct model outside inference_mode") from exc
    return (_precision_signature(base.embed.weight),
            tuple(base.cfg.to_dict().items()), base._eps,
            tuple((id(m), m.training, getattr(m, "fast_train", False)) for m in model.modules()),
            tuple(tensors), extra)


class Nano1M(HistoricalNano1M):
    """State-dict-compatible Nano decoder; cached inference is explicitly safe."""

    def new_cache(self):
        return {"layers": [{"k": None, "v": None} for _ in self.blocks],
                "prev_emb": None, "_runtime_owner": weakref.ref(self)}

    def _validate_inference(self, idx, cache, pos):
        _inference_only(self)
        if (idx.ndim != 2 or idx.dtype not in (torch.int32, torch.int64)
                or idx.size(0) < 1 or idx.size(1) < 1
                or idx.device != self.embed.weight.device
                or type(pos) is not int or not 0 <= pos <= self.cfg.max_seq_len-idx.size(1)):
            raise ValueError("Invalid input shape, device, dtype or position")
        if bool(((idx < 0) | (idx >= self.cfg.vocab_size)).any()):
            raise ValueError("Token outside vocabulary")
        if cache is None:
            return
        if not isinstance(cache, dict):
            raise ValueError("Use model.new_cache() for inference")
        owner = cache.get("_runtime_owner")
        layers = cache.get("layers")
        if (not isinstance(owner, weakref.ReferenceType) or owner() is not self
                or not isinstance(layers, list) or len(layers) != len(self.blocks)
                or (pos > 0 and idx.size(1) != 1)):
            raise ValueError("Cache owner, geometry or continuation is invalid")
        stamp = _model_signature(self, self)
        if pos and cache.get("_runtime_signature") != stamp:
            self.clear_cache(cache)
            raise ValueError("Model weights, configuration or autocast precision changed inside request")
        expected = (idx.size(0), self.cfg.n_kv_head, pos, self.cfg.head_dim)
        for layer in layers:
            if not isinstance(layer, dict):
                raise ValueError("Malformed layer cache")
            k, v = layer.get("k"), layer.get("v")
            if pos == 0:
                if k is not None or v is not None:
                    raise ValueError("Use a fresh cache at position zero")
            elif any(not isinstance(t, torch.Tensor) or tuple(t.shape) != expected
                     or t.device != idx.device or t.requires_grad or t.grad_fn is not None
                     for t in (k, v)):
                raise ValueError("Cache position, batch or device mismatch")
        if self.cfg.smear and pos:
            prev = cache.get("prev_emb")
            if (not isinstance(prev, torch.Tensor)
                    or tuple(prev.shape) != (idx.size(0), 1, self.cfg.d_model)
                    or prev.device != idx.device or prev.requires_grad or prev.grad_fn is not None):
                raise ValueError("Invalid cached previous embedding")
        cache["_runtime_signature"] = stamp

    def clear_cache(self, cache):
        """Drop all stored tensors and reset this request to a fresh cache."""
        owner = cache.get("_runtime_owner") if isinstance(cache, dict) else None
        if not isinstance(owner, weakref.ReferenceType) or owner() is not self:
            raise ValueError("Cache does not belong to this model")
        cache.clear()
        cache.update(self.new_cache())

    def _compact_previous(self, cache):
        # A [:, -1:] slice (even contiguous) may retain all prefill embeddings.
        prev = cache.get("prev_emb")
        cache["prev_emb"] = prev.clone() if self.cfg.smear and prev is not None else None

    def forward(self, idx, targets=None, ignore_index=-100, cache=None, pos=0):
        if cache is None:
            return super().forward(idx, targets, ignore_index, cache, pos)
        if targets is not None:
            raise ValueError("Cached paths are not training/target paths")
        self._validate_inference(idx, cache, pos)
        try:
            result = super().forward(idx, targets, ignore_index, cache, pos)
            self._compact_previous(cache)
        except Exception:
            self.clear_cache(cache)
            raise
        return result

    def last_logits(self, idx, cache=None, pos=0):
        """One vocabulary projection, not [batch, length, vocabulary] allocation."""
        self._validate_inference(idx, cache, pos)
        try:
            return self._last_logits(idx, cache, pos)
        except Exception:
            if cache is not None:
                self.clear_cache(cache)
            raise

    def _last_logits(self, idx, cache, pos):
        t = idx.size(1)
        emb = self.embed(idx)
        if self.cfg.smear:
            prev = cache["prev_emb"] if cache is not None and pos else F.pad(emb[:, :-1], (0, 0, 1, 0))
            x = emb + self.smear * prev
        else:
            x = emb
        if cache is not None:
            cache["prev_emb"] = emb[:, -1:, :].clone() if self.cfg.smear else None
        x = x0 = rms_norm(x, self._eps)
        cos, sin = self.cos[pos:pos+t], self.sin[pos:pos+t]
        for i, block in enumerate(self.blocks):
            x = block(x, x0, cos, sin, cache=None if cache is None else cache["layers"][i])
        logits = F.linear(rms_norm(x[:, -1:, :], self._eps), self.embed.weight)
        if self.cfg.logit_softcap and self.cfg.logit_softcap > 0:
            cap = float(self.cfg.logit_softcap)
            logits = cap * torch.tanh(logits / cap)
        return logits

    @torch.no_grad()
    def generate(self, idx, max_new_tokens=64, temperature=0.8, top_k=50,
                 eos_id=1, stop_ids=None, use_cache=False):
        """Like legacy sampling; cached rollover re-prefills the cropped context.

        This deliberately fixes the legacy cached path stopping prematurely at
        the context boundary. One full sequence is supported (no batch-wide
        early-stop ambiguity). Training callers should use uncached forward.
        """
        _inference_only(self)
        if (idx.ndim != 2 or idx.size(0) != 1 or idx.size(1) < 1
                or type(max_new_tokens) is not int or max_new_tokens < 0
                or not isinstance(temperature, (int, float)) or not math.isfinite(temperature)
                or temperature < 0 or (top_k is not None and type(top_k) is not int)):
            raise ValueError("Invalid generation settings (one nonempty sequence expected)")
        stop_ids = stop_ids or set()
        cache = None
        length = self.cfg.max_seq_len
        for _ in range(max_new_tokens):
            if use_cache and cache is not None and idx.size(1) <= length:
                last = self.last_logits(idx[:, -1:], cache, idx.size(1)-1)
            else:
                # The entire cropped window must be recomputed after rollover
                # because the uncached reference restarts RoPE at position zero.
                cache = self.new_cache() if use_cache else None
                last = self.last_logits(idx[:, -length:], cache)
            scores = last[:, -1, :].float() / max(temperature, 1e-5)
            if top_k and top_k > 0:
                threshold = torch.topk(scores, min(top_k, scores.size(-1))).values[:, -1:]
                scores.masked_fill_(scores < threshold, -float("inf"))
            token = torch.multinomial(scores.softmax(-1), 1)
            idx = torch.cat((idx, token), 1)
            value = int(token.item())
            if value == eos_id or value in stop_ids:
                break
        return idx


class RequestKV(HistoricalRequestKV):
    """Maintained V2 inference-only request; context-manager releases references."""

    def __init__(self, model, passes, capacity):
        super().__init__(model, passes, capacity)
        if len(model.base.blocks) != 14 or type(model.window) is not int or model.window < 0:
            raise ValueError("Unsupported recurrent block/window geometry")
        if capacity > model.base.cos.size(0) or capacity > model.base.sin.size(0):
            raise ValueError("Cache exceeds available position table")
        self._signature = None
        self.closed = False

    def __enter__(self):
        if self.closed:
            raise RuntimeError("Request already closed")
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self.slots.clear()
        self.previous = None
        self.model = None
        self._signature = None
        self.closed = True

    def step(self, ids):
        if self.closed:
            raise RuntimeError("Request already closed")
        _inference_only(self.model)
        if self.graph_pos is not None:
            raise ValueError("CUDA graph path is historical, not supported here")
        m = self.model
        stamp = _model_signature(m, m.base, extra=(m.window, m.memory, m.moe, m.fp8,
                                                  id(m.extended), self.passes, self.capacity))
        if self.position and self._signature != stamp:
            self.close()
            raise ValueError("Model weights, configuration or autocast precision changed inside request")
        b = self.model.base
        if (ids.ndim != 2 or ids.size(0) != 1 or ids.dtype != torch.long
                or ids.size(1) < 1 or (self.position and ids.size(1) != 1)
                or self.position+ids.size(1) > self.capacity or ids.device != b.embed.weight.device):
            raise ValueError("Invalid cache geometry, device or position")
        try:
            # The pinned implementation validates token range before any write.
            # Do not duplicate its per-token device synchronization.
            result = super().step(ids)
        except Exception:
            # A request with any runtime failure is no longer reusable; release
            # every allocated buffer. Shape/device refusals above allow retry.
            self.close()
            raise
        self._signature = stamp
        # The legacy contiguous() call on a contiguous suffix retains the prompt.
        self.previous = self.previous.clone()
        return result

    @property
    def permanent_cache_bytes(self):
        return sum(t.numel()*t.element_size() for pair in self.slots.values() for t in pair)


class Slot:
    """Fixed-capacity contiguous KV storage with consecutive, validated writes."""

    def __init__(self, key_proto, value_proto, capacity, ring, key_dtype=None):
        if (type(capacity) is not int or capacity < 1 or type(ring) is not bool
                or key_proto.ndim != 4 or key_proto.shape != value_proto.shape
                or key_proto.device != value_proto.device):
            raise ValueError("Invalid KV slot geometry")
        shape = (*key_proto.shape[:2], capacity, key_proto.shape[-1])
        self.k = key_proto.new_empty(shape, dtype=key_dtype or key_proto.dtype)
        self.v = value_proto.new_empty(shape)
        self._key_input_dtype = key_proto.dtype
        self.capacity = capacity
        self.ring = ring
        self.end = 0

    def write(self, offset, k, v):
        if torch.is_grad_enabled() or k.requires_grad or v.requires_grad:
            raise RuntimeError("KV writes are inference-only")
        if (type(offset) is not int or offset != self.end or k.ndim != 4
                or k.shape != v.shape or k.size(2) < 1
                or (*k.shape[:2], k.shape[-1]) != (*self.k.shape[:2], self.k.shape[-1])
                or k.device != self.k.device or v.device != self.v.device
                or k.dtype != self._key_input_dtype or v.dtype != self.v.dtype):
            raise ValueError("KV write geometry, precision or offset mismatch")
        n = k.size(2)
        end = offset+n
        if not self.ring:
            if end > self.capacity:
                raise ValueError("Global cache capacity exceeded")
            self.k[:, :, offset:end].copy_(k)
            self.v[:, :, offset:end].copy_(v)
        else:
            if n > self.capacity:
                k, v = k[:, :, -self.capacity:], v[:, :, -self.capacity:]
                offset, n = end-self.capacity, self.capacity
            start = offset % self.capacity
            first = min(n, self.capacity-start)
            self.k[:, :, start:start+first].copy_(k[:, :, :first])
            self.v[:, :, start:start+first].copy_(v[:, :, :first])
            if n > first:
                self.k[:, :, :n-first].copy_(k[:, :, first:])
                self.v[:, :, :n-first].copy_(v[:, :, first:])
        # An invalid write must not advance the logical cursor.
        self.end = end

    def range(self, lo, hi):
        if (type(lo) is not int or type(hi) is not int
                or not max(0, self.end-self.capacity) <= lo < hi <= self.end):
            raise ValueError("Cache span evicted or not materialized")
        if not self.ring:
            return self.k[:, :, lo:hi], self.v[:, :, lo:hi]
        start, n = lo % self.capacity, hi-lo
        first = min(n, self.capacity-start)
        if n == first:
            return self.k[:, :, start:start+n], self.v[:, :, start:start+n]
        return (torch.cat((self.k[:, :, start:], self.k[:, :, :n-first]), 2),
                torch.cat((self.v[:, :, start:], self.v[:, :, :n-first]), 2))

    @property
    def nbytes(self):
        return self.k.numel()*self.k.element_size()+self.v.numel()*self.v.element_size()


class RingRequestKV(RequestKV):
    """V2.5 local two-window storage; portable attention, no expert-bank copy."""

    @property
    def permanent_cache_bytes(self):
        return sum(s.nbytes for s in self.slots.values())

    def layer(self, index, repeat, x, x0, c, s):
        block = self.model.base.blocks[index]
        a, cfg = block.attn, block.attn.cfg
        x = x*block.lam_resid+x0*block.lam_x0
        z = rms_norm(x, self.model.base._eps)
        length = z.size(1)
        stop = self.position+length

        def proj(linear, heads):
            return linear(z).view(1, length, heads, cfg.head_dim).transpose(1, 2)

        q = apply_rope(rms_norm(proj(a.q_proj, cfg.n_head), cfg.eps), c, s)
        k = apply_rope(rms_norm(proj(a.k_proj, cfg.n_kv_head), cfg.eps), c, s)
        v = proj(a.v_proj, cfg.n_kv_head)
        w = self.model.window
        local = bool(w and index % 4 != 3 and index != 13)
        cap = min(2*w, self.capacity) if local else self.capacity
        key = (repeat,index)
        if key not in self.slots:
            dtype = v.dtype if (k.is_cuda and torch.is_autocast_enabled("cuda")
                                and torch.get_autocast_dtype("cuda") == v.dtype) else k.dtype
            self.slots[key] = Slot(k, v, cap, local and cap < self.capacity, key_dtype=dtype)
        slot = self.slots[key]
        slot.write(self.position, k, v)
        rep = cfg.n_head // cfg.n_kv_head

        def attend(qq, kk, vv, *, mask=None, causal=False):
            return F.scaled_dot_product_attention(qq, kk.repeat_interleave(rep, 1),
                   vv.repeat_interleave(rep, 1), attn_mask=mask, is_causal=causal)

        if self.position:
            lo = max(0, (self.position//w-1)*w) if local and stop > w else 0
            kk, vv = slot.range(lo, stop)
            y = attend(q, kk, vv)
        elif local and stop > w:
            # The live prefill projections still contain early blocks already
            # evicted from the ring; use those exact values during prefill.
            parts = []
            for i in range(0, stop, w):
                j, lo = min(stop, i+w), max(0, i-w)
                mask = torch.arange(lo, j, device=z.device)[None, :] <= torch.arange(i, j, device=z.device)[:, None]
                parts.append(attend(q[:, :, i:j], k[:, :, lo:j], v[:, :, lo:j], mask=mask))
            y = torch.cat(parts, 2)
        else:
            y = attend(q, k, v, causal=True)
        x = x+a.o_proj(y.transpose(1, 2).reshape(1, length, cfg.d_model))
        return x+block.mlp(rms_norm(x, self.model.base._eps))


class V2Inference:
    """Maintained V2/V2.5 facade; construct with a reviewed eval model."""

    def __init__(self, model, *, ring=True):
        if type(ring) is not bool:
            raise ValueError("ring must be boolean")
        self.model = model
        self.ring = ring

    @classmethod
    def load_reviewed(cls, device=None, *, ring=True):
        # Pinned assets are required only for this call, never source-only tests.
        from v25.architecture import load_reviewed
        return cls(load_reviewed(device), ring=ring)

    def to(self, *args, **kwargs):
        # The historical Nexus projection cache is a plain attribute, not a
        # registered buffer. Don't retain a duplicate after a model migration.
        for name in ("_nexus_vocab", "_nexus_vocab_key"):
            self.model.__dict__.pop(name, None)
        self.model.to(*args, **kwargs)
        return self

    @torch.inference_mode()
    def generate_ids(self, seq, passes=2, limit=48):
        device = self.model.base.embed.weight.device
        budget = min(2048, self.model.base.cos.size(0))
        if (type(limit) is not int or not 1 <= limit <= 256 or not len(seq)
                or len(seq)+limit > budget
                or any(type(i) is not int or not 0 <= i < self.model.base.cfg.vocab_size for i in seq)):
            raise ValueError("Invalid generation budget or token")
        request_type = RingRequestKV if self.ring else RequestKV
        ids = torch.tensor([seq], dtype=torch.long, device=device)
        emitted = []
        with request_type(self.model, passes, len(seq)+limit) as request:
            autocast = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
            with autocast:
                for _ in range(limit):
                    ids = self.model.head(request.step(ids)[:, -1]).argmax(-1)[:, None]
                    token = int(ids.item())
                    if token in (7376,30001):
                        break
                    emitted.append(token)
        return emitted

    def generate(self, question, context="", passes=2, limit=48):
        from v25.architecture import prompt, TOKEN
        return TOKEN.decode(self.generate_ids(prompt(question, context), passes, limit)).strip()

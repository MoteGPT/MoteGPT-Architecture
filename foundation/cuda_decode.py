"""Opt-in single-stream CUDA Graph for one-token decode of the frozen Native graph.

Prefill goes through the maintained native implementation. Decode keeps a static
buffer per layer. One engine owns one slot, reused strictly between requests.
"""
from __future__ import annotations

from contextlib import contextmanager
import threading

import torch
from torch.nn import functional as F

from .runtime import Nano1M
from native_inference import _model_signature
from model import apply_rope, rms_norm


class CudaDecode:
    @torch.no_grad()
    def __init__(self, net: Nano1M):
        self.net = net
        self.cfg = net.cfg
        self.device = net.embed.weight.device
        self.owner = threading.Lock()
        cfg = self.cfg
        if (self.device.type != "cuda" or net.training or torch.is_autocast_enabled("cuda")
                or net.embed.weight.dtype != torch.float32 or cfg.smear or cfg.logit_softcap):
            raise ValueError("CUDA decode requires frozen native FP32 weights, no smear or logit cap")
        if any(p.requires_grad for p in net.parameters()):
            raise ValueError("Freeze the engine before capture")
        self.signature = _model_signature(net, net)
        with torch.cuda.device(self.device):
            self.token = torch.zeros((1,1), device=self.device, dtype=torch.long)
            self.pos = torch.zeros((1,), device=self.device, dtype=torch.long)
            self.indices = torch.arange(cfg.max_seq_len, device=self.device)
            self.kv = net.embed.weight.new_zeros(
                (len(net.blocks), 2, 1, cfg.n_kv_head, cfg.max_seq_len, cfg.head_dim))
            self.graph = torch.cuda.CUDAGraph()
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.pos.zero_()
                    self._decode()
                self.pos.zero_()
                with torch.cuda.graph(self.graph, stream=stream):
                    self.output = self._decode()
            torch.cuda.current_stream().wait_stream(stream)
        self.length = 0
        self.active_stream = None

    def _decode(self):
        net, cfg = self.net, self.cfg
        x = x0 = rms_norm(net.embed(self.token), cfg.eps)
        cos = net.cos.index_select(0,self.pos)
        sin = net.sin.index_select(0,self.pos)
        mask = (self.indices <= self.pos).view(1,1,1,-1)
        for i, block in enumerate(net.blocks):
            x = block.lam_resid*x + block.lam_x0*x0
            h = rms_norm(x,cfg.eps)
            attn = block.attn
            q = attn.q_proj(h).view(1,cfg.n_head,1,cfg.head_dim)
            k = attn.k_proj(h).view(1,cfg.n_kv_head,1,cfg.head_dim)
            v = attn.v_proj(h).view(1,cfg.n_kv_head,1,cfg.head_dim)
            q = apply_rope(rms_norm(q,cfg.eps),cos,sin)
            k = apply_rope(rms_norm(k,cfg.eps),cos,sin)
            keys, values = self.kv[i].unbind(0)
            keys.index_copy_(2,self.pos,k)
            values.index_copy_(2,self.pos,v)
            # One query per head. Treat heads sharing a KV head as separate
            # queries with the same mask; avoid materializing repeated KV.
            grouped = q.reshape(1,cfg.n_kv_head,cfg.n_head//cfg.n_kv_head,cfg.head_dim)
            att = F.scaled_dot_product_attention(grouped, keys, values, attn_mask=mask)
            x = x + attn.o_proj(att.reshape(1,1,cfg.d_model))
            x = x + block.mlp(rms_norm(x,cfg.eps))
        self.pos.add_(1)
        return F.linear(rms_norm(x, cfg.eps),net.embed.weight)

    @contextmanager
    def request(self):
        if not self.owner.acquire(blocking=False):
            raise RuntimeError("CUDA decoding slot in use")
        try:
            with torch.cuda.device(self.device), torch.no_grad():
                if self.signature != _model_signature(self.net,self.net):
                    raise RuntimeError("Model changed since CUDA graph capture")
                self.active_stream = torch.cuda.current_stream()
                try:
                    self.kv.zero_()
                    self.length = 0
                    yield self
                finally:
                    self.kv.zero_()
                    self.token.zero_()
                    self.pos.zero_()
                    self.length = 0
                    self.active_stream.synchronize()
                    self.active_stream = None
        finally:
            self.owner.release()

    def _check(self):
        if self.active_stream != torch.cuda.current_stream(self.device):
            raise RuntimeError("Call within an exclusive request on the original stream")

    def prefill(self, ids):
        self._check()
        if self.length or ids.ndim != 2 or ids.shape[0] != 1:
            raise ValueError("One nonempty prefix per CUDA graph request")
        cache = self.net.new_cache()
        logits = self.net.last_logits(ids,cache)
        n = ids.shape[1]
        for i,layer in enumerate(cache["layers"]):
            self.kv[i,0,:,:,:n,:].copy_(layer["k"])
            self.kv[i,1,:,:,:n,:].copy_(layer["v"])
        self.net.clear_cache(cache)
        self.pos.fill_(n)
        self.length=n
        return logits

    def step(self, token: int):
        self._check()
        if not 0 < self.length < self.cfg.max_seq_len:
            raise ValueError("Prefill required and context must have space")
        if type(token) is not int or not 0 <= token < self.cfg.vocab_size:
            raise ValueError("Bad token id")
        self.token.fill_(token)
        self.graph.replay()
        self.length += 1
        return self.output.clone()

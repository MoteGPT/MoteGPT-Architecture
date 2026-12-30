"""nano1m model: ~1M-parameter Llama/Transformer++ for short Q&A dialogue.

Design (see RESEARCH.md / param_budget.py):
  - tied token embeddings (vocab 4096 x d_model 128 = 524,288 params)
  - 4 layers, d_model=128, 4 Q heads / 2 KV heads (GQA), head_dim=32
  - parameter-free RMSNorm, parameter-free QK-norm, RoPE (theta=10000)
  - ReLU^2 MLP (d_ff=272), no biases in linears
  - per-layer residual / x0 scalars (nanochat / modded-nanogpt trick)
Total: 999,432 parameters (tied embeddings, no biases).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 4096
    d_model: int = 128
    n_layer: int = 4
    n_head: int = 4
    n_kv_head: int = 2
    head_dim: int = 32
    d_ff: int = 272
    max_seq_len: int = 512
    rope_theta: float = 10000.0
    eps: float = 1e-6
    tie_embeddings: bool = True
    smear: bool = False
    logit_softcap: float = 0.0

    def to_dict(self):
        return asdict(self)


def rms_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    # fused kernel when available (faster + compile-friendly)
    if hasattr(F, "rms_norm"):
        try:
            return F.rms_norm(x, (x.shape[-1],), weight=None, eps=eps)
        except Exception:
            pass
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def precompute_rope(seq_len: int, head_dim: int, theta: float, device=None):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    pos = torch.arange(seq_len, dtype=torch.float32, device=device)
    freqs = torch.outer(pos, inv_freq)          # (T, D/2)
    cos = torch.cos(freqs)
    sin = torch.sin(freqs)
    return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, D); cos/sin: (T, D/2)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    cos = cos[None, None, : x.shape[2], :]
    sin = sin[None, None, : x.shape[2], :]
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    return torch.stack((y1, y2), dim=-1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.n_head = cfg.n_head
        self.n_kv_head = cfg.n_kv_head
        self.head_dim = cfg.head_dim
        assert cfg.n_head * cfg.head_dim == cfg.d_model
        assert cfg.n_head % cfg.n_kv_head == 0
        self.q_proj = nn.Linear(cfg.d_model, cfg.n_head * cfg.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_head * cfg.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_head * cfg.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x, cos, sin, cache=None):
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        if getattr(self, 'fast_train', False) and self.training and cache is None:
            from kernels100 import Rotate
            q=Rotate.apply(q.transpose(1,2),cos,sin,self.cfg.eps).transpose(1,2)
            k=Rotate.apply(k.transpose(1,2),cos,sin,self.cfg.eps).transpose(1,2)
        else:
            # parameter-free QK RMSNorm per head
            q = rms_norm(q, self.cfg.eps)
            k = rms_norm(k, self.cfg.eps)
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)
        causal = True
        if cache is not None:
            if cache.get("k") is None:
                cache["k"], cache["v"] = k, v
            else:
                cache["k"] = torch.cat([cache["k"], k], dim=2)
                cache["v"] = torch.cat([cache["v"], v], dim=2)
            k, v = cache["k"], cache["v"]
            causal = T > 1  # single new query may attend to every cached key
        if getattr(self,'fast_train',False) and self.training and cache is None:
            from torch.nn.attention import sdpa_kernel,SDPBackend
            with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
                y=F.scaled_dot_product_attention(q,k,v,is_causal=True,enable_gqa=True)
            return self.o_proj(y.transpose(1,2).reshape(B,T,self.cfg.d_model))
        if self.n_kv_head != self.n_head:
            rep = self.n_head // self.n_kv_head
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        y = y.transpose(1, 2).contiguous().view(B, T, self.cfg.d_model)
        return self.o_proj(y)


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x):
        h = F.relu(self.up(x))
        return self.down(h * h)


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int):
        super().__init__()
        self.attn = Attention(cfg)
        self.mlp = MLP(cfg)
        self.lam_resid = nn.Parameter(torch.tensor(1.0))
        self.lam_x0 = nn.Parameter(torch.tensor(0.1))
        self._eps = cfg.eps

    def forward(self, x, x0, cos, sin, cache=None):
        if getattr(self.attn,'fast_train',False) and self.training and cache is None:
            from kernels100 import Norm,ReluSquare,Mix
            x=Mix.apply(x,x0,self.lam_resid,self.lam_x0)
            x=x+self.attn(Norm.apply(x,self._eps),cos,sin)
            return x+self.mlp.down(ReluSquare.apply(self.mlp.up(Norm.apply(x,self._eps))))
        x = self.lam_resid * x + self.lam_x0 * x0
        x = x + self.attn(rms_norm(x, self._eps), cos, sin, cache=cache)
        x = x + self.mlp(rms_norm(x, self._eps))
        return x


class Nano1M(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        if cfg.smear:
            self.smear = nn.Parameter(torch.zeros(cfg.d_model))
        self.blocks = nn.ModuleList([Block(cfg, i) for i in range(cfg.n_layer)])
        self._eps = cfg.eps
        # rope buffers (non-persistent)
        cos, sin = precompute_rope(cfg.max_seq_len, cfg.head_dim, cfg.rope_theta)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.apply(self._init_weights)
        # residual projections scaled
        for name, p in self.named_parameters():
            if name.endswith(("o_proj.weight", "down.weight")):
                nn.init.normal_(p, mean=0.0, std=0.02 / (2 * cfg.n_layer) ** 0.5)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None,
                ignore_index: int = -100, cache=None, pos: int = 0):
        B, T = idx.shape
        if not 0<T<=self.cfg.max_seq_len or not 0<=pos<=self.cfg.max_seq_len-T or (cache is not None and pos>0 and T!=1):
            raise ValueError('Unsupported sequence/cache position; incremental calls require one token')
        incremental = cache is not None and pos > 0
        emb = self.embed(idx)
        if incremental:
            # decode: smear with the embedding of the previous token only
            x = emb + self.smear * cache["prev_emb"] if self.cfg.smear else emb
            cache["prev_emb"] = emb
        else:
            x = emb
            if self.cfg.smear:
                x = x + self.smear * F.pad(x[:, :-1, :], (0, 0, 1, 0))
            if cache is not None:
                cache["prev_emb"] = emb[:, -1:, :]
        x = rms_norm(x, self._eps)
        x0 = x
        cos, sin = self.cos[pos:pos + T], self.sin[pos:pos + T]
        for i, block in enumerate(self.blocks):
            layer_cache = cache["layers"][i] if cache is not None else None
            x = block(x, x0, cos, sin, cache=layer_cache)
        x = rms_norm(x, self._eps)
        if self.training and getattr(self,'aligned',False) and targets is not None:
            from kernels100 import DenseLoss
            w=F.pad(self.embed.weight.to(torch.bfloat16),(0,0,0,13))
            padded=F.linear(x,w)
            return padded[...,:30003],DenseLoss.apply(padded.view(-1,30016),targets.reshape(-1))
        logits = F.linear(x, self.embed.weight)  # tied embeddings
        if self.cfg.logit_softcap and self.cfg.logit_softcap > 0:
            sc = float(self.cfg.logit_softcap)
            logits = sc * torch.tanh(logits / sc)
        loss = None
        if targets is not None and self.training and getattr(self,'fast_train',False):
            # Only for unmasked, dense pretraining. SFT uses standard CE.
            from kernels100 import DenseLoss
            return logits,DenseLoss.apply(logits.view(-1,30003),targets.reshape(-1))
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)).float(),
                targets.reshape(-1),
                ignore_index=ignore_index,
            )
        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int = 64,
                 temperature: float = 0.8, top_k: int = 50,
                 eos_id: int = 1, stop_ids: Optional[set] = None,
                 use_cache: bool = False) -> torch.Tensor:
        stop_ids = stop_ids or set()
        if use_cache:
            cache = {"layers": [{"k": None, "v": None} for _ in self.blocks],
                     "prev_emb": None}
            logits, _ = self(idx, cache=cache, pos=0)
            for _ in range(max_new_tokens):
                step = logits[:, -1, :].float() / max(temperature, 1e-5)
                if top_k and top_k > 0:
                    v, _ = torch.topk(step, min(top_k, step.size(-1)))
                    step[step < v[:, [-1]]] = -float("inf")
                probs = F.softmax(step, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)
                idx = torch.cat([idx, next_id], dim=1)
                if int(next_id[0, 0]) == eos_id or int(next_id[0, 0]) in stop_ids:
                    break
                if idx.size(1) >= self.cfg.max_seq_len:
                    break
                logits, _ = self(next_id, cache=cache, pos=idx.size(1) - 1)
            return idx
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.max_seq_len:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :].float() / max(temperature, 1e-5)
            if top_k and top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
            if int(next_id[0, 0]) == eos_id or int(next_id[0, 0]) in stop_ids:
                break
        return idx

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


if __name__ == "__main__":
    m = Nano1M(ModelConfig())
    print("params:", m.num_params())
    for n, p in m.named_parameters():
        print(f"  {n:<32} {tuple(p.shape)} {p.numel():>8}")
    x = torch.randint(0, 4096, (2, 32))
    y = torch.randint(0, 4096, (2, 32))
    logits, loss = m(x, y)
    print("logits", tuple(logits.shape), "loss", float(loss))

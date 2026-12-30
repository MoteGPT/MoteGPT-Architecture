"""Long-form answer generator trained during the night run.

This is a separate candidate model. It reads the frozen normalized V2 token
embeddings and generates an answer with its own encoder/decoder and pointer
copy over the question and context. It does not modify base, delta or any
existing Reason/Native checkpoint.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

PAD = -100
BOS = 30000
EOS = 30001
CTX = 30002
BOT = 7374
USER = 7375
SEP = 7376
VOCAB = 30003


def build_terms(answer_token_counts, min_count=3):
    terms = sorted(t for t, n in answer_token_counts.items() if n >= min_count)
    if SEP not in terms:
        terms.append(SEP)
        terms.sort()
    return terms


class SelfAttention(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        if d % heads:
            raise ValueError("d must be divisible by heads")
        self.d = d
        self.heads = heads
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.dropout = dropout

    def forward(self, x, attn_mask=None):
        b, t, d = x.shape
        q, k, v = self.qkv(x).chunk(3, -1)
        q = q.view(b, t, self.heads, d // self.heads).transpose(1, 2)
        k = k.view(b, t, self.heads, d // self.heads).transpose(1, 2)
        v = v.view(b, t, self.heads, d // self.heads).transpose(1, 2)
        h = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        return self.out(h.transpose(1, 2).reshape(b, t, d))


class CrossAttention(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.d = d
        self.heads = heads
        self.q = nn.Linear(d, d, bias=False)
        self.kv = nn.Linear(d, 2 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.dropout = dropout

    def project(self, memory):
        b, m, d = memory.shape
        k, v = self.kv(memory).chunk(2, -1)
        heads = self.heads
        k = k.view(b, m, heads, d // heads).transpose(1, 2)
        v = v.view(b, m, heads, d // heads).transpose(1, 2)
        return k, v

    def forward(self, x, kv, mask=None):
        b, t, d = x.shape
        k, v = kv
        q = self.q(x).view(b, t, self.heads, d // self.heads).transpose(1, 2)
        h = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        return self.out(h.transpose(1, 2).reshape(b, t, d))


class FF(nn.Module):
    def __init__(self, d, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(4 * d, d), nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class EncoderLayer(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.attn = SelfAttention(d, heads, dropout)
        self.n2 = nn.LayerNorm(d)
        self.ff = FF(d, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        x = x + self.drop(self.attn(self.n1(x), attn_mask=mask))
        return x + self.drop(self.ff(self.n2(x)))


class DecoderLayer(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.self_attn = SelfAttention(d, heads, dropout)
        self.n2 = nn.LayerNorm(d)
        self.cross = CrossAttention(d, heads, dropout)
        self.n3 = nn.LayerNorm(d)
        self.ff = FF(d, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, kv, mem_mask=None, self_mask=None):
        x = x + self.drop(self.self_attn(self.n1(x), attn_mask=self_mask))
        x = x + self.drop(self.cross(self.n2(x), kv, mask=mem_mask))
        return x + self.drop(self.ff(self.n3(x)))

    def step(self, x, kv, cache, mem_mask=None):
        # x is [B, 1, D]; cache keeps self-attention keys/values for all steps.
        h = self.n1(x)
        b, t, d = h.shape
        qkv = self.self_attn.qkv(h).view(b, t, 3, self.self_attn.heads, d // self.self_attn.heads)
        q, k, v = qkv.unbind(2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        if cache[0] is None:
            k_all, v_all = k, v
        else:
            k_all = torch.cat([cache[0], k], dim=2)
            v_all = torch.cat([cache[1], v], dim=2)
        cache[0], cache[1] = k_all, v_all
        h = F.scaled_dot_product_attention(q, k_all, v_all, dropout_p=0.0)
        x = x + self.self_attn.out(h.transpose(1, 2).reshape(b, t, d))
        x = x + self.cross(self.n2(x), kv, mask=mem_mask)
        return x + self.ff(self.n3(x))


class Narrator(nn.Module):
    def __init__(self, terms, *, d=256, enc_layers=4, dec_layers=6, heads=4,
                 max_mem=400, max_dec=200, dropout=0.1):
        super().__init__()
        self.config = dict(d=d, enc_layers=enc_layers, dec_layers=dec_layers,
                           heads=heads, max_mem=max_mem, max_dec=max_dec,
                           dropout=dropout)
        self.register_buffer("terms", torch.tensor(terms, dtype=torch.long))
        self.register_buffer("vocab", torch.empty(0, 768, dtype=torch.bfloat16), persistent=False)
        self.inp = nn.Linear(768, d, bias=False)
        self.pos_mem = nn.Parameter(torch.randn(1, max_mem, d) * 0.02)
        self.pos_dec = nn.Parameter(torch.randn(1, max_dec, d) * 0.02)
        self.drop = nn.Dropout(dropout)
        self.encoder = nn.ModuleList(EncoderLayer(d, heads, dropout) for _ in range(enc_layers))
        self.decoder = nn.ModuleList(DecoderLayer(d, heads, dropout) for _ in range(dec_layers))
        self.enc_norm = nn.LayerNorm(d)
        self.dec_norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, len(terms), bias=False)
        self.copy_q = nn.Linear(d, d, bias=False)
        self.copy_k = nn.Linear(d, d, bias=False)
        self.gate = nn.Linear(d, 1)

    def set_vocab(self, vocab):
        if vocab.shape != (VOCAB, 768):
            raise ValueError("Unexpected V2 embedding shape")
        self.vocab = vocab.to(dtype=torch.bfloat16)

    def embed(self, ids):
        return self.inp(F.embedding(ids, self.vocab))

    def encode_memory(self, memory, valid):
        # memory: [B, M] token ids, valid: [B, M] bool (True for real tokens)
        x = self.embed(memory)
        x = x + self.pos_mem[:, :x.shape[1]]
        x = self.drop(x)
        additive = torch.zeros(valid.shape, device=valid.device, dtype=x.dtype)
        additive = additive.masked_fill(~valid, -1e4)
        additive = additive[:, None, None, :]
        for layer in self.encoder:
            x = layer(x, mask=additive)
        return self.enc_norm(x)

    def forward(self, memory, valid, dec_in, labels):
        enc = self.encode_memory(memory, valid)
        y = self.embed(dec_in) + self.pos_dec[:, :dec_in.shape[1]]
        y = self.drop(y)
        mem_mask = torch.zeros((memory.shape[0], 1, 1, memory.shape[1]), device=memory.device, dtype=y.dtype)
        mem_mask = mem_mask.masked_fill(~valid[:, None, None, :], -1e4)
        causal = torch.triu(torch.ones(dec_in.shape[1], dec_in.shape[1], device=memory.device, dtype=torch.bool), diagonal=1)
        self_mask = torch.zeros((dec_in.shape[1], dec_in.shape[1]), device=memory.device, dtype=y.dtype)
        self_mask = self_mask.masked_fill(causal, -1e4)[None, None]
        cross_kv = [layer.cross.project(enc) for layer in self.decoder]
        for layer, kv in zip(self.decoder, cross_kv):
            y = layer(y, kv, mem_mask=mem_mask, self_mask=self_mask)
        y = self.dec_norm(y)
        gen_logits = self.out(y).float()
        log_gen = F.log_softmax(gen_logits, -1)
        # Copy attention over the full input memory (question + context).
        ck = self.copy_k(enc)
        cs = torch.matmul(self.copy_q(y), ck.transpose(1, 2)) * (self.config["d"] ** -0.5)
        cs = cs.float().masked_fill(~valid[:, None, :], -1e9)
        log_attn = F.log_softmax(cs, -1)
        match = (memory[:, None, :] == labels[:, :, None]) & valid[:, None, :]
        lp_copy = torch.logsumexp(log_attn.masked_fill(~match, -1e9), dim=-1)
        has_copy = match.any(-1)
        # Generated term index or -1.
        idx = torch.searchsorted(self.terms, labels.clamp_min(0)).clamp_max(self.terms.numel() - 1)
        has_gen = (labels >= 0) & (self.terms[idx] == labels)
        lp_gen = log_gen.gather(-1, idx.unsqueeze(-1)).squeeze(-1)
        g = self.gate(y).squeeze(-1).float()
        log_pgen = F.logsigmoid(g)
        log_pcopy = F.logsigmoid(-g)
        neg = torch.full_like(lp_gen, -1e30)
        total = torch.logaddexp(
            log_pgen + torch.where(has_gen, lp_gen, neg),
            log_pcopy + torch.where(has_copy, lp_copy, neg),
        )
        valid_loss = (labels != PAD) & (has_gen | has_copy)
        return -total[valid_loss].mean()

    @torch.inference_mode()
    def generate(self, memory, valid, max_new=192, stop=(SEP, EOS)):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=memory.is_cuda):
            return self._generate(memory, valid, max_new, stop)

    def _generate(self, memory, valid, max_new=192, stop=(SEP, EOS)):
        b = memory.shape[0]
        dev = memory.device
        enc = self.encode_memory(memory, valid)
        mem_mask = torch.zeros((b, 1, 1, memory.shape[1]), device=dev, dtype=self.pos_dec.dtype)
        mem_mask = mem_mask.masked_fill(~valid[:, None, None, :], -1e4)
        cross_kv = [layer.cross.project(enc) for layer in self.decoder]
        copy_keys = self.copy_k(enc)
        caches = [[None, None] for _ in self.decoder]
        y = torch.full((b, 1), BOT, dtype=torch.long, device=dev)
        pos = 0
        finished = torch.zeros(b, dtype=torch.bool, device=dev)
        result = torch.full((b, max_new), SEP, dtype=torch.long, device=dev)
        lengths = torch.zeros(b, dtype=torch.long, device=dev)
        # Buffers for term scatter indices.
        terms_row = self.terms.unsqueeze(0).expand(b, -1)
        for step in range(max_new):
            x = self.embed(y) + self.pos_dec[:, pos:pos + 1]
            for layer, kv, cache in zip(self.decoder, cross_kv, caches):
                x = layer.step(x, kv, cache, mem_mask=mem_mask)
            x = self.dec_norm(x)
            gen_logits = self.out(x[:, -1]).float()
            gen_prob = F.softmax(gen_logits, -1)
            cs = torch.bmm(self.copy_q(x[:, -1]).unsqueeze(1), copy_keys.transpose(1, 2)).squeeze(1)
            cs = cs * (self.config["d"] ** -0.5)
            cs = cs.float().masked_fill(~valid, -1e9)
            copy_prob = F.softmax(cs, -1)
            pgen = torch.sigmoid(self.gate(x[:, -1]).float())  # [B,1]
            scores = torch.zeros(b, VOCAB, device=dev, dtype=torch.float32)
            scores.scatter_add_(1, terms_row, gen_prob * pgen)
            scores.scatter_add_(1, memory, copy_prob * (1.0 - pgen))
            nxt = scores.argmax(-1)
            done = torch.zeros_like(finished)
            for s in stop:
                done |= nxt == s
            active = ~finished & ~done
            result[active, step] = nxt[active]
            lengths[active] += 1
            finished |= done
            y = nxt.unsqueeze(1)
            pos += 1
            if bool(finished.all()):
                break
        return result, lengths

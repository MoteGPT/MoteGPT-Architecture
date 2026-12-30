"""V2 neural extension. Parallel character predictions, dense attention over all context positions."""

from pathlib import Path
import torch, math
from torch import nn
import torch.nn.functional as F
from architecture import TOKEN, ROOT
import numpy as np

RUN = ROOT / "runs/native64"
RUN.mkdir(exist_ok=True)
D = 128
A = 24
Q = 128
ALPHABET = (
    "\0\1\2"
    + "".join(chr(i) for i in range(32, 127))
    + "".join(chr(i) for i in range(1072, 1104))
    + "ё"
)
CHARS = {c: i for i, c in enumerate(ALPHABET)}
MAP = str.maketrans({i: CHARS.get(chr(i), 2) for i in range(65536)})


def ids(text):
    return (
        text.lower()
        .replace("\n", " ")
        .replace("\t", " ")
        .translate(MAP)
        .encode("latin1", "replace")
    )


def decode(seq):
    return "".join(ALPHABET[i] if 3 <= i < len(ALPHABET) else "?" for i in seq).split(
        "?"
    )[0]


def base_vectors(m):
    rows = []
    for s in ALPHABET:
        ix = TOKEN.encode(s).ids
        rows.append(
            m.base.embed.weight[ix].float().mean(0)
            if ix
            else m.base.embed.weight[0].float()
        )
    return F.layer_norm(torch.stack(rows), (768,)).detach()


def heads(z):
    return z.view(*z.shape[:2], 4, D // 4).transpose(1, 2)


def attention(q, k, v):
    return (
        F.scaled_dot_product_attention(heads(q), heads(k), heads(v))
        .transpose(1, 2)
        .reshape_as(q)
    )


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 3 * D))
        self.o = nn.Linear(D, D)
        self.ff = nn.Sequential(
            nn.LayerNorm(D), nn.Linear(D, D * 3), nn.GELU(), nn.Linear(D * 3, D)
        )

    def forward(self, x):
        x = x + self.o(attention(*self.qkv(x).chunk(3, -1)))
        return x + self.ff(x)


class Local(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.d = d
        self.norm = nn.LayerNorm(D)
        self.conv = nn.Linear(3 * D, D)

    def forward(self, x):
        d = self.d
        h = self.norm(x)
        p = F.pad(h, (0, 0, d, d))
        return x + F.gelu(self.conv(torch.cat([p[:, : -2 * d], h, p[:, 2 * d :]], -1)))


class Cross(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, D))
        self.kv = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 2 * D))
        self.o = nn.Linear(D, D)

    def forward(self, x, c):
        return x + self.o(attention(self.q(x), *self.kv(c).chunk(2, -1)))


class Native(nn.Module):
    def __init__(self, vectors):
        super().__init__()
        self.register_buffer("vectors", vectors, persistent=False)
        self.proj = nn.Linear(768, D)
        self.emb = nn.Embedding(160, D)
        self.pos = nn.Parameter(torch.randn(1, Q + A, D) * 0.45)
        self.layers = nn.ModuleList(Block() for _ in range(5))
        self.input_layers = nn.ModuleList([Local(1), Local(2), Local(4)])
        for j, layer in enumerate(self.input_layers):
            layer.d = 2**j
            nn.init.zeros_(layer.conv.weight)
            nn.init.zeros_(layer.conv.bias)
        self.local = nn.ModuleList(Local(d) for d in (1, 2, 4, 8, 16, 32))
        for layer, d in zip(self.local, (1, 2, 4, 8, 16, 32)):
            layer.d = d
        self.to_doc = Cross()
        self.read_doc = nn.ModuleList([Cross(), Cross()])
        self.out = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 160))
        self.gate = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 1))

    def forward(self, q, c=None):
        table = self.emb.weight[: len(ALPHABET)] + self.proj(self.vectors) * 0.25
        x = F.embedding(F.pad(q, (0, A), value=1), table) + self.pos
        for layer in self.input_layers:
            x = layer(x)
        if c is not None:
            z = F.embedding(c, table)
            for layer in self.local[:4]:
                z = layer(z)
        x = self.layers[0](x)
        x = self.layers[1](x)
        if c is not None:
            z = self.to_doc(z, x[:, :Q])
            for layer in self.local[4:]:
                z = layer(z)
            x = self.read_doc[0](x, z)
        x = self.layers[2](x)
        if c is not None:
            x = self.read_doc[1](x, z)
        x = self.layers[3](x)
        x = self.layers[4](x)[:, -A:]
        return self.out(x), self.gate(x[:, 0]).flatten()


def pack(rows, device):
    length = max(len(c) for q, c, a in rows)

    def arr(v):
        return torch.from_numpy(
            np.frombuffer(b"".join(v), dtype=np.uint8).copy().reshape(len(rows), -1)
        ).to(device, dtype=torch.long)

    qs = arr(q[-Q:].rjust(Q, b"\0") for q, c, a in rows)
    cs = arr(c.ljust(length, b"\0") for q, c, a in rows) if length else None
    ys = arr((a[: A - 1] + b"\1").ljust(A, b"\0") for q, c, a in rows)
    return qs, cs, ys

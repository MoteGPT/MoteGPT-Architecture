from native_model import (
    RUN,
    ROOT,
    TOKEN,
    Block,
    Local,
    Cross,
    D,
    ids,
    decode,
    torch,
    nn,
    F,
    np,
    base_vectors,
)
from p10_common import sha, read, lines, save
import re

OUT = RUN.parent / "reason64"
OLD = RUN / "release"
OUT.mkdir(exist_ok=True)


def freeze():
    j = read(OLD / "comparison.json")
    assert (
        sha(OLD / "native.jsonl")
        == j["after"]
        == "68be89c75e3db18e1a1d902e879136a245aee0b5a08167de0305715817d79db2"
    )
    for k, v in j["weights"].items():
        assert sha(RUN / (k + ".pt")) == v
    return j


def compact(q):
    return ids(
        "".join(q.replace("−", "-").replace("×", "*").replace("—", "-").split()).rstrip(
            ".?!"
        )
    )


def batch(data, n, device):
    raw = b"".join(z[-n:].rjust(n, b"\0") for z in data)
    return torch.from_numpy(
        np.frombuffer(raw, dtype=np.uint8).copy().reshape(-1, n)
    ).to(device, dtype=torch.long)


class Think(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.register_buffer("vectors", base_vectors(m), persistent=False)
        self.proj = nn.Linear(768, D)
        self.emb = nn.Embedding(160, D, padding_idx=0)
        self.pos = nn.Parameter(torch.randn(1, 112, D) * 0.32)
        self.seq = nn.Sequential(
            Local(1), Local(2), Local(4), *[Block() for _ in range(5)]
        )
        self.out = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 160))
        self.mode = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 1))

    def forward(self, x):
        table = self.emb.weight[: len(self.vectors)] + 0.18 * self.proj(self.vectors)
        h = self.seq(F.embedding(F.pad(x, (0, 16), value=1), table) + self.pos)[:, -16:]
        return self.out(h), self.mode(h[:, -1]).squeeze(-1)


def text(q, c=""):
    return compact((c + " " + q).strip())

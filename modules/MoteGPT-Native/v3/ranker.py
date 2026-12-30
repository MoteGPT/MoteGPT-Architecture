"""Neural relative ordering of signed decimal integers. No Python source execution."""

from pathlib import Path
import torch
from torch import nn

ROOT = Path(__file__).parent / "results"


class Comparator(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(11, 12)
        self.cell = nn.GRU(24, 32, batch_first=True)
        self.out = nn.Linear(32, 3)

    def forward(self, x):
        z = self.emb(x).flatten(2)
        _, h = self.cell(z)
        return self.out(h[0])


def pairs(a, b, width=13):
    # Least significant digits first. The sign is the final symbol.
    power = 10 ** torch.arange(width, device=a.device)
    values = torch.stack([a, b], dim=-1)
    d = (values.abs()[:, None, :] // power[None, :, None]) % 10
    return torch.cat([d, 10 * (values < 0).long()[:, None, :]], 1)


def load():
    m = Comparator()
    m.load_state_dict(
        torch.load(ROOT / "order.pt", map_location="cpu", weights_only=True)
    )
    return m.eval()


@torch.inference_mode()
def order(m, numbers):
    if not 1 <= len(numbers) <= 64 or any(
        type(v) != int or abs(v) > 10**12 for v in numbers
    ):
        return None
    if len(numbers) == 1:
        return list(numbers)
    # Duplicates share a rank. Require a consistent tournament and reverse comparisons.
    unique = list(dict.fromkeys(numbers))
    if len(unique) == 1:
        return list(numbers)
    x = torch.tensor(unique)
    n = len(x)
    i, j = torch.where(~torch.eye(n, dtype=torch.bool))
    probs = m(pairs(x[i], x[j])).softmax(-1)
    confidence, pred = probs.max(-1)
    if confidence.min() < 0.98 or (pred == 1).any():
        return None
    wins = torch.zeros(n, n, dtype=torch.long)
    wins[i, j] = (pred == 2).long()
    if not torch.equal(wins + wins.T, 1 - torch.eye(n, dtype=torch.long)):
        return None
    rank = wins.sum(1)
    if rank.unique().numel() != n:
        return None
    return [
        unique[k]
        for k in rank.argsort().tolist()
        for _ in range(numbers.count(unique[k]))
    ]

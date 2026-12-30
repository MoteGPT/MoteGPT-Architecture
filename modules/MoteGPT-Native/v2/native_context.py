"""Neural extractive attention over the complete BPE sequence. No chunk selection."""

from native_model import *


class Context(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.register_buffer(
            "vocab",
            F.layer_norm(m.base.embed.weight.detach(), (768,)).half(),
            persistent=False,
        )
        self.inp = nn.Linear(768, D)
        self.q = Block()
        self.k = nn.Linear(D, D)
        self.pre = nn.ModuleList(Local(d) for d in (1, 2))
        self.post = nn.ModuleList(Local(d) for d in (1, 2, 4, 8, 16))
        for layer, d in zip([*self.pre, *self.post], (1, 2, 1, 2, 4, 8, 16)):
            layer.d = d
        self.mix = nn.Sequential(
            nn.LayerNorm(4 * D + 4), nn.Linear(4 * D + 4, D), nn.SiLU(), nn.Linear(D, D)
        )
        self.out = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 33))
        self.p = nn.Parameter(torch.randn(1, 81, D) * 0.1)

    def forward(self, q, c):
        cq = F.embedding(q, self.vocab).float()
        cc = F.embedding(c, self.vocab).float()
        question = self.q(self.inp(cq) + self.p[:, : q.shape[1]])
        z = self.inp(cc)
        for layer in self.pre:
            z = layer(z)
        mask = (q == 30001)[:, None, :]
        lexical = (cc @ cq.transpose(1, 2) / 768).float().masked_fill(mask, -10)
        scores = (
            ((self.k(z) @ question.transpose(1, 2)) / D**0.5)
            .float()
            .masked_fill(mask, -100)
        )
        soft = (lexical * 9 + scores).softmax(-1)
        attended = soft.to(question.dtype) @ question
        features = torch.stack(
            (
                lexical.amax(-1),
                scores.amax(-1),
                soft.amax(-1),
                (soft * lexical).sum(-1),
            ),
            -1,
        )
        z = z + self.mix(
            torch.cat(
                [z, attended, z * attended, question[:, :1].expand_as(z), features], -1
            )
        )
        for layer in self.post:
            z = layer(z)
        logits = self.out(z).float()
        return logits[:, :, 0].masked_fill(c == 30001, -1e5), logits[:, :, 1:]


def tensors(rows, device):
    n = max(len(r[1]) for r in rows)
    w = max(len(r[0]) for r in rows)
    q = torch.tensor(
        [[30000] + r[0] + [30001] * (w - len(r[0])) for r in rows], device=device
    )
    c = torch.tensor([r[1] + [30001] * (n - len(r[1])) for r in rows], device=device)
    return q, c


@torch.inference_mode()
def answer(m, q, c):
    x, y = tensors([(q, c)], m.p.device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
        logits, lens = m(x, y)
        prob, i = logits[0].softmax(0).max(0)
        n = lens[0, i].argmax().item()
        i = i.item()
    return TOKEN.decode(c[i : i + n]).strip(), float(prob)

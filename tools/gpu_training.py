"""Optional CUDA BF16 training path. Same Native state_dict, no inference hooks."""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from model import Nano1M, rms_norm
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint


@triton.jit
def _ce(rows, labels, losses, n, V: tl.constexpr, BLOCK: tl.constexpr):
    # One program owns one row. Recycle the private logits buffer as dL/dlogits.
    i = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    offset = i.to(tl.int64) * V + j
    z = tl.load(rows + offset, mask=j < V, other=-float("inf")).to(tl.float32)
    target = tl.load(labels + i)
    maximum = tl.max(z, 0)
    e = tl.exp(z - maximum)
    denom = tl.sum(e, 0)
    correct = tl.sum(tl.where(j == target, z, 0.), 0)
    tl.store(losses + i, (maximum - correct) + tl.log(denom))
    grad = (e / denom - (j == target).to(tl.float32)) / n
    tl.store(rows + offset, grad, mask=j < V)


class LinearCE(torch.autograd.Function):
    """First-order gradients for tied embeddings. Inputs have already been compacted."""
    @staticmethod
    def forward(ctx, hidden, weight, labels):
        n, vocab = hidden.shape[0], weight.shape[0]
        if not n or labels.shape != (n,) or not labels.is_contiguous() or vocab > 32768:
            raise ValueError("Invalid compact targets or vocabulary for fast loss")
        rows = F.linear(hidden, weight)
        losses = torch.empty(n, device=hidden.device, dtype=torch.float32)
        block = triton.next_power_of_2(vocab)
        _ce[(n,)](rows, labels, losses, n, vocab, block, num_warps=16 if block > 8192 else 4)
        ctx.save_for_backward(hidden, weight, rows)
        return losses.mean()

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, scale):
        hidden, weight, grad = ctx.saved_tensors
        # Scale the smaller results rather than copying the full vocabulary matrix.
        return (grad @ weight).mul_(scale), (grad.T @ hidden).mul_(scale), None


@triton.jit
def _rotate(X, C, S, Grad, Out, T, H: tl.constexpr, W: tl.constexpr,
            EPS: tl.constexpr, BACK: tl.constexpr):
    # Q/K normalization and pairwise rotary embedding in a single pass.
    row = tl.program_id(0)
    col = tl.arange(0, W // 2)
    idx = row * W + 2 * col
    x = tl.load(X + idx).to(tl.float32)
    y = tl.load(X + idx + 1).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x*x + y*y, 0) / W + EPS)
    pos = ((row // H) % T) * (W // 2) + col
    c, s = tl.load(C + pos), tl.load(S + pos)
    if BACK:
        u = tl.load(Grad + idx).to(tl.float32)
        v = tl.load(Grad + idx + 1).to(tl.float32)
        a, b = u*c + v*s, v*c - u*s
        proj = tl.sum(a*x + b*y, 0) * inv * inv / W
        left, right = (a - x*proj)*inv, (b - y*proj)*inv
    else:
        left, right = (x*c - y*s)*inv, (x*s + y*c)*inv
    tl.store(Out + idx, left)
    tl.store(Out + idx + 1, right)


class Rotate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cos, sin, eps):
        b, t, h, w = x.shape
        if (w not in (32, 64, 128) or cos.shape != (t, w//2) or sin.shape != cos.shape
                or not all(v.is_contiguous() for v in (x, cos, sin))):
            raise ValueError("Unsupported Q/K layout")
        ctx.save_for_backward(x, cos, sin)
        ctx.eps = eps
        out = torch.empty_like(x)
        _rotate[(b*t*h,)](x, cos, sin, x, out, t, h, w, eps, False, num_warps=1)
        return out

    @staticmethod
    def backward(ctx, grad):
        x, cos, sin = ctx.saved_tensors
        b, t, h, w = x.shape
        dx = torch.empty_like(x)
        _rotate[(b*t*h,)](x, cos, sin, grad.contiguous(), dx, t, h, w, ctx.eps, True, num_warps=1)
        return dx, None, None, None


def _block(block, x, x0, cos, sin):
    attn = block.attn
    b, t, width = x.shape
    x = block.lam_resid*x + block.lam_x0*x0
    h = rms_norm(x, block._eps)
    q = attn.q_proj(h).view(b, t, attn.n_head, attn.head_dim)
    k = attn.k_proj(h).view(b, t, attn.n_kv_head, attn.head_dim)
    v = attn.v_proj(h).view(b, t, attn.n_kv_head, attn.head_dim)
    q = Rotate.apply(q, cos, sin, block._eps)
    k = Rotate.apply(k, cos, sin, block._eps)
    # Reject the quadratic math fallback, including during checkpoint recomputation.
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.CUDNN_ATTENTION]):
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                          v.transpose(1, 2), is_causal=True,
                                          enable_gqa=attn.n_head != attn.n_kv_head)
    x = x + attn.o_proj(y.transpose(1, 2).reshape(b, t, width))
    return x + block.mlp(rms_norm(x, block._eps))


class FastDecoder(Nano1M):
    def __init__(self, cfg, checkpointing=False):
        if cfg.smear or cfg.logit_softcap or cfg.head_dim not in (32, 64, 128) or cfg.vocab_size > 32768:
            raise ValueError("Fast path requires Native heads of width 32/64/128 and vocab <= 32768")
        super().__init__(cfg)
        self.checkpointing = checkpointing

    def forward(self, idx, targets, selected=None):
        t = idx.size(1)
        if not 0 < t <= self.cfg.max_seq_len or not idx.is_cuda:
            raise ValueError("Invalid CUDA training input")
        x = x0 = rms_norm(self.embed(idx), self._eps)
        cos, sin = self.cos[:t], self.sin[:t]
        for block in self.blocks:
            if self.checkpointing and self.training:
                # This graph has no stochastic layers.
                x = checkpoint(_block, block, x, x0, cos, sin,
                               use_reentrant=False, preserve_rng_state=False)
            else:
                x = _block(block, x, x0, cos, sin)
        x = x.flatten(0, 1)
        if selected is not None:
            x = x.index_select(0, selected)
        hidden = rms_norm(x, self._eps).bfloat16()
        return None, LinearCE.apply(hidden, self.embed.weight.bfloat16(), targets.reshape(-1))

from .ranker import Comparator, ROOT, pairs
import torch, time


def sample(n):
    scales = 10 ** torch.randint(0, 13, (n,))
    a = torch.randint(0, 10**12, (n,)) % scales
    b = torch.randint(0, 10**12, (n,)) % scales
    k = 10 ** torch.randint(0, 12, (n,))
    b = torch.where(
        torch.rand(n) < 0.62,
        (a // (10 * k) * 10 + torch.randint(0, 10, (n,))) * k + b % k,
        b,
    )
    b = torch.where(torch.rand(n) < 0.1, a, b)
    sign = 1 - 2 * torch.randint(0, 2, (n,))
    a = a * sign
    b = b * torch.where(torch.rand(n) < 0.12, -sign, sign)
    return pairs(a, b), torch.sign(a - b) + 1


def train():
    torch.manual_seed(741493)
    torch.set_num_threads(3)
    m = Comparator()
    opt = torch.optim.AdamW(m.parameters(), lr=0.009)
    t = time.perf_counter()
    for step in range(1, 3001):
        x, y = sample(384)
        loss = torch.nn.functional.cross_entropy(m(x), y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        if step % 300 == 0:
            with torch.no_grad():
                x, y = sample(5000)
                conf, pred = m(x).softmax(-1).max(-1)
                print(
                    step,
                    float(loss.detach()),
                    int((pred != y).sum()),
                    int((conf < 0.98).sum()),
                    time.perf_counter() - t,
                    flush=True,
                )
            if step == 1800:
                opt.param_groups[0]["lr"] = 0.002
    torch.save(m.state_dict(), ROOT / "order.pt")


if __name__ == "__main__":
    train()

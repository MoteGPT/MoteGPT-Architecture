"""Train on symbolic field layouts. No benchmark/test inputs required."""

from .span_reader import SpanReader, PATH
import random, torch


def batch(r, n):
    data = []
    answers = []
    for _ in range(n):
        seq = [4] + r.choice([[], [], [5]]) + [2]
        answer = 0
        count = r.randint(1, 5)
        target = r.randrange(count + 1)
        for i in range(count):
            seq += r.choice([[], [8], [7], [6], [6, 4], [7, 4]])
            seq += [3 if i == target else 4] + r.choice([[], [], [5], [8], [8, 5]])
            if i == target:
                if r.random() < 0.13:
                    seq += [7]
                    break
                answer = len(seq) + 1
            seq.append(r.choice([1, 1, 4]))
        seq.extend(r.choice([[7], [], [7, 4, 4, 1, 4, 7], [6, 4, 1, 7]]))
        data.append(seq + [0] * (64 - len(seq)))
        answers.append(answer)
    return torch.tensor(data), torch.tensor(answers)


def train():
    torch.set_num_threads(2)
    torch.manual_seed(835862)
    m = SpanReader()
    opt = torch.optim.AdamW(m.parameters(), lr=0.008)
    r = random.Random(28495)
    for step in range(700):
        x, y = batch(r, 96)
        loss = torch.nn.functional.cross_entropy(m(x), y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        if step % 100 == 99:
            with torch.no_grad():
                x, y = batch(r, 500)
                print(
                    step + 1,
                    float(loss.detach()),
                    int((m(x).argmax(-1) != y).sum()),
                    flush=True,
                )
    torch.save(m.state_dict(), PATH)


if __name__ == "__main__":
    train()

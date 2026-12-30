"""Frozen release check, new layouts and values. Save all predictions for inspection."""

from .expert_trial import OUT
from .experts import Experts
import random, json, torch
from collections import defaultdict, Counter


def run():
    torch.set_num_threads(2)
    rng = random.Random(716512)
    e = Experts()
    stats = defaultdict(Counter)
    with (OUT / "final.jsonl").open("w", encoding="utf8") as f:
        for j in range(100):
            code = f"DX-{j + 370}"
            v = rng.choice(["Sable", "Лайм", "A-6", "P32", "0205"])
            field = rng.choice(["тон", "мастер", "branch", "mode"])
            q = f"{field} {code}?"
            for k, doc, expected in [
                ("table", f"Key,other,{field}\nDX-8,abc,Lime\n{code},foo,{v}", v),
                ("text", f"Паспорт {code}. {field} = {v}.", v),
                ("reverse", f"{field} {v} assigned to {code}.", v),
                (
                    "block",
                    f"Карточка {code}\nрегион: Восток\n{field}: {v}\nбаланс: 22",
                    v,
                ),
                ("no-key", f"Карточка {code}5\n{field}: {v}", ""),
                ("unclear", f"Карточка {code} | {field}: {v} | {field}: NEW", ""),
                (
                    "prose",
                    f"Получено уведомление об объекте {code}. Его {field} на этой неделе сменился на {v}.",
                    v,
                ),
            ]:
                z = e.lookup(doc, q)
                score = (
                    "correct"
                    if expected == z.answer
                    else "wrong"
                    if z.answer
                    else "abstain"
                )
                stats[k][score] += 1
                print(
                    json.dumps(
                        [k, q, doc, expected, z.answer, z.status], ensure_ascii=False
                    ),
                    file=f,
                )
            a = rng.sample(range(-999999, 999999), 9)
            for k, q, ref in [
                ("assignment", f"vals={a}; print(sorted(vals)[-2])", sorted(a)[-2]),
                ("direct", f"print(min({a}))", min(a)),
                ("range", f"print(len(range({j}, 537, 3)))", len(range(j, 537, 3))),
                ("why", f"Почему результат max({a}) именно такой?", None),
            ]:
                hit = e.compute(q)
                pred = hit[1] if hit else None
                stats[k][
                    "correct"
                    if pred == (None if ref == None else str(ref))
                    else "wrong"
                    if hit
                    else "abstain"
                ] += 1
                print(json.dumps([k, q, ref, hit], ensure_ascii=False), file=f)
    print(dict(stats))
    (OUT / "final.json").write_text(json.dumps(stats, indent=2), encoding="utf8")


if __name__ == "__main__":
    run()

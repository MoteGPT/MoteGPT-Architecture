"""Separate template families, generated after freezing both experts."""

from .experts import Experts
from .expert_trial import OUT
import random, torch, json
from collections import Counter, defaultdict


def run():
    torch.set_num_threads(2)
    e = Experts()
    rng = random.Random(1298887)
    scores = defaultdict(Counter)

    def save(g, q, a, y, context=""):
        result = "correct" if a == y else "wrong" if y else "abstain"
        scores[g][result] += 1
        print(
            json.dumps(
                dict(
                    group=g,
                    q=q,
                    expected=a,
                    prediction=y,
                    context=context,
                    score=result,
                ),
                ensure_ascii=False,
            ),
            file=f,
        )

    with (OUT / "holdout.jsonl").open("w", encoding="utf8") as f:
        for i in range(120):
            k = f"Lot-{rng.randrange(100000, 999999)}"
            val = rng.choice(["North", "Бирюза", "Вега", "C-41", "00091"])
            field = rng.choice(["порт", "шлюз", "client", "lane", "группа"])
            q = f"{field} {k}?"
            for group, doc in [
                (
                    "block",
                    f"Box {k}\n  owner = Finch\n  {field} = {val}\n  weight = 250\n\nBox Q-99\n  {field} = South",
                ),
                ("reverse", f"Log: open\n{field} {val} относится к {k}.\nEnd."),
                (
                    "prose",
                    f"Вчера для партии {k} диспетчер подтвердил выбор. Мы решили, что {field} теперь будет {val}.",
                ),
                ("table", f"Лот;{field};вес\n{k};{val};298"),
                ("ambiguous", f"Box {k} | {field}: {val}.\nBox {k} | {field}: West."),
            ]:
                hit = e.lookup(doc, q)
                save(group, q, "" if group == "ambiguous" else val, hit.answer, doc)
            nums = rng.sample(range(-90000, 90000), 7)
            s = f"print(max({nums}))"
            for group, prompt, ref in [
                ("plain", s, max(nums)),
                (
                    "free",
                    f"Помоги разобраться, что я увижу в терминале после запуска {s}?",
                    max(nums),
                ),
                ("nested", f"print(sum(sorted({nums})[:3]))", sum(sorted(nums)[:3])),
                ("variable", f"a={nums}\nprint(max(a))", max(nums)),
            ]:
                hit = e.compute(prompt)
                save(group, prompt, str(ref), hit[1] if hit else "")
    print(dict(scores))
    (OUT / "holdout.json").write_text(json.dumps(scores, indent=2), encoding="utf8")


if __name__ == "__main__":
    run()

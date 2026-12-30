"""Post-development stress test. No score or label enters the model."""

import random, json, torch
from .experts import Experts
from .expert_trial import OUT
from .ranker import order, load


def run():
    torch.set_num_threads(2)
    rng = random.Random(478189)
    e = Experts()
    m = load()
    errors = []
    scores = {}

    def check(group, actual, expected, case):
        c = scores.setdefault(group, dict(total=0, ok=0, wrong=0, abstain=0))
        c["total"] += 1
        if actual == expected:
            c["ok"] += 1
        else:
            c["abstain" if actual in ("", None) else "wrong"] += 1
            if len(errors) < 30:
                errors.append([group, case, actual, expected])

    for i in range(500):
        n = rng.randint(3, 19)
        k = rng.randint(1, 11)
        a = rng.randint(1, 9) * 10**k * rng.choice([1, -1])
        vals = [a + rng.randrange(-500, 500) for _ in range(n)]
        check("order-boundaries", order(m, vals), sorted(vals), vals)
    for i in range(300):
        k = f"ZZ-{i + 1100}"
        val = rng.choice(["Мята", "Север", "Медь", "Garnet", "104", "J-054"])
        field = rng.choice(
            ["оттенок", "склад", "категория", "marker", "route", "stage"]
        )
        q = f"{field} {k}?"
        group = i % 5
        rec = [
            f"Unit {k} | {field} = {val} | price: 450.",
            f"Unit {k}, адрес: Москва, {field} {val}.",
            f"Unit {k}. {field}: {val}.",
            f"Unit {k}: {field} is {val}.",
            f"Unit {k}, {field}: {val}, статус: принят.",
        ][group]
        text = "\n".join(["Unit ZZ-0: value 503.", rec, "Unit ZZ-7: value 990."])
        check("records", e.lookup(text, q).answer, val, [text, q])
        for issue in [
            rec + "\n" + rec.replace(val, "Banana"),
            rec.replace(field, "tax"),
            rec.replace(k, k + "0"),
        ]:
            check("negative", e.lookup(issue, q).answer, "", [issue, q])
        for rec2 in [
            f"Unit {k} {field}: dark blue.",
            f"Unit {k} {field}: 12.18.",
            f"Unit {k} {field}: -75.",
        ]:
            check("unsupported", e.lookup(rec2, q).answer, "", [rec2, q])
        for rec3 in [f"{field} {val} принадлежит {k}.", f"Unit {k}\n{field}: {val}."]:
            check("outside-layout", e.lookup(rec3, q).answer, val, [rec3, q])
    print(scores)
    (OUT / "challenge.json").write_text(
        json.dumps(dict(scores=scores, examples=errors), ensure_ascii=False, indent=2),
        encoding="utf8",
    )


if __name__ == "__main__":
    run()

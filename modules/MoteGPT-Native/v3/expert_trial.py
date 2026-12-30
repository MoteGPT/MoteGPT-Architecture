"""Paired system tests. The recorded V2 answers are never supplied to experts."""

import json, random, sys, hashlib
from collections import Counter, defaultdict
import torch
from .experts import Experts
from .span_reader import PATH
from .assist import calculation
from .evidence import Document
from .pointer import load, extract

R = PATH.parents[2]
P = R / "runs/V2-pilot10-20261219"
OUT = R / "runs/experts19"


def run():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    sys.path.insert(0, str(R / "v2"))
    import morning_v2 as v

    e = Experts()
    old = load()
    results = []

    def compute(group, q, a, base=None):
        z = e.compute(q)
        before = calculation(q)
        results.append(
            dict(
                group=group,
                q=q,
                a=a,
                base=base,
                old=before == a,
                route=z[0] if z else "-",
                pred=z[1] if z else "",
                ok=bool(z and z[1] == a),
            )
        )

    def lookup(group, q, a, text, base=None, oldtest=True):
        z = e.lookup(text, q)
        before = None
        if oldtest:
            d = Document(text).lookup(q)
            before = (
                d.value
                if d.status == "verified"
                else ""
                if d.status == "ambiguous"
                else extract(old, text, q).answer
            )
        results.append(
            dict(
                group=group,
                q=q,
                a=a,
                base=base,
                old=(before == a if oldtest else None),
                route=z.status,
                pred=z.answer,
                quote=z.quote[:96],
                ok=z.answer == a,
                doc_sha=hashlib.sha256(text.encode()).hexdigest(),
            )
        )

    counts = Counter()
    for r in map(json.loads, (P / "start.jsonl").read_bytes().splitlines()):
        if r["suite"] == "Новые задачи":
            compute(r["group"], r["q"], r["a"], r["ok"])
        if r["suite"] == "Поиск кода":
            width = int(r["group"])
            ids, ans = v.retrieval(width, counts[width])
            counts[width] += 1
            j = ids.index(7375)
            assert r["a"] == v.TOKEN.decode(ans[:-1])
            lookup(
                str(width),
                v.TOKEN.decode(ids[j + 1 : -2]),
                r["a"],
                v.TOKEN.decode(ids[2 : j - 1]),
                r["ok"],
            )
    for r in json.loads((P / "transfer-start.json").read_bytes()):
        if r["group"] == "Python":
            compute("transfer-py", r["q"], r["a"], r["ok"])
        if r["pair"]:
            present = r["group"].endswith("есть")
            lookup(
                "present" if present else "absent",
                r["q"],
                r["a"] if present else "",
                r["context"],
                r["ok"],
            )
    rng = random.Random(254191)
    for i in range(600):
        n = rng.randint(2, 16)
        power = rng.randint(1, 12)
        x = rng.randint(-(10**power), 10**power)
        nums = [
            x + rng.randint(-12, 12) if i % 2 else rng.randint(-(10**power), 10**power)
            for _ in range(n)
        ]
        j = rng.randrange(-n, n)
        op, ref = [("min", min(nums)), ("max", max(nums)), ("sorted", sorted(nums)[j])][
            i % 3
        ]
        expr = f"{op}({nums})" + (f"[{j}]" if op == "sorted" else "")
        compute("signed", f"Что выведет программа: print({expr})?", str(ref))
    for i in range(200):
        a, b, c = rng.sample(range(1000, 9999), 3)
        k = f"REF-{a}"
        field, val = rng.choice(
            [
                ("тариф", "Базовый"),
                ("отдел", "Альфа"),
                ("sector", "Lima"),
                ("batch", "R-815"),
                ("партия", "0031"),
            ]
        )
        q = f"{field} {k}?"
        rec = f"Item {k} | zone: {b} | {field}: {val} | price: {c}."
        doc = f"Item Z-{c} | {field}: Gamma. " + rec + f" Item AS-{b} | {field}: Delta."
        lookup("unseen-field", q, val, doc)
        lookup("conflicting", q, "", doc + "\n" + rec.replace(val, "Red"))
        lookup("missing-field", q, "", doc.replace(rec, f"Item {k} | price: {c}."))
    for length in (2048, 65536):
        chunks = [
            f"Item AX-{i} | sector: Unit-{rng.randint(10000, 99999)} | price: {rng.randint(101, 999)}."
            for i in range(5200)
        ]
        ids = v.TOKEN.encode("\n".join(chunks)).ids[:length]
        text = v.TOKEN.decode(ids)
        print("document", len(v.TOKEN.encode(text).ids))
        n = len(text.splitlines()) - 1
        for i in range(42):
            j = (n - 1) * i // 41
            lookup(
                f"long-{length}",
                f"Which sector for AX-{j}?",
                chunks[j].split()[4],
                text,
                oldtest=False,
            )
    groups = defaultdict(list)
    for r in results:
        groups[r["group"]].append(r)
    summary = {
        g: dict(
            n=len(rs),
            base=sum(bool(r["base"]) for r in rs) if rs[0]["base"] != None else None,
            old=sum(bool(r["old"]) for r in rs) if rs[0]["old"] != None else None,
            correct=sum(r["ok"] for r in rs),
            routes=dict(Counter(r["route"] for r in rs)),
        )
        for g, rs in groups.items()
    }
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    (OUT / "scores.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf8"
    )
    (OUT / "answers.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results),
        encoding="utf8",
    )


if __name__ == "__main__":
    run()

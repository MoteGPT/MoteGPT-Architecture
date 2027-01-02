"""Import specific historical text revisions for a private engineering pilot.

No legacy token arrays, model weights, test answers or web requests are used.
"""
from pathlib import Path
import hashlib
import json

from .corpus import norm
from .files import publish, read, sha, write

V2 = "72a35ef610232bfcb89c578c3daa0d49886feff0cbee065cd0f66f59ba55472c"
GOLD = "ded7b9f10c5bc318863358527c4f1ccd820bb9c0ebed0fa91cb28d2529547e0c"


def verify(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Unrecognized local data revision: {path.name}")
    return path


def rows(path):
    with path.open(encoding="utf8") as f:
        for line in f:
            yield json.loads(line)


def group(text):
    return hashlib.sha256(norm(text).encode()).hexdigest()


def import_local(root: Path, destination: Path):
    v2 = root/"continuation_data/v2-sft"
    gold = root/"MoteLab/NanRU/ready20"
    control = root/"MoteLab/Kaggle41/weights"
    meta = read(verify(v2/"manifest.json", V2))
    other = read(verify(gold/"manifest.json", GOLD))
    data = {n: verify(v2/n, m["sha256"]) for n, m in meta["outputs"].items() if n.endswith(".jsonl")}
    extra = verify(gold/"instruction.jsonl", other["instruction"]["jsonl"])
    # Only prompt hashes are retained for exclusion. No question is included in an artifact.
    protected = {group(r["prompt"]) for r in rows(verify(control/"requests.jsonl",
        "866bce1b0d76744805b273cb909b57fe27b8dc4f254c9e9dfb3db2ea1aa52cd9"))}
    protected.update(group(r["q"]) for r in read(verify(control/"new.json",
        "2d19dde22afb66138aeeee1680798cefd6059b1b30dca4c53e9145d87c00392f")))
    protected.update(group(r["q"]) for r in rows(data["test.jsonl"]))
    summary = {"v2_manifest": V2, "ready20_manifest": GOLD, "excluded": 0, "kept": 0,
               "scope": "Private engineering pilot. Verify upstream terms before redistribution."}
    with publish(destination) as stage, (stage/"local.jsonl").open("x", encoding="utf8", newline="\n") as out:
        def add(key, prompt, answer, lang, src, license_note, split, identifier):
            if key in protected:
                summary["excluded"] += 1
                return
            record = {"id": identifier, "group": key, "lang": lang, "source": src,
                      "license": license_note, "split": split, "messages": [
                          {"role":"user","content":prompt}, {"role":"assistant","content":answer}]}
            out.write(json.dumps(record, ensure_ascii=False, separators=(",",":"))+"\n")
            summary["kept"] += 1

        for name, split in (("val.jsonl", "validation"), ("train.jsonl", "train")):
            for r in rows(data[name]):
                if r["src"] not in {"ru_chat", "en_chat", "math", "python"}:
                    continue
                q = r["q"]
                context = r["context"]
                prompt = q+"\n\n"+context if context else q
                key = group(q)
                if r["src"] == "math":
                    # Preserve the upstream template split.
                    key = "math-"+r["provenance"]["template_id"]
                    if group(q) in protected:
                        continue
                add(key, prompt, r["a"], r["lang"], r["provenance"]["repo"],
                    meta["sources"][r["src"]]["license_and_terms"], split, "v2-"+r["content_id"])
        for r in rows(extra):
            if r["source"] == "ru_turbo_alpaca" and len(r["turns"]) == 2:
                q, a = r["turns"]
                add(group(q), q, a, "ru", "https://huggingface.co/datasets/IlyaGusev/ru_turbo_alpaca",
                    "Ilya Gusev, CC-BY-4.0, filtered in local ready20, instruction subset", "train",
                    "ready20-"+r["hash"])
        out.flush()
        summary["sha256"] = sha(stage/"local.jsonl")
        write(stage/"import.json", summary)
    return summary

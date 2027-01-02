"""Independent, private dialogue-mix experiment from a pinned local archive."""
from collections import Counter
import json
from pathlib import Path
import random

from .codec import Codec
from .corpus import norm, verify_data
from .files import ROOT, publish, read, sha, write
from .import_local import group, rows, verify

DIALOGUE = "6ab189ab2086a81ef13e9e3fdcefcbc2500785e9174c40998dc8095df8351f3f"
SOCIAL = "97f76a57908818772409606ec381bd238647959e639fea224a55e54a10358b93"


def import_dialogue(root: Path, source: Path, data: Path, out: Path):
    info = verify_data(data)
    if info["profile"]!="pilot" or info["task"]!="pretrain" or sha(source)!=info["source_sha256"]:
        raise ValueError("Expected the same local Pilot text source as pretraining")
    codec = Codec.load(data/"tokenizer.json")
    archive = root/"MoteLab/Ru500"
    d = archive/"sft5m"
    m = read(verify(d/"manifest.json",DIALOGUE))
    chat = verify(d/"train.jsonl",m["files"]["train"]["jsonl"]["sha256"])
    social = verify(archive/"sft/social/train.jsonl",SOCIAL)
    w = root/"MoteLab/Kaggle41/weights"
    protected = {norm(x["prompt"]) for x in rows(verify(w/"requests.jsonl",
        "866bce1b0d76744805b273cb909b57fe27b8dc4f254c9e9dfb3db2ea1aa52cd9"))}
    protected.update(norm(x["q"]) for x in read(verify(w/"new.json",
        "2d19dde22afb66138aeeee1680798cefd6059b1b30dca4c53e9145d87c00392f")))
    probes = ROOT/"examples/diagnostic.jsonl"
    protected.update(norm(msg["content"]) for x in rows(probes) for msg in x["messages"] if msg["role"]=="user")
    controls = []
    rng = random.Random(631)
    for r in rows(source):
        if r["split"]=="validation":
            protected.add(norm(r["messages"][0]["content"]))
            controls.append(r)
    training = []
    counts = Counter()

    def append(record, kind):
        if any(norm(msg["content"]) in protected for msg in record["messages"] if msg["role"]=="user"):
            counts["excluded_prompt"]+=1
            return
        if len(codec.conversation(record["messages"])[0]) > 224:
            counts["long"]+=1
            return
        counts[kind]+=1
        training.append(record)

    for r in rows(source):
        # Keep a sample of the original mixed RU/EN instructions for retention.
        if r["split"]=="train" and rng.random()<.30:
            append(r,"replay")
    for path in (social,chat):
        for r in rows(path):
            src = r.get("source","social")
            if src not in {"social","sib","oasst2","toloka"}:
                continue
            if rng.random() > {"social":.53,"sib":.35,"oasst2":1.0,"toloka":1.0}[src]:
                continue
            turns = r["turns"]
            if len(turns)<2 or len(turns)%2 or any(not t.strip() for t in turns):
                counts["incomplete"]+=1
                continue
            # Archived turns were lowercased. Restore initial case on part of the mix.
            if rng.random()<.65:
                turns = [t[0].upper()+t[1:] for t in turns]
            msgs = [{"role":"assistant" if j%2 else "user","content":t} for j,t in enumerate(turns)]
            append({"id":"dialogue-"+r["id"],"lang":"ru","group":group(turns[0]),
                    "source":"Ru500 social synthetic fixtures" if src=="social" else m["sources"][src],
                    "license":"Local project fixtures" if src=="social" else "Private experiment only, upstream terms unverified",
                    "split":"train","messages":msgs},src)

    with publish(out) as stage:
        with (stage/"chat.jsonl").open("x",encoding="utf8",newline="\n") as f:
            for r in controls+training:
                f.write(json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n")
        receipt = {"seed":631,"before_final_filters":dict(counts),"social_sha":SOCIAL,
                   "dialogue_manifest":DIALOGUE,"protected_probes":sha(probes),"original":sha(source),
                   "validation_records":len(controls),"sha256":sha(stage/"chat.jsonl"),
                   "scope":"Private exploratory candidate. Validation covers original instructions only."}
        write(stage/"import.json",receipt)
    return receipt

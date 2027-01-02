"""Bounded local JSONL preparation for engineering runs, not a web-scale crawler."""
from __future__ import annotations

from array import array as packed_array
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
import unicodedata

import numpy as np
import tokenizers

from .codec import BOS, EOS, PAD, TEMPLATE, Codec
from .files import PROFILES, checked, publish, read, seal, sha

DATA = "mote-data-1"
PRIVATE = re.compile(r"[\w.+-]+@[\w.-]+\.[a-z]{2,}|(?:\+?\d[ ()-]*){10,}|"
                     r"(?i:api[_ -]?key|password|пароль)\s*[:=]\s*\S+", re.I)
MAX_INPUT = 256 * 1024**2
MAX_ROWS = 100_000


def norm(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def texts(row):
    if "text" in row:
        return [row["text"]]
    return [m["content"] for m in row["messages"]]


def load_rows(path):
    if path.stat().st_size > MAX_INPUT:
        raise ValueError("Use a smaller pilot input (up to 256 MiB)")
    ids = set()
    with path.open(encoding="utf-8-sig") as file:
        for i, line in enumerate(file, 1):
            if len(line) > 262144 or i > MAX_ROWS:
                raise ValueError(f"Pilot input exceeds bounds at row {i}")
            row = json.loads(line)
            required = ("id", "group", "lang", "source", "license", "split")
            if not all(isinstance(row.get(k), str) and row[k].strip() for k in required):
                raise ValueError(f"Missing identity/provenance on row {i}")
            if row["split"] not in ("train", "validation", "exclude") or row["lang"] not in ("ru", "en"):
                raise ValueError(f"Invalid language or split on row {i}")
            if row["id"] in ids:
                raise ValueError(f"Repeated ID on row {i}")
            ids.add(row["id"])
            if ("text" in row) == ("messages" in row):
                raise ValueError(f"Expected text or messages on row {i}")
            if "messages" in row:
                messages = row["messages"]
                if not isinstance(messages, list) or not messages or len(messages) % 2 or any(
                    m.get("role") != ("assistant" if j % 2 else "user") for j, m in enumerate(messages)
                ):
                    raise ValueError(f"Expected alternating user/assistant pairs on row {i}")
            if any(not isinstance(t, str) or not t.strip() for t in texts(row)):
                raise ValueError(f"Empty content on row {i}")
            yield row


def shingles(s):
    words = s.split()
    if len(words) < 12:
        return set()
    return {hashlib.blake2b(" ".join(words[j:j+4]).encode(), digest_size=8).digest()
            for j in range(len(words)-3)}


def holdout_keys(row):
    for kind, value in (("group", row["group"]), ("prompt", texts(row)[0])):
        yield hashlib.sha256((kind+"\0"+norm(value)).encode("utf8")).hexdigest()


def protected_keys(path):
    return {key for row in load_rows(path) if row["split"] != "train" for key in holdout_keys(row)}


def split_rows(path: Path, parent_keys=None):
    """Reserve excluded/validation groups first. Near-duplicate search is heuristic."""
    rows = sorted(load_rows(path), key=lambda r: (("exclude", "validation", "train").index(r["split"]), r["id"]))
    out = {"train": [], "validation": []}
    groups, prompts, exact, dropped = {}, {}, set(), Counter()
    index, accepted = defaultdict(list), []
    for row in rows:
        split = row["split"]
        if split == "train" and parent_keys and any(k in parent_keys for k in holdout_keys(row)):
            dropped["pretrain_holdout"] += 1
            continue
        parts = texts(row)
        s = norm("\n".join(parts))
        prompt = norm(parts[0])
        key = norm(row["group"])
        # Claim even a rejected held-out row so a matching group cannot reappear in train.
        owner = groups.setdefault(key, split)
        prompt_owner = prompts.setdefault(prompt, split)
        if split != "exclude" and (owner != split or prompt_owner != split):
            dropped["protected_group_or_prompt"] += 1
            continue
        if s in exact:
            dropped["duplicate"] += 1
            continue
        exact.add(s)
        if split != "exclude" and (PRIVATE.search(s) or "\ufffd" in s or "\x00" in s):
            dropped["possible_private_or_corrupt"] += 1
            continue
        grams = shingles(s)
        signatures = sorted(grams)[:10]
        candidates = {i for sig in signatures for i in index[sig]}
        if split != "exclude" and any(
            len(grams & accepted[i]) >= 0.82 * len(grams | accepted[i]) for i in candidates
        ):
            dropped["near_duplicate"] += 1
            continue
        if grams:
            for sig in signatures:
                index[sig].append(len(accepted))
            accepted.append(grams)
        if split != "exclude":
            out[split].append(row)
        else:
            dropped["reserved"] += 1
    if not all(out.values()):
        raise ValueError("No independent train and validation rows remain")
    return out, dict(dropped)


def array(path, values):
    np.save(path, np.asarray(values, dtype="<u2"), allow_pickle=False)


def prepare(path: Path, destination: Path, profile: str, *, sft_from: Path | None = None,
            parent_input: Path | None = None):
    shape = PROFILES[profile]
    context = shape["context"]
    source_sha = sha(path)
    protected=set()
    if sft_from:
        base = verify_data(sft_from)
        if base["profile"] != profile or base["task"] != "pretrain":
            raise ValueError("Pretraining data and SFT profile differ")
        if "holdout.sha256" in base["files"]:
            protected = set((sft_from/"holdout.sha256").read_text("ascii").splitlines())
        else:
            # Old pilot manifests can recover the same protected groups from
            # the original JSONL only after checking its stored digest.
            raw = parent_input or (path if source_sha==base["source_sha256"]
                                   else sft_from.parent/"source/local.jsonl")
            if not raw.is_file() or sha(raw)!=base["source_sha256"]:
                raise ValueError("For legacy data provide --parent-input with the original pretraining JSONL")
            protected = protected_keys(raw)
        if not protected:
            raise ValueError("Missing validation exclusions for parent")
    elif parent_input:
        raise ValueError("--parent-input requires --sft-from")
    rows,dropped = split_rows(path,protected)
    if not sft_from:
        protected = protected_keys(path)
    if sha(path) != source_sha:
        raise ValueError("Input changed during preparation")
    if sft_from:
        codec = Codec.load(sft_from / "tokenizer.json")
    else:
        codec = Codec.train((t for row in rows["train"] for t in texts(row)), shape["vocab"])
    if profile not in ("tiny", "tiny-loop") and len(codec.raw) != shape["vocab"]:
        raise ValueError(f"Only {len(codec.raw)} active IDs. Add diverse training data before scaling.")
    metadata = dict(schema=DATA, profile=profile, shape=shape, source_sha256=source_sha,
                    task="sft" if sft_from else "pretrain", template=TEMPLATE,
                    tokenizers=tokenizers.__version__, active_ids=len(codec.raw), dropped=dropped,
                    splits={}, provenance=[], order_seed=20261230)
    if sft_from:
        metadata["parent"] = sha(sft_from / "manifest.json")
    sources = set()
    with publish(destination) as stage:
        if not sft_from:
            (stage/"holdout.sha256").write_bytes(("".join(k+"\n" for k in sorted(protected))).encode("ascii"))
        codec.save(stage / "tokenizer.json")
        if sft_from and sha(stage / "tokenizer.json") != base["files"]["tokenizer.json"]:
            raise ValueError("Tokenizer changed during reuse")
        for j, (name, records) in enumerate(rows.items()):
            random.Random(metadata["order_seed"]+j).shuffle(records)
            # Keep millions of PADs in two bytes each rather than a list of Python references.
            ids, mask, langs, kept = packed_array("H"), bytearray(), defaultdict(list), []
            stats = defaultdict(Counter)
            for r in records:
                if "messages" in r:
                    seq, labels = codec.conversation(r["messages"])
                else:
                    if sft_from:
                        raise ValueError("SFT requires messages, not raw text")
                    seq = [BOS, *codec.encode(r["text"]), EOS]
                if sft_from:
                    if len(seq) > context:
                        dropped["oversize_"+name] = dropped.get("oversize_"+name, 0) + 1
                        continue
                    mask.extend(int(x != -100) for x in labels)
                    mask.extend(bytes(context-len(seq)))
                    seq.extend([PAD] * (context-len(seq)))
                ids.extend(seq)
                if name == "validation" and not sft_from:
                    langs[r["lang"]].extend(seq)
                kept.append(r["id"])
                sources.add((r["source"], r["license"]))
                st = stats[r["lang"]]
                st["rows"] += 1
                for text in texts(r):
                    t = codec.encode(text)
                    if codec.decode(t) != text:
                        raise ValueError(f"Tokenizer failed roundtrip on {r['id']}")
                    st["characters"] += len(text)
                    st["bytes"] += len(text.encode())
                    st["text_tokens"] += len(t)
            if sft_from:
                ids.append(PAD)
                mask.append(0)
                np.save(stage / f"{name}.mask.npy", np.frombuffer(mask, dtype=np.uint8), allow_pickle=False)
            windows, tail = divmod(len(ids)-1, context)
            if windows < 1:
                raise ValueError(f"Insufficient {name} rows for context {context}")
            array(stage / f"{name}.npy", ids)
            for lang, tokens in langs.items():
                if len(tokens) > context:
                    array(stage / f"validation-{lang}.npy", tokens)
            for st in stats.values():
                st["tokens_per_character"] = round(st["text_tokens"]/st["characters"], 5)
            metadata["splits"][name] = dict(rows=len(kept), windows=windows,
                targets=sum(mask) if sft_from else windows*context, tail=tail,
                ids_sha256=hashlib.sha256(json.dumps(kept).encode()).hexdigest(), languages=dict(stats))
        metadata["provenance"] = [dict(source=s, license=l) for s,l in sorted(sources)]
        seal(stage, metadata)
    return verify_data(destination)


def verify_data(directory):
    m = read(directory / "manifest.json")
    required = {"train.npy", "validation.npy", "tokenizer.json"}
    if m["task"] == "sft":
        required.update(("train.mask.npy", "validation.mask.npy"))
    elif m["task"] == "pretrain":
        required.update(k for k in m["files"] if k in {"validation-ru.npy", "validation-en.npy", "holdout.sha256"})
    else:
        raise ValueError("Unknown training task")
    m = checked(directory, DATA, required)
    if PROFILES[m["profile"]] != m["shape"] or m["template"] != TEMPLATE:
        raise ValueError("Profile or template drift")
    return m

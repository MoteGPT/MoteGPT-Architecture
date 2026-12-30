from pathlib import Path
import json, re, hashlib, random, unicodedata
from collections import Counter
from tokenizer_v2 import load_tokenizer
from data_contract import SPECIAL, sha, validate_example

R = Path(__file__).resolve().parents[1]
P = R / "continuation_data/pilot10"
RAW = P / "raw"
TOK = load_tokenizer()


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    t = path.with_suffix(path.suffix + ".tmp")
    t.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
    t.replace(path)


def lines(path):
    with path.open(encoding="utf-8-sig") as f:
        for line in f:
            yield json.loads(line)


def norm(x):
    return " ".join(unicodedata.normalize("NFKC", x).lower().replace("ё", "е").split())


def words(x):
    return re.findall(r"\w+", norm(x))


def enc(x):
    return TOK.encode(x).ids


def fingerprint(x):
    return hashlib.sha256(x.encode()).hexdigest()


bad = re.compile(
    r'[\x00-\x08\x0b\x0c\x0e-\x1f\u202a-\u202e\u2066-\u2069\ufffd]|[\w.+-]+@[\w-]+\.[\w.-]+|-----BEGIN .*PRIVATE KEY|(?:password|api_key)\s*=\s*["\'][^"\']{8,}|(?:\+7|8)[ -]?\(?\d{3}\)?[ -]?\d{3}[- ]?\d{2}[- ]?\d{2}|(.)\1{20}',
    re.I,
)


class Guard:
    def __init__(self):
        self.exact = set()
        self.spans = set()
        for f in [
            R / "runs/V2-comparison-20261219/before.jsonl",
            R / "continuation_data/eval_integrity_v1/dev.jsonl",
        ]:
            for x in lines(f):
                for text in [x.get("q", ""), x.get("context", ""), str(x.get("a", ""))]:
                    if not text:
                        continue
                    if text == x.get("q"):
                        self.exact.add(norm(text))
                    w = words(text)
                    for j in range(len(w) - 9):
                        self.spans.add(tuple(w[j : j + 10]))

    def overlap(self, x):
        if norm(x) in self.exact:
            return True
        w = words(x)
        return any(tuple(w[j : j + 10]) in self.spans for j in range(len(w) - 9))

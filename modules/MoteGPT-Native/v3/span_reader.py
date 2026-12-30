"""Query-conditioned token pointer for short labelled records inside long documents."""

import re
from dataclasses import dataclass
from pathlib import Path
import torch
from torch import nn
from .evidence import clean, CONTROL, MAX_BYTES, ID
from .pointer import FIELDS

PATH = Path(__file__).parent / "results" / "span_reader.pt"
TOK = re.compile(r"[^\W_]+(?:[-_][^\W_]+)*|[=:#,;|.!?№]")
ALIASES = {
    **FIELDS,
    "шкафа": "cabinet",
    "шкаф": "cabinet",
    "ячейки": "ячейка",
    "заказа": "заказ",
    "заявки": "заявка",
    "пропуска": "пропуск",
    "цвета": "цвет",
    "температура": "температура",
}
STOP = set(
    "в на у по с за and is a the it for of to from an return only or output please what which find assigned number just или только число номер верни какой какая каков найди данными нет данных как укажи для это".split()
)


def tag(w):
    w = clean(w)
    return ALIASES.get(w, w)


@dataclass(frozen=True)
class Hit:
    status: str
    answer: str = ""
    quote: str = ""
    line: int = 0
    confidence: float = 0.0


class SpanReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(9, 24, padding_idx=0)
        self.rnn = nn.GRU(24, 24, batch_first=True, bidirectional=True)
        self.head = nn.Linear(48, 1)

    def forward(self, x):
        h, _ = self.rnn(self.embedding(x))
        score = self.head(h).squeeze(-1).masked_fill((x != 1) & (x != 4), -100)
        return torch.cat([score.new_zeros(len(x), 1), score], 1)


def load():
    m = SpanReader()
    m.load_state_dict(torch.load(PATH, map_location="cpu", weights_only=True))
    return m.eval()


def encode(tokens, key, labels):
    def sym(w):
        if w == key:
            return 2
        if w in labels:
            return 3
        if w in "=:#№":
            return 5
        if w in ",;|":
            return 6
        if w in ".!?":
            return 7
        if w in (
            "равен",
            "равна",
            "is",
            "equals",
            "хранит",
            "содержит",
            "has",
            "stores",
        ):
            return 8
        if ID.fullmatch(w):
            return 1
        return 4

    return [sym(w) for w in tokens]


class Index:
    def __init__(self, text):
        if not text or len(text.encode("utf8")) > MAX_BYTES or CONTROL.search(text):
            raise ValueError("Invalid document")
        self.text = text
        self.ids = {}
        for i, m in enumerate(ID.finditer(text)):
            if i >= 160000:
                raise ValueError("Too many identifiers")
            k = clean(m.group())
            self.ids[k] = m.span() if k not in self.ids else None

    @torch.inference_mode()
    def read(self, model, q):
        if not q or len(q) > 2000 or CONTROL.search(q):
            return Hit("unsupported")
        keys = set(ID.findall(clean(q)))
        if len(keys) != 1:
            return Hit("unsupported")
        key = keys.pop()
        if key not in self.ids:
            return Hit("absent_key")
        if not self.ids[key]:
            return Hit("ambiguous")
        start, end = self.ids[key]
        # Flat delimited tables only. First column is the unique key.
        header_line = self.text[:512].partition("\n")[0].strip()
        delim = next((d for d in (";", "\t", ",") if d in header_line), None)
        if delim and "\n" in self.text[:512]:
            cols = [tag(s.strip()) for s in header_line.split(delim)]
            if 2 <= len(cols) <= 32 and all(c.isalpha() for c in cols):
                begin = self.text.rfind("\n", 0, start) + 1
                line = self.text[begin : begin + 1024].partition("\n")[0].strip()
                values = [v.strip() for v in line.split(delim)]
                if (
                    len(cols) != len(values)
                    or clean(values[0]) != key
                    or len(line) >= 1023
                    or '"' in self.text
                ):
                    return Hit("uncertain")
                targets = [
                    i
                    for i, c in enumerate(cols)
                    if i
                    and c
                    in {
                        tag(w)
                        for w in TOK.findall(q)
                        if w.isalpha() and tag(w) not in STOP
                    }
                ]
                if len(targets) != 1:
                    return Hit("ambiguous")
                value = values[targets[0]]
                if not re.fullmatch(r"\w+(?:[-_]\w+)*", value):
                    return Hit("uncertain")
                return Hit("table", value, line, self.text.count("\n", 0, start) + 1)
        # Bound the search by the next occurrence of the same record header.
        left = self.text.rfind("\n", 0, start) + 1
        prefix = self.text[max(left, start - 256) : start]
        tail = self.text[end : end + 512]
        # Normalise unambiguous inverted statements and heading + field blocks
        # into the training layout. Always cite the original input, never the rewrite.
        reverse = re.fullmatch(
            r"(?P<field>[^\W\d_]+)\s*[:=]?\s+(?P<value>[\w-]+)\s+(?:принадлежит|относится к|belongs to|assigned to|for)\s+",
            prefix,
            re.I,
        )
        if (
            reverse
            and len(prefix) == start - left
            and re.match(r"^[.]?[ \t]*(?:\r?\n|\Z)", tail)
        ):
            if not TOK.fullmatch(reverse["value"]):
                return Hit("unsupported")
            body = reverse["field"] + ": " + reverse["value"]
            line_end = self.text.find("\n", end)
            original = self.text[left : line_end if line_end != -1 else None].strip()
            if line_end != -1 and re.match(
                r"\s*\w+\s*[:=]", self.text[line_end + 1 : line_end + 120]
            ):
                return Hit("ambiguous")
            result = Index("Record " + key + " | " + body).read(model, q)
            if result.status != "found":
                return result
            return Hit(
                "found",
                result.answer,
                original,
                self.text.count("\n", 0, left) + 1,
                result.confidence,
            )
        if (
            re.fullmatch(r"[ \t]*[^\W\d_]+\s*[#№:=]?\s*", prefix)
            and start - left == len(prefix)
            and re.match(r"^[ \t]*\r?\n", tail)
        ):
            fields = []
            for ln in tail.splitlines()[1:]:
                if not ln.strip():
                    break
                if re.fullmatch(r"\s*[^\W\d_]+\s*[:=]\s*[\w-]+[.]?\s*", ln):
                    fields.append(ln.strip().removesuffix("."))
                elif re.match(r"\s*\w+\s*[:=]", ln):
                    return Hit("uncertain")
                else:
                    break
            if (
                not fields
                or len(tail) == 512
                and len(fields) == len(tail.splitlines()) - 1
            ):
                return Hit("uncertain")
            result = Index("Record " + key + " | " + " | ".join(fields)).read(model, q)
            if result.status != "found":
                return result
            matches = [
                j
                for j, f in enumerate(fields, 1)
                if re.split("[:=]", f)[1].strip() == result.answer
            ]
            if len(matches) != 1:
                return Hit("ambiguous")
            return Hit(
                "found",
                result.answer,
                tail.splitlines()[matches[0]].strip(),
                self.text.count("\n", 0, start) + 1 + matches[0],
                result.confidence,
            )
        header = re.search(
            r"([^\W\d_]+)\s*[#№:=]?\s*$", self.text[max(left, start - 64) : start]
        )
        if not header:
            return Hit("unsupported")
        noun = header[1]
        if tag(noun) in set(FIELDS.values()) or tag(noun) in {
            "cabinet",
            "is",
            "и",
            "or",
            "или",
        }:
            return Hit("ambiguous")
        a = start - len(header[0])
        region = self.text[end : end + 512]
        boundary = re.search(
            r"\n|(?<!\w)" + re.escape(noun) + r"\s*[#№:=]?\s*" + ID.pattern,
            region,
            re.I,
        )
        fragment = region[: boundary.start()] if boundary else region
        asked = {tag(w) for w in TOK.findall(q) if w.isalpha() and tag(w) not in STOP}
        if not asked:
            return Hit("unsupported")
        if re.match(r"^\s*[.!?]", fragment):
            # Reject a second entity introduced before the first requested label.
            prefix = []
            for w in TOK.findall(fragment):
                if tag(w) in asked:
                    break
                prefix.append(w)
            if any(ID.fullmatch(w) for w in prefix):
                return Hit("uncertain")
        # A header may end with a period. After a nonempty field list, stop at
        # a sentence break rather than including unrelated prose in the record.
        stop = next(
            (
                m.end()
                for m in re.finditer(r"[.!?](?=\s|$)", fragment)
                if re.search(r"\w", fragment[: m.start()])
            ),
            None,
        )
        if not stop and not boundary and len(region) == 512:
            return Hit("uncertain")
        if stop:
            following = TOK.findall(fragment[stop:])
            if following and tag(following[0]) in asked:
                return Hit("ambiguous")
        b = end + (stop or len(fragment))
        record = self.text[a:b].strip()
        tokens = TOK.findall(record)
        words = list(map(tag, tokens))
        if len(words) > 64 or len(words) < 4:
            return Hit("uncertain")
        labels = asked
        labels -= set(words[: words.index(key) + 1]) if key in words else set()
        if key not in words:
            return Hit("uncertain")
        labels.intersection_update(words)
        if len(labels) != 1:
            return Hit("ambiguous" if labels else "missing_field")
        feat = encode(words, key, labels)
        if feat.count(3) != 1 or feat.count(2) != 1:
            return Hit("ambiguous")
        j = feat.index(3)
        if j <= feat.index(2):
            return Hit("uncertain")
        if j and words[j - 1] in ("не", "not", "no", "старый", "old"):
            return Hit("uncertain")
        x = torch.tensor([feat + [0] * (64 - len(feat))])
        conf, k = model(x)[0].softmax(-1).max(0)
        pos = int(k) - 1
        if (
            float(conf) < 0.97
            or not j < pos <= j + 3
            or any(t not in (8, 5) for t in feat[j + 1 : pos])
        ):
            return Hit("uncertain")
        if pos + 1 < len(feat) and feat[pos + 1] not in (6, 7):
            return Hit("uncertain")
        if (
            pos + 2 < len(feat)
            and tokens[pos + 1] in (".", ",")
            and tokens[pos + 2].isdigit()
        ):
            return Hit("uncertain")
        match = list(TOK.finditer(record))[pos]
        before = record[list(TOK.finditer(record))[j].end() : match.start()]
        if re.search(r"[^\w\s:=#№]", before):
            return Hit("uncertain")
        if match.end() < len(record) and record[match.end()] not in " \t.,;|!?":
            return Hit("uncertain")
        if record[match.start() - 1 : match.start()] in ("-", "+", "/"):
            return Hit("uncertain")
        return Hit(
            "found", tokens[pos], record, self.text.count("\n", 0, a) + 1, float(conf)
        )

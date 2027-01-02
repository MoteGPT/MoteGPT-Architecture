"""One byte-level BPE for both training and serving. Role IDs never come from text."""
from __future__ import annotations

import codecs
import json
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

PAD, BOS, EOS, USER, ASSISTANT = range(5)
TEMPLATE = {"name": "mote-chat-1", "pad": PAD, "bos": BOS, "eos": EOS,
            "user": USER, "assistant": ASSISTANT}
OFFSET = 5


def _byte_map():
    # Inverse of the reversible BytesToUnicode table used by ByteLevel.
    printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
    extras = sorted(set(range(256)).difference(printable))
    return {**{chr(i): i for i in printable}, **{chr(256+i): b for i, b in enumerate(extras)}}


_BYTE = _byte_map()


class Codec:
    def __init__(self, backend: Tokenizer):
        self.backend = backend
        n = backend.get_vocab_size()
        if n < 256 or n > 65531 or backend.get_added_tokens_decoder():
            raise ValueError("Expected plain byte BPE without added tokens")
        self.raw = [b""] * OFFSET
        for i in range(n):
            word = backend.id_to_token(i)
            if not word or len(word) > 1024:
                raise ValueError("Malformed token")
            self.raw.append(bytes(_BYTE[c] for c in word))
        if not {bytes([i]) for i in range(256)}.issubset(self.raw):
            raise ValueError("Incomplete byte alphabet")

    @classmethod
    def train(cls, texts, capacity: int):
        if not 256 + OFFSET <= capacity <= 65536:
            raise ValueError("Invalid vocabulary capacity")
        bpe = Tokenizer(models.BPE())
        bpe.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        bpe.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(vocab_size=capacity-OFFSET, min_frequency=2,
                                      initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                      show_progress=False, max_token_length=96)
        bpe.train_from_iterator(texts, trainer)
        return cls(bpe)

    @classmethod
    def load(cls, path: Path):
        if path.stat().st_size > 32*1024**2:
            raise ValueError("Oversized tokenizer")
        data = json.loads(path.read_text("utf8"))
        if (data["model"]["type"] != "BPE" or data["model"].get("dropout") is not None
                or data.get("normalizer") or data.get("post_processor") or data.get("padding")
                or data.get("truncation") or data["pre_tokenizer"]["type"] != "ByteLevel"
                or data["pre_tokenizer"]["add_prefix_space"]):
            raise ValueError("Unexpected tokenizer template")
        return cls(Tokenizer.from_str(json.dumps(data, ensure_ascii=False)))

    def save(self, path: Path):
        path.write_bytes(self.backend.to_str().encode("utf8"))

    def encode(self, text: str):
        return [i+OFFSET for i in self.backend.encode(text, add_special_tokens=False).ids]

    def decode(self, ids):
        ids = list(ids)
        if any(not OFFSET <= i < len(self.raw) for i in ids):
            raise ValueError("Control or unknown ID inside text")
        return b"".join(self.raw[i] for i in ids).decode("utf8")

    def conversation(self, messages, *, prompt=False):
        """Return full IDs and aligned targets. Shift by one only in the batch loader."""
        if not messages or len(messages) % 2 != int(prompt):
            raise ValueError("Expected complete pairs, or pairs followed by one user prompt")
        ids, labels = [BOS], [-100]
        for j, msg in enumerate(messages):
            role = "assistant" if j % 2 else "user"
            if msg["role"] != role or not isinstance(msg["content"], str) or not msg["content"].strip():
                raise ValueError(f"Expected nonempty {role} at turn {j}")
            content = self.encode(msg["content"]) + [EOS]
            ids.extend([ASSISTANT if j % 2 else USER, *content])
            labels.append(-100)
            labels.extend(content if j % 2 else [-100] * len(content))
        if prompt:
            ids.append(ASSISTANT)
            labels.append(-100)
        return ids, labels


class Stream:
    """Only commit valid UTF-8 prefixes, keeping incomplete codepoints between tokens."""
    def __init__(self, codec: Codec):
        self.codec = codec
        self.decoder = codecs.getincrementaldecoder("utf-8")("strict")

    def push(self, token: int, remaining: int):
        """None rejects an invalid candidate without consuming it. Empty string may buffer."""
        if not OFFSET <= token < len(self.codec.raw) or remaining < 0:
            return None
        state = self.decoder.getstate()
        try:
            text = self.decoder.decode(self.codec.raw[token], final=remaining == 0)
        except UnicodeDecodeError:
            self.decoder.setstate(state)
            return None
        pending = self.decoder.getstate()[0]
        if pending:
            width = 2 if pending[0] < 224 else 3 if pending[0] < 240 else 4
            if width - len(pending) > remaining:
                # Even the byte-only fallback must fit before the context boundary.
                self.decoder.setstate(state)
                return None
        return text

    @property
    def complete(self):
        return not self.decoder.getstate()[0]

"""Load the checked-in 30,003-token asset used by the Nano 100M and V2 checkpoints."""
from hashlib import sha256
from pathlib import Path

from tokenizers import Tokenizer

TOKENIZER_PATH = Path(__file__).resolve().with_name("tokenizer.json")
TOKENIZER_SHA256 = "58c1e4ea3b27fbe66a2f2eabf72e77fad5257631780f6cd52543779fd0233389"
SPECIAL = {
    7374: "<|bot|>", 7375: "<|user|>", 7376: "<|sep|>",
    30000: "<|bos|>", 30001: "<|eos|>", 30002: "<|context|>",
}


def load_tokenizer():
    try:
        data = TOKENIZER_PATH.read_bytes()
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Missing the checkpoint-matched V2 tokenizer: {TOKENIZER_PATH}") from exc
    if sha256(data).hexdigest() != TOKENIZER_SHA256:
        raise ValueError(f"V2 tokenizer SHA-256 mismatch: {TOKENIZER_PATH}")
    tok = Tokenizer.from_str(data.decode("utf-8"))
    if tok.get_vocab_size() != 30003 or any(tok.id_to_token(i) != t for i, t in SPECIAL.items()):
        raise ValueError(f"V2 tokenizer control IDs do not match the checkpoint: {TOKENIZER_PATH}")
    return tok

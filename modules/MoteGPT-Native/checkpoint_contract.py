"""File and tensor contracts for local, state-dict-only checkpoints."""
from hashlib import file_digest
from pathlib import Path
import math
import os
import re

import torch

ROOT = Path(__file__).resolve().parent
BASE_PATH = ROOT / "runs/expand100/chat100.pt"
DELTA_PATH = ROOT / "v2/selected.pt"
BASE_SHA = "0a8d7676b6cac5f36e4e155da245876347403431909ff8aebfb82096ad2a5da5"
DELTA_SHA = "2f67a2f75a0428e9cb882f05e317008bcd1266078d89b87cf13e51e7c5246227"
FLOAT_DTYPES = {torch.float32, torch.float16, torch.bfloat16}
BASE_PROFILE = (30003, 768, 14, 12, 2, 64, 2688)
LEGACY_PROFILES = {(30003, 768, 14, 12, 2, 64, 2048), (4096, 128, 4, 4, 2, 32, 272)}
PROFILE_KEYS = ("vocab_size", "d_model", "n_layer", "n_head", "n_kv_head", "head_dim", "d_ff")


def checked_path(path, root):
    base = Path(root).resolve(strict=True)
    raw = Path(path).absolute()
    resolved = raw.resolve(strict=True)
    if raw != resolved or not resolved.is_file() or not resolved.is_relative_to(base):
        raise ValueError("Checkpoint is not a regular file within the allowed directory")
    if resolved.suffix != ".pt":
        raise ValueError("Unsupported checkpoint format")
    return resolved


def checked_load(path, *, root, sha256=None, max_bytes=550 * 1024**2):
    if not isinstance(sha256, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", sha256):
        raise ValueError("A reviewed SHA-256 is required to load model weights")
    p = checked_path(path, root)
    with p.open("rb") as f:
        size = os.fstat(f.fileno()).st_size
        if not 0 < size <= max_bytes:
            raise ValueError("Invalid checkpoint size")
        if file_digest(f, "sha256").hexdigest() != sha256.lower():
            raise ValueError("Checkpoint fingerprint mismatch")
        f.seek(0)
        state = torch.load(f, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise ValueError("Checkpoint must hold a state dictionary")
    return state


def check_config(cfg, profiles):
    if type(cfg) is not dict or any(type(cfg.get(k)) is not int for k in PROFILE_KEYS):
        raise ValueError("Invalid model configuration")
    profile = tuple(cfg[k] for k in PROFILE_KEYS)
    if profile not in profiles or type(cfg.get("max_seq_len")) is not int or cfg["max_seq_len"] != 512:
        raise ValueError("Unsupported model configuration")
    if not set(cfg) <= set(PROFILE_KEYS) | {"max_seq_len", "rope_theta", "eps", "tie_embeddings", "smear", "logit_softcap"}:
        raise ValueError("Unexpected model configuration keys")
    if cfg.get("rope_theta", 10000.0) != 10000.0 or cfg.get("eps", 1e-6) != 1e-6:
        raise ValueError("Unsupported model numerics")
    if any(type(cfg.get(k, d)) is not bool for k,d in (("tie_embeddings", True),("smear", False))) or not cfg.get("tie_embeddings",True):
        raise ValueError("Malformed model switches")
    cap = cfg.get("logit_softcap", 0.0)
    if type(cap) not in (int,float) or not math.isfinite(cap) or not 0 <= cap <= 64:
        raise ValueError("Invalid logit soft cap")
    return cfg


def validate_tensors(candidate, expected, *, validate_values=True):
    if not isinstance(candidate, dict) or set(candidate) != set(expected):
        raise ValueError("Checkpoint tensor keys do not match this architecture")
    for k,t in candidate.items():
        ref = expected[k]
        if type(t) is not torch.Tensor or t.shape != ref.shape or t.layout != torch.strided or t.dtype not in FLOAT_DTYPES:
            raise ValueError(f"Unsupported tensor shape, layout or type: {k}")
        if validate_values and not bool(torch.isfinite(t).all()):
            raise ValueError(f"Non-finite checkpoint tensor: {k}")

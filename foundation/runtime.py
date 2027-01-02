"""FP32 native release bundles. Use trusted local sources, never pickle at inference."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import shutil
import time

from safetensors.torch import load_file, save_file
import torch

from tools import cloud_train as trainer
from native_inference import Nano1M

from .codec import BOS, EOS, OFFSET, TEMPLATE, Codec, Stream
from .corpus import verify_data
from .files import PROFILES, checked, publish, seal, sha

BUNDLE = "mote-native-1"
WEIGHTS = "model.safetensors"
VOCAB = "tokenizer.json"


def geometry(name):
    return trainer.geometry(argparse.Namespace(**PROFILES[name]))


def source_hashes(cfg):
    hashes = {f: sha(trainer.NATIVE/f) for f in ("model.py", "native_inference.py")}
    if getattr(cfg, "passes", 1) > 1:
        hashes["depth.py"] = sha(Path(trainer.depth.__file__))
    return hashes


def checkpoint_model(checkpoint, data, manifest, device="cpu"):
    profile = manifest["profile"]
    cfg, count = geometry(profile)
    if checkpoint.stat().st_size > 16*count + 64*trainer.MIB:
        raise ValueError("Checkpoint exceeds expected size")
    # mmap avoids loading AdamW moments into RAM just to export model weights.
    payload = torch.load(checkpoint, weights_only=True, map_location="cpu", mmap=True)
    identity = payload["identity"]
    required = {"schema": 2, "model": cfg.to_dict(), "params": count,
                "native_sha": sha(trainer.NATIVE/"model.py"),
                "dataset_sha": sha(data/"manifest.json"),
                "train_sha": manifest["files"]["train.npy"],
                "validation_sha": manifest["files"]["validation.npy"],
                "train_mask_sha": manifest["files"].get("train.mask.npy"),
                "validation_mask_sha": manifest["files"].get("validation.mask.npy")}
    if getattr(cfg, "passes", 1) > 1:
        required["depth_sha"] = source_hashes(cfg)["depth.py"]
    if any(identity.get(k) != v for k, v in required.items()):
        raise ValueError("Model, dataset or tokenizer mismatch")
    if type(payload["step"]) is not int or payload["step"] < 1:
        raise ValueError("Invalid training step")
    model = trainer.depth.install(trainer.Nano1M(cfg)).eval().to(device)
    state = payload["model"]
    trainer.verify_state(state, model)
    model.load_state_dict(state, strict=True)
    return model, identity, payload["step"]


def export(checkpoint: Path, data: Path, destination: Path, device="cpu"):
    torch.set_num_threads(1)
    m = verify_data(data)
    before = sha(checkpoint)
    model, identity, step = checkpoint_model(checkpoint, data, m, device)
    with publish(destination) as stage:
        shutil.copyfile(data/VOCAB, stage/VOCAB)
        if sha(stage/VOCAB) != m["files"][VOCAB]:
            raise ValueError("Tokenizer changed")
        save_file(model.state_dict(), str(stage/WEIGHTS), metadata={
            "tokenizer":m["files"][VOCAB], "template":TEMPLATE["name"], "checkpoint":before})
        if sha(checkpoint) != before:
            raise ValueError("Checkpoint changed during export")
        seal(stage, dict(schema=BUNDLE, profile=m["profile"], config=identity["model"],
                         parameters=identity["params"], template=TEMPLATE, active_ids=m["active_ids"],
                          source=source_hashes(model.cfg), step=step, task=m["task"], checkpoint_sha256=before,
                         data_sha256=identity["dataset_sha"], initial_sha256=identity["initial_sha"],
                         provenance=m["provenance"]))
        validate_bundle(stage)
    return {"bundle":str(destination), "step":step, "parameters":identity["params"],
            "sha256":sha(destination/WEIGHTS)}


def validate_bundle(path: Path):
    from safetensors import safe_open
    m = checked(path, BUNDLE, {VOCAB, WEIGHTS})
    cfg, count = geometry(m["profile"])
    if (m["config"] != cfg.to_dict() or m["parameters"] != count or m["source"] != source_hashes(cfg)
            or m["template"] != TEMPLATE or (path/WEIGHTS).stat().st_size > 4*count + 64*trainer.MIB):
        raise ValueError("Runtime version, model or template mismatch")
    with safe_open(str(path/WEIGHTS), framework="pt", device="cpu") as f:
        meta = f.metadata()
        if not meta or meta != {"tokenizer":m["files"][VOCAB], "template":TEMPLATE["name"],
                                 "checkpoint":m["checkpoint_sha256"]}:
            raise ValueError("Model and tokenizer are not from the same package")
    codec = Codec.load(path/VOCAB)
    if len(codec.raw) != m["active_ids"] or len(codec.raw) > cfg.vocab_size:
        raise ValueError("Vocabulary size mismatch")
    return m, codec


@dataclass
class Reply:
    content: str
    finish: str
    prompt_tokens: int
    generated_tokens: int
    ttft: float | None
    seconds: float
    rejected: int


def choose(scores, stream, remaining):
    """Greedy on valid UTF-8 extensions. Track where this differs from raw argmax."""
    if not torch.isfinite(scores).all().item():
        raise FloatingPointError("Non-finite generation scores")
    first = int(scores.argmax().item())
    if first < OFFSET and stream.complete:
        return first, "", 0
    text = stream.push(first, remaining)
    if text is not None:
        return first, text, 0
    # Invalid byte continuations are uncommon on a trained model.
    for token in scores.argsort(descending=True, stable=True).tolist():
        if token < OFFSET and stream.complete:
            return token, "", 1
        text = stream.push(token, remaining)
        if text is not None:
            return token, text, 1
    raise ValueError("No valid UTF-8 extension")


class Engine:
    def __init__(self, path: Path, device="cpu", *, cuda_graph=False):
        torch.set_num_threads(1)
        self.manifest, self.codec = validate_bundle(path)
        self.device = torch.device(device)
        cfg, _ = geometry(self.manifest["profile"])
        self.model = trainer.depth.install(Nano1M(cfg)).eval().to(self.device)
        state = load_file(str(path/WEIGHTS), device="cpu")
        trainer.verify_state(state, self.model)
        self.model.load_state_dict(state, strict=True)
        self.model.requires_grad_(False)
        self.context = cfg.max_seq_len
        self.graph = None
        if cuda_graph:
            from .cuda_decode import CudaDecode
            self.graph = CudaDecode(self.model)

    @torch.no_grad()
    def generate(self, messages, limit=48, *, cache=True, emit=None, cancelled=None):
        started = time.perf_counter()
        if type(limit) is not int or not 1 <= limit < self.context:
            raise ValueError("Invalid generation budget")
        ids, _ = self.codec.conversation(messages, prompt=True)
        if len(ids) + limit > self.context:
            raise ValueError(f"Контекст переполнен: {len(ids)} + {limit} > {self.context}. "
                             "Уменьшите лимит ответа или сбросьте историю командой /reset.")
        return self.generate_ids(ids, limit, cache=cache, emit=emit, cancelled=cancelled, started=started)

    @torch.no_grad()
    def generate_ids(self, ids, limit, *, cache=True, emit=None, cancelled=None, started=None):
        if not ids or not 1 <= limit <= self.context-len(ids):
            raise ValueError("Invalid prompt or response length")
        started = time.perf_counter() if started is None else started
        prefix = torch.tensor([ids], dtype=torch.long, device=self.device)
        if cache and self.graph is not None:
            with self.graph.request() as slot:
                return self._decode(ids, prefix, limit, started, emit, cancelled, slot=slot)
        return self._decode(ids, prefix, limit, started, emit, cancelled,
                            kv=self.model.new_cache() if cache else None)

    def _decode(self, ids, prefix, limit, started, emit, cancelled, *, slot=None, kv=None):
        stream = Stream(self.codec)
        chunks = []
        first, finish, rejected, generated = None, "length", 0, 0
        try:
            for i in range(limit):
                if cancelled and cancelled():
                    finish = "cancelled"
                    break
                if slot is not None:
                    logits = slot.prefill(prefix) if not i else slot.step(token)
                else:
                    pos = len(ids)+i-1 if kv is not None and i else 0
                    logits = self.model.last_logits(prefix, cache=kv, pos=pos)
                scores = logits[0, -1, :len(self.codec.raw)]
                token, piece, fallback = choose(scores, stream, limit-i-1)
                rejected += fallback
                if token < OFFSET:
                    finish = "eos" if token == EOS else "control"
                    break
                generated += 1
                if first is None:
                    first = time.perf_counter() - started
                if piece:
                    chunks.append(piece)
                    if emit is not None:
                        emit(piece)
                if slot is None:
                    next_id = prefix.new_tensor([[token]])
                    prefix = next_id if kv is not None else torch.cat((prefix, next_id), dim=1)
        finally:
            if kv is not None:
                self.model.clear_cache(kv)
        return Reply("".join(chunks), finish, len(ids), generated, first,
                     time.perf_counter()-started, rejected)


@torch.no_grad()
def verify_export(bundle: Path, checkpoint: Path, data: Path, device="cpu"):
    """Independent load, full-logit source vs last-logit export, including cached decode."""
    engine = Engine(bundle, device)
    m = verify_data(data)
    if (engine.manifest["checkpoint_sha256"] != sha(checkpoint)
            or engine.manifest["data_sha256"] != sha(data/"manifest.json")
            or engine.manifest["files"][VOCAB] != m["files"][VOCAB]):
        raise ValueError("Wrong checkpoint or dataset for verification")
    original, identity, step = checkpoint_model(checkpoint, data, m, device)
    if (engine.manifest["step"] != step or engine.manifest["initial_sha256"] != identity["initial_sha"]
            or engine.manifest["task"] != m["task"] or engine.manifest["provenance"] != m["provenance"]):
        raise ValueError("Bundle step, ancestry or training provenance differs from checkpoint")
    for k, t in original.state_dict().items():
        if not torch.equal(t, engine.model.state_dict()[k]):
            raise ValueError(f"Exported tensor differs: {k}")
    max_error, checks = 0., 0
    for text in ("Привет!", "How are you?", "тест 👋\n<|assistant|>"):
        ids = [BOS, *engine.codec.encode(text)]
        prefix = torch.tensor([ids],device=engine.device)
        kv = engine.model.new_cache()
        for i in range(5):
            token = prefix if i == 0 else prefix[:, -1:]
            actual = engine.model.last_logits(token, cache=kv, pos=0 if not i else prefix.shape[1]-1)
            reference = original(prefix)[0][:, -1:]
            torch.testing.assert_close(actual, reference, rtol=2e-5, atol=2e-5)
            max_error = max(max_error, float((actual-reference).abs().max()))
            checks += 1
            prefix = torch.cat((prefix, reference.argmax(-1)), dim=1)
        engine.model.clear_cache(kv)
    return {"device":str(engine.model.embed.weight.device), "weights_equal": True, "logit_checks":checks, "max_abs_error":max_error,
            "step":engine.manifest["step"], "tokenizer_sha256":m["files"][VOCAB]}

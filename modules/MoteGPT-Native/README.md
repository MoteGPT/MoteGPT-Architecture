# MoteGPT / Native

Small language models, built for modest hardware. This repository contains the original MoteGPT architecture source and research modules from the Unified RC5 snapshot carried by NEXT (2026-12-26). It is a **private source distribution**, not a trained model release.

## Layout

| Module | Purpose |
| --- | --- |
| `model.py` | Small decoder-only Transformer with tied embeddings, RMSNorm, QK normalization, RoPE, grouped-query attention and squared-ReLU MLP. |
| `v2/` | Frozen-backbone delta, local attention, memory and sparse routing experiments. |
| `v25/` | Ring KV-cache inference for local layers; global layers retain their prefix. |
| `v3/` | Experimental graph, retrieval, pointer and structured reasoning components. |
| `nexus/` | The Nexus reference and research training paths: grouped replay, LoRA/NF4 QLoRA, chunked output projection and checkpoint contracts. |
| `motegpt_micro/` | Separate synthetic microdecoder training and evaluation. It does not certify full-model quality. |
| `nexus_state/`, `motegpt_bridge/` | State experiments and local MCP bridge. |

The historical software and its tests are organized by module rather than presented as one new, jointly validated architecture. The original methods have not been retuned.

## Quick check (CPU)

Use a clean Python environment with CPU PyTorch, NumPy and tokenizers. The original native RC tests were targeted at PyTorch 2.11 CPU FP32; other versions are not certified.

```bash
python -m venv .venv
# activate the environment before installing dependencies
python -m pip install torch numpy tokenizers
python -B motegpt.py --help
python -B -m unittest motegpt_micro.test_micro

# Requires the separately supplied pinned tokenizer:
# python -B -m unittest nexus.test_peft
```

The microdecoder test exercises synthetic local fixtures. Nexus and V2 import the exact pinned tokenizer at module load; it must be supplied separately, so PEFT and other dependent tests are not runnable from this stripped code-only checkout. No tokenizer, actual model weights, training checkpoints, dataset rows, run logs or personal reports are included. Historical V2 reporting, data acquisition, remote teacher, UI and unrelated MoteLab scripts were omitted; included architecture and its core dependency files are unchanged. Full Pilot20/RC training and generation require the original separately supplied, hash-pinned assets and source-release receipts. The old production verifier intentionally fails closed in this source-only distribution. Do not edit its checks to bypass that requirement.

### From-scratch decoder smoke

```python
import torch
from model import ModelConfig, Nano1M

model = Nano1M(ModelConfig())
ids = torch.randint(model.cfg.vocab_size, (1, 16))
logits, loss = model(ids, targets=ids)
assert torch.isfinite(loss)
loss.backward()
```

This checks gradient flow through a randomly initialized model, not useful language generation.

## Evidence and limits

- Historical reports in `nexus/` document CPU research fixtures, not a trained 1–3B model.
- N30's 132 → 36 MiB figure is a calculation of selected saved encoder boundary inputs, not total peak RAM/VRAM.
- LoRA and QLoRA are implementations of parameter-efficient adaptation, with an independent NF4 primitive. No claim is made of general superiority or measured full-model CUDA acceleration.
- All selected original files are pinned in `SOURCE_MANIFEST.json`. This is a new distribution inventory, **not** the original RC5 manifest. Omitted private reports and assets prevent reproducing the RC certification as-is.

No project license was present in the source archive. Third-party concepts and dependencies retain their own attribution and licensing. Keep this repository private until the owner establishes publication rights; no new license grant is implied.

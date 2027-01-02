# MoteGPT Native

![MoteGPT Native: token embeddings pass through four decoder blocks and a tied output head.](assets/card.svg)

Start with [Nano1M](model.py): a decoder with 999,432 parameters that you can initialize and differentiate on a CPU. The repository also preserves later MoteGPT experiments from the Unified RC5 snapshot carried by NEXT on 2026-12-26. These are separate code paths, not features of one trained model.

[Run the CPU check](#run-the-cpu-check) · [Explore the source](#explore-the-source) · [MoteGPT Architecture](https://github.com/MoteGPT/MoteGPT-Architecture)

## Run the CPU check

Use a fresh virtual environment. The original Native RC target was PyTorch 2.11 on Linux CPU in FP32; the commands below use a POSIX shell and a CPU PyTorch wheel.

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy tokenizers
python -B motegpt.py --help
python -B -m unittest -v motegpt_micro.test_micro
```

The test above exercises the synthetic microdecoder. To check **Nano1M** itself, run this Python from the repository root. It needs no tokenizer or checkpoint.

```python
import torch
from model import ModelConfig, Nano1M

model = Nano1M(ModelConfig())
tokens = torch.randint(model.cfg.vocab_size, (1, 17))
logits, loss = model(tokens[:, :-1], targets=tokens[:, 1:].contiguous())
assert logits.shape == (1, 16, 4096) and torch.isfinite(loss)
loss.backward()
```

This checks next-token loss and gradient flow at random initialization. It does not evaluate language quality.

## Maintained inference entry point

For new cache-backed inference code use [native_inference.py](native_inference.py). Its Nano1M class is state-dict compatible with the original decoder and retains the uncached training path. Cache inference requires evaluation mode and no gradients; keep model weights, precision and configuration unchanged throughout a request.

```python
import torch
from model import ModelConfig
from native_inference import Nano1M

model = Nano1M(ModelConfig()).eval()
with torch.inference_mode():
    ids = torch.tensor([[2, 3, 4]], dtype=torch.long)
    cache = model.new_cache()
    next_logits = model.last_logits(ids, cache=cache)
    next_logits = model.last_logits(torch.tensor([[5]]), cache=cache, pos=3)
```

`last_logits` projects only the final token. The maintained V2/V2.5 `V2Inference` facade provides request-scoped full or ring KV storage; loading a reviewed full-size model still requires the separate pinned assets. The original `model.py`, V2 and V2.5 files are retained for SHA-pinned reproduction, not recommended as new cache entry points.

Asset-free checks: `python -B -m unittest -v test_native_inference nexus.test_rc_hardening`.

## Explore the source

| Path | What to look for |
| :--- | :--- |
| [Nano1M](model.py) | Four 128-wide blocks; four query heads share two KV heads. RoPE, QK normalization, RMSNorm and squared-ReLU MLPs. One 4,096-token embedding matrix also produces the logits. |
| [V2](v2/) · [V2.5](v25/) | V2 explores frozen-backbone deltas, local attention, memory and sparse routing. V2.5 uses a ring KV cache for local layers; global layers retain their prefix. |
| [V3](v3/) | Experimental graph, retrieval, pointer and structured reasoning components. |
| [Nexus](nexus/) · [LoRA](docs/LoRA.md) · [QLoRA](docs/QLoRA.md) | Reference training paths for grouped replay, adapters, native NF4, chunked output projection and checkpoint contracts. |
| [Microdecoder](motegpt_micro/) · [State](nexus_state/) · [MCP bridge](motegpt_bridge/) | Synthetic training and evaluation, state experiments and the local tool bridge, respectively. |

## What this checkout can verify

- **Nexus and V2:** their tokenizer-dependent paths require the exact pinned tokenizer at import. With that asset supplied separately, run `python -B -m unittest nexus.test_peft`. Full Pilot20/RC training and generation also require the original data, weights and release receipts. Leave the verifier's asset checks intact.
- **N30 memory accounting:** the [N30 notes](nexus/N30_QUICKSTART_RU.md) calculate 132 to 36 MiB for selected saved boundary inputs. This is not a measurement of peak system RAM or VRAM. The adapter code does not establish a full-model CUDA speedup.
- **Provenance:** [SOURCE_MANIFEST.json](SOURCE_MANIFEST.json) records the selected original files before the maintenance changes. It is historical provenance, not a current-file verifier or RC5 release manifest. The current [root module inventory](../../MODULES.json) pins the maintained public checkout. Tokenizers, trained weights, checkpoints, data, private logs and reports are omitted; historical data acquisition, remote-teacher and UI scripts are outside this checkout.

The original archive contained no project license. Third-party terms and attributions still apply.

Original MoteGPT code: [noncommercial license](../../LICENSE). Corporate or commercial use requires [prior written permission](mailto:MoteGPT.ai@gmail.com).

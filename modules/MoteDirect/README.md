# MoteDirect

![MoteDirect: packed four-bit weights and an input vector feed a matrix-vector kernel that outputs one vector.](assets/card.svg)

During single-token decoding, a linear layer can multiply a vector by its packed weights without first expanding the entire matrix to FP32. MoteDirect implements that operation on CPU for two distinct formats: grouped INT4 and native NF4.

[Build and test](#build-and-test) · [Choose a format](#choose-a-format) · [MoteGPT Architecture](https://github.com/MoteGPT/MoteGPT-Architecture)

## Build and test

Run from the repository root in a Linux shell with GCC and a clean Python environment. Install the CPU build of PyTorch and the NumPy version in [requirements.txt](requirements.txt).

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
gcc -O3 -Wall -Wextra -Werror -fPIC -shared -ffp-contract=off -o int4/direct.so int4/direct.c
gcc -O3 -Wall -Wextra -Werror -fPIC -shared -ffp-contract=off -o nf4/nf4_direct.so nf4/nf4_direct.c
(cd int4 && python -B -m unittest -v test_direct)
(cd nf4 && PYTHONPATH=.. python -B -m unittest -v test_nf4)
```

## Choose a format

| Path | Packed layout | Runtime |
| :--- | :--- | :--- |
| [INT4](int4/direct_runtime.py) · [C kernel](int4/direct.c) | Two codes per byte; one FP32 scale per 16 weights. Width must be a multiple of 16. | On one vector, `DirectLinear` uses the bound kernel. Larger inputs take its ordinary packed-layer path. |
| [NF4](nf4/nf4_runtime.py) · [C kernel](nf4/nf4_direct.c) | Native group-64 NF4 with the pinned [reference codebook](nexus/nf4.py). | On one vector, `DirectNF4` uses the bound kernel. Larger inputs go through the tiled reference runtime. |

Both direct paths take CPU FP32 input, with scalar and AVX2 implementations. They are for inference, not training. Neither format is a GGUF loader or an NVFP4 interchange format.

## Current validation hardening

The shared incremental session retains only K/V storage on prefill, not the dead Q portion of a joined QKV projection; the causal mask is also reused across blocks. Packed INT4 loading validates the numeric NPY header's shape, dtype and member length before allocating arrays (NPY versions 1 and 2, as emitted by this artifact format). INT4 unpacking now writes nibbles directly into one signed destination. The zero-cache NF4 runtime uses weak layer membership: keeping the runtime object alive no longer retains the discarded model's packed buffers. These changes do not certify VRAM behaviour or full-model throughput.

## What was measured

| Earlier byte-LM result | What the number describes |
| :--- | :--- |
| **81.07% fewer bytes** | Persistent parameter storage in the tiny-model experiment, not peak resident memory. |
| **1.24–2.01× decoding speed** | Packed decoding in the tested byte-LM runs; the ratio varied by prompt and seed. It is not a full-size LLM result. |

The tests use generated inputs. Trained weights are not included; reproducing the full quantization-aware distillation (QAD) experiment also requires the original training and teacher artifacts.

Source: Workbench Night Direct. NF4 codebook: QLoRA / bitsandbytes. Third-party terms still apply.

Original MoteGPT code: [noncommercial license](../../LICENSE). Corporate or commercial use requires [prior written permission](mailto:MoteGPT.ai@gmail.com).

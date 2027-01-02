# MoteTrain

![MoteTrain: a frozen NF4 matrix is decoded one row tile at a time for the forward pass and the input gradient.](assets/card.svg)

A frozen NF4 layer still has to send gradients back to the layer before it. MoteTrain decodes one row tile, uses it, then discards it. The backward pass decodes the tiles again; it computes a gradient for the input, not for the packed weights.

[Build and test](#build-and-test) · [Kernel contract](#kernel-contract) · [MoteGPT Architecture](https://github.com/MoteGPT/MoteGPT-Architecture)

## Build and test

From the repository root, use a Linux shell, GCC and a clean Python environment with CPU PyTorch. Match the pinned version in [requirements.txt](requirements.txt).

```bash
python -m pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cpu
gcc -O3 -Wall -Wextra -Werror -fPIC -shared -ffp-contract=off -o decode.so decode.c
python -B -m unittest -v tests
```

The [tests](tests.py) compare decoded tiles, outputs and input gradients against the reference, including odd widths, a partial tile and a non-contiguous input. They use generated tensors; no checkpoint is needed.

## Kernel contract

| Component | Role |
| :--- | :--- |
| [Native NF4](nexus/nf4.py) | Frozen packed weights and FP32 scales in groups of 64. The exact upstream file is pinned by hash. |
| [S1 reference](stream_nf4.py) | PyTorch decodes row tiles for the forward projection and the first-order input gradient. |
| [S2 decoder](decode.c) · [autograd binding](fast_tile.py) | C decodes the same tiles, with AVX2 where available and a scalar fallback. The binding releases the temporary FP32 tile after each use. |

For a frozen projection without bias, the forward pass computes `Y = X @ W.T`; backward computes `dX = dY @ W`. The bound operator expects CPU FP32 inputs. It does not train NF4 weights, compute higher-order gradients or implement bitsandbytes double quantization.

## Current validation hardening

Both streamed wrappers reject mutated row geometry and invalid tile sizes before any output allocation, including after construction. The compiled decoder also rejects output-size arithmetic overflow. The pinned NF4 reference remains unchanged; the wrappers are still limited to CPU research fixtures, not a GPU training implementation.

## What was measured

The earlier S2 run was **1.47–1.98× as fast as S1** on selected large, isolated projections. Tiny paired forward/backward updates matched S1. Neither result predicts end-to-end training speed, GPU performance or memory use for a full model. The fixture installer is restricted to the original Tiny setup; do not apply it to a working model.

Source: Workbench Night TrainS2. The NF4 codebook originates in QLoRA / bitsandbytes. Third-party terms still apply.

Original MoteGPT code: [noncommercial license](../../LICENSE). Corporate or commercial use requires [prior written permission](mailto:MoteGPT.ai@gmail.com).

# MoteMemory

![Suffixes of two, three and four bytes feed a gated residual.](assets/card.svg)

MoteMemory asks whether a learned suffix table makes a better next-byte predictor than a dense residual block at the same parameter count. Both NumPy models have **49,472 FP32 parameters** and read the same four preceding bytes.

[Model and trainer](motememory.py) · [Linux measurement script](measure.py) · [Architecture index](https://github.com/MoteGPT/MoteGPT-Architecture)

| Predictor | How it scores the next byte | Held-out NLL, seed 1701 / 1709 ↓ |
|---|---|---:|
| Dense | Two-layer residual block | 1.7393 / 1.7372 |
| MoteMemory | Hash 2-, 3- and 4-byte suffixes into three tables of 128 entries. Gate their combined vector, project it and add it to the hidden state. | 1.6260 / 1.6195 |
| Interpolated n-gram | Combine observed next-byte counts across suffix lengths; no learned neural weights. | 1.5172 (seed-independent) |

These are archived CPU results after **3,200 updates per neural arm** on one book. Memory beat the dense model on loss, but the count-based baseline beat both. Single-byte inference was slower with memory than with the dense block. The experiment is off in the production model.

## Run without a corpus

```bash
python -m pip install -r requirements.txt
python -B -m unittest -v test_motememory
```

The suite checks causal suffix hashing, initialization, input validation, finite-difference gradients, synthetic data splits and an NPZ round trip.

## Reproduce the comparison

Supply your own plain-text copy of [*A Christmas Carol*, Project Gutenberg #46](https://www.gutenberg.org/ebooks/46). For a direct comparison, use the same source bytes (SHA-256 `8c36b93723d454982df045ec0efdf2664e5a48e6b5e2f670e883575f75ad0cc8`). The output directory must not already exist.

```bash
python -B motememory.py train --corpus pg46.txt --output results-3200 --steps 3200 --batch 256
```

The trainer runs both neural arms on seeds 1701 and 1709 and writes per-arm checkpoints and `results.json`, including the n-gram baseline. For a shorter first run, use `--steps 800` and a different output directory; its losses are not the table above. No corpus or weights are included. Source: Frontier Lab MoteMemory R1.

Original MoteGPT code: [noncommercial license](../../LICENSE). Corporate or commercial use requires [prior written permission](mailto:MoteGPT.ai@gmail.com).

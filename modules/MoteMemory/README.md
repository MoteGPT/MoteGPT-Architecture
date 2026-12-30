# MoteMemory

A conditional byte n-gram memory experiment. Three hashed suffix tables and a gated projection replace a dense residual block while holding total trainable parameters constant (49,472 FP32 parameters in each arm).

```bash
pip install -r requirements.txt
python -B -m unittest -v test_motememory
python -B motememory.py train --corpus /path/to/pg46.txt --output results --steps 800 --batch 256
```

The source-only tests exercise deterministic initialization, causal suffix hashing, shape validation, finite-difference gradients, synthetic split and NPZ roundtrip. To replicate the original experiment, supply the public-domain Project Gutenberg [A Christmas Carol](https://www.gutenberg.org/ebooks/46), expected original corpus SHA-256 `8c36b93723d454982df045ec0efdf2664e5a48e6b5e2f670e883575f75ad0cc8`. No corpus or weights included.

At 3,200 updates, held-out NLL fell from 1.7393 to 1.6260 and 1.7372 to 1.6195 across two seeds, but ordinary n-gram interpolation did better (1.5172), and single-byte inference was slower. These are isolated byte-model measurements, not general SLM or CUDA results. Disabled for the production model.

Source: Frontier Lab MoteMemory R1. No license grant is added here.

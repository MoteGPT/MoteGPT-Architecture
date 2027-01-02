# MoteGPT PEFT Research

![PrefixVJP combines suffix adjoints for a single shared-prefix backward pass.](assets/card.svg)

Two independent CPU experiments for parameter-efficient fine-tuning. One changes how a batch is evaluated; the other changes which adapter updates are allowed. Neither is enabled in the production model.

[PrefixVJP implementation](prefix_vjp/prefix_vjp.py) · [Anchor kernels](anchor/) · [Architecture index](https://github.com/MoteGPT/MoteGPT-Architecture)

| Experiment | Question | Required inputs |
|---|---|---|
| PrefixVJP R1a | Can rows with the same token prefix share backward work without changing the update? | The exact MoteGPT NEXT / RC5 Tiny engine; synthetic LoRA or NF4 QLoRA batches. |
| Anchor | Can a LoRA update stay close to the frozen model on selected activation directions? | Synthetic tensors for the local numerical tests; no base model needed. |

## Anchor: run the standalone checks

From the repository root:

```bash
python -m pip install -r requirements.txt
cd anchor
python -B test_anchor.py
python -B test_anchor_edge.py
python -B test_prox.py
python -B test_prox_edge.py
```

The [penalty](anchor/mote_anchor.py) measures drift on an activation sketch. The [projection](anchor/mote_anchor_prox.py) enforces a budget on that sketch while preserving adapter rank. A small change on the sketch says nothing about directions it omits. In independent training controls, new-code loss got worse; this is not a forgetting safeguard.

## PrefixVJP: replay the paired CPU checks

PrefixVJP evaluates the suffixes separately, sums their adjoints at the shared boundary, then recomputes the prefix for one vector–Jacobian product (VJP). In the archived Tiny study, selected repeated-prefix batches ran **1.84–2.96×** as fast as the native baseline; maximum absolute gradient difference was **2.875 × 10⁻⁸**. Unique rows used the native fallback, with no established speed gain.

Start from the repository root with the pinned requirements installed. Supply the exact extracted `MoteGPT-Next` release locally; neither that engine nor its checkpoints are bundled. Expected ZIP SHA-256: `064c80edb61eb341919f7cb220e8d926d6f5f875e7f6595010cb3e77cb306896`. The loader checks the source files and rejects mismatches.

```bash
cd prefix_vjp
export MOTE_NEXT_ROOT=/path/to/exact/MoteGPT-Next
python -B test_prefix_vjp.py --out paired-results.json
python -B test_hooks_r1a.py --out hook-results.json
```

Use new output filenames for each run. These figures apply to the pinned, single-thread FP32 CPU fixture, not general SFT or GPU training. The trained Anchor R4 fixture, corpus, optimizer state and full lifecycle wrapper are outside this source snapshot. Sources: MotePrefixVJP R1a and MoteAnchor R4 (core only).

Original MoteGPT code: [noncommercial license](../../LICENSE). Corporate or commercial use requires [prior written permission](mailto:MoteGPT.ai@gmail.com).

# MoteGPT PEFT Research

Two opt-in CPU-only approaches for adaptation research. Neither is enabled in the production model.

## PrefixVJP R1a

Shared-prefix training: run each suffix VJP independently, sum prefix adjoints, and rematerialize the shared prefix once. The original verified implementation is specifically bound to the exact MoteGPT NEXT / RC5 Tiny engine release.

```bash
pip install -r requirements.txt
cd prefix_vjp
export MOTE_NEXT_ROOT=/path/to/exact/MoteGPT-Next
python -B test_prefix_vjp.py --help
python -B test_hooks_r1a.py --out hook-results.json
```

Source release SHA-256 for MoteGPT-Next-CPU-Release.zip: `064c80edb61eb341919f7cb220e8d926d6f5f875e7f6595010cb3e77cb306896`. The source-binding verifier intentionally refuses a mismatched release. The native RC5 tree is not duplicated here. To reproduce the earlier Tiny study, supply that exact release locally; no checkpoint or datasets are provided here. Previous paired shared-prefix CPU runs observed 1.84–2.96× throughput in selected geometries, no benefit for unique-row fallback, and gradients within 2.875e-8 absolute error. Not a generic SFT/GPU speed claim.

## Anchor

Activation-sketch regularization for LoRA and rank-preserving proximal projection. The local mathematical kernels run on synthetic tensors without a base model.

```bash
cd anchor
python -B test_anchor.py
python -B test_prox.py
python -B test_anchor_edge.py
python -B test_prox_edge.py
```

A projection-local bound is not a bound on global forgetting. Independent control experiments showed new-code quality regressions. The R4 trained fixture, external corpus, model weights, optimizer state and full lifecycle wrapper are deliberately not shipped. The retained mathematical primitive and numeric regression tests are research only.

Sources: MotePrefixVJP R1a verified CPU archive; MoteAnchor R4 safe fixture archive (core only). No license grant is added here.

# Architecture and interfaces

The collection has a native model line and independent research extensions. It is not a single executable that has been tested with every feature enabled. Source paths below are relative to the umbrella repository.

## Native decoder

[`modules/MoteGPT-Native/model.py`](../modules/MoteGPT-Native/model.py) defines `ModelConfig` and `Nano1M`. Its historical default is a decoder-only Transformer with 4 blocks, width 128, vocabulary 4,096, 4 query heads and 2 KV heads, head size 32, FFN width 272, context limit 512, and tied input/output embeddings. The source documents 999,432 trainable parameters for the default configuration.

```text
input token IDs [B,T]
          |
 token embeddings [B,T,D] -----------------+
          |                                |
     RMSNorm / residual mix                |
          |                                |
 causal GQA: Q,K normalization + RoPE      |
          |                                |
       residual                            |
          |                                |
       ReLU^2 MLP                          |
          |                                |
        repeat                             |
          |                                |
       RMSNorm                             |
          |                                |
      tied LM head <-----------------------+
          |
      logits [B,T,V]
```

Key-value heads are shared between query heads, reducing the logical K/V payload relative to equal-head multi-head attention. This does not guarantee a runtime memory reduction if a backend repeats K/V tensors. The optional training path uses specialized CUDA kernels; CPU/reference paths use standard PyTorch operations. Historical cache logic is not certified for arbitrary chunked or long-context inference.

V2 adds a delta over a pinned backbone along with local attention, optional memory and routing. V2.5 provides a ring-cache implementation for local attention layers; global layers retain their prefix. V3 contains additional state and reasoning experiments. These modules preserve their original implementation and source contracts, not interchangeable production designs.

## Shared depth in Foundation

The [loop profiles](../foundation/profiles.json) halve the number of physical blocks and make two ordered passes. For `pilot-loop`, a token visits blocks `0…5` twice. `n_layer` counts unique blocks. `len(model.blocks)` counts calls and KV slots. The [stack](../tools/depth.py) registers each parameter once while preserving a separate attention history per visit. Native source snapshots remain unchanged.

The [controlled comparison](shared-depth.md) covers gradient equivalence, checkpoint size, activation memory, repeated execution and held-out retrieval. `tools/cloud_train.py --layers 6 --passes 2` gives 12 calls. Pass `--layers 12` to the standalone **memory planner** when estimating that configuration and supply the physical parameter count. `python -m foundation plan --profile pilot-loop` handles both quantities automatically when given a provider or probe and global batch.

## Nexus and PEFT

[`nexus/encoder.py`](../modules/MoteGPT-Native/nexus/encoder.py) implements the original grouped attention reference over paired causal windows. In the archived Pilot20 path 14 physical blocks are used, and the 8 central blocks may be revisited: the default two passes execute 22 block calls. The refinement residual uses a learned bounded gate. Model parameter count and executed compute are therefore different quantities.

The grouped replay branch (`nexus/replay30_encoder.py`, `nexus/replay30_engine.py`) studies checkpointed recomputation at fixed encoder boundaries. It trades recomputation for selected activation saves. N30's 132 → 36 MiB comparison is a boundary-input accounting calculation, not measured total RAM or VRAM. `nexus/head.py`, `nexus/stripe_ce.py` and `nexus/bank_tiles.py` include projection and loss-memory research. The tested N30 path does not automatically enable all of these methods together.

The LoRA path in [`nexus/peft.py`](../modules/MoteGPT-Native/nexus/peft.py) wraps frozen linear projections with low-rank A/B weights. In standard LoRA notation the update is `ΔW = (α/r) B A`; the code controls rank, initialization, parameter identity and checkpoint contracts. [`nexus/nf4.py`](../modules/MoteGPT-Native/nexus/nf4.py) represents frozen weights with a native packed NormalFloat4 group-64 primitive. Quantized persistent storage does not eliminate activations, transient dequantization, gradients or optimizer state. See [LoRA](../modules/MoteGPT-Native/docs/LoRA.md) and [QLoRA](../modules/MoteGPT-Native/docs/QLoRA.md).

The original tokenizer and model checkpoint files are absent here by design. Some production and PEFT imports require those separately supplied pinned assets. Do not bypass historical verification checks.

## Independent methods

| Module | Interface / algorithm | Measured or tested boundary |
| :-- | :-- | :-- |
| [MoteTrain](../modules/MoteTrain) | Tiled native NF4 forward `Y=XWᵀ` and frozen-weight input adjoint `dX=dYW`; scalar/AVX2 decoder | Isolated supported CPU projection geometry; not end-to-end CUDA training |
| [MoteDirect](../modules/MoteDirect) | Direct packed INT4/NF4 single-vector projections; retained scale and codebook metadata | Original two tiny byte-LM compression runs; not total RSS or arbitrary model throughput |
| [MoteReason](../modules/MoteReason) | Shared recurrent pointer model, explicit hop-based routing | Synthetic graph composition; 4,096/4,096 at selected known depths per seed, not language reasoning |
| [MoteMemory](../modules/MoteMemory) | Three causal hashed suffix tables with a gated projection replacing dense parameters | Matched 49,472-param byte-LMs; n-gram control stronger and single-step implementation slower |
| [MoteGPT-PEFT-Research](../modules/MoteGPT-PEFT-Research) | Shared-prefix rematerialization and summed VJP; projection-local activation sketch/low-rank regularization | Selected Tiny CPU geometries and local mathematical checks; retention-quality gate failures documented |
| [MoteFrontier](../modules/MoteFrontier) | Verifiable synthetic data selection around current-policy difficulty; matched curriculum control | Compiler and tiny model experiments; eight R2 candidates rejected |
| [MoteEval](../modules/MoteEval) | Strict answer parsing, paired comparison, explicit localhost harness | Scoring infrastructure and independent tasks, not an official leaderboard result |

The above modules are code snapshots for review. Some original research depends on separately acquired corpora, source releases or an environment matching the archived test. Experimental methods are not automatically attached to the native model. A method moves toward production only after a numerical-parity gate, a representative resource benchmark, and independent quality/retention evidence on the target model.

## Source distribution and omissions

The canonical public repository contains Native/Nexus and seven independent method directories. All source is included without external module clones; see [source inventory](source-inventory.md). The separate Ru500K/Ru10M experiments, model checkpoints, tokenizer and datasets are intentionally excluded. Edge retrieval, MoteData, MoteAbsorb and MoteHybrid are not included in this initial snapshot because their standalone code/provenance or data dependencies were not verified for this distribution. Existing project work is not deleted or modified by this catalogue. No upstream Nanbeige code or weights are re-published.

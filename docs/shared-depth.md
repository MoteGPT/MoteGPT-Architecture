# How much state does a second pass save?

**Question.** Can we reduce optimizer and synchronization state while keeping the number of Transformer block calls fixed? Does the second pass earn its compute on a held-out task?

**Decision.** Keep shared depth opt-in. The Pilot training checkpoint shrank by 30.1% at 12 calls. A separate small retrieval experiment favored the simpler shallow control at the larger training budget. We have no evidence yet of a language-quality advantage.

[Measured code](https://github.com/MoteGPT/MoteGPT-Architecture/tree/dae874bcb88064d5a6d4b48f7225e02b0cc429aa) · [Raw reports](results) · [Implementation](../tools/depth.py) · [Tests](../tests/test_depth.py)

## Review in two minutes

From the repository root, recompute the historical tables using only Python:

```shell
python tools/review_depth.py
```

To check the recorded source hashes, run `python tools/review_depth.py --check-source` on revision `c913e0e`, which includes the original trainer and the reports. Later trainers add Intel XPU support and have a different hash. Hashes establish file identity, not independent verification of a GPU run.

With the [Foundation dependencies](foundation.md), run the tied-gradient, restart, export and cache tests. Only the graph test needs a GPU.

```shell
python -B -m unittest discover -s tests -p test_depth.py -v
```

## What changes in the model

For four block calls, the unshared decoder visits `A → B → C → D`. The loop visits `A → B → A → B`. A shallow control visits `A → B`. Each visit receives the preceding hidden state and the original embedding residual. Every visit participates in backpropagation.

- **Shared:** projections, MLPs, residual coefficients, accumulated parameter gradients and AdamW moments. Each physical block is registered and serialized once.
- **Independent:** attention history for each logical visit. A token at the second visit has a different hidden state. Reusing the first visit's keys and values would change its prediction.
- **Initialization:** residual output projections use the executed depth in their scale. The loop and shallow control have the same number of parameters but different initialization scales.
- **Controls:** unrolled copies initialized from the same weights must give identical FP32 logits. Each shared gradient must equal the sum of its unrolled gradients within PyTorch tolerances. The two-rank [Gloo test](../tools/test_cloud_ddp.py) checks restart and agreement with one process under activation checkpointing.

### Pilot: systems measurement

One RTX 5060, Windows, PyTorch 2.11.0+cu128, Triton 3.8.0. All runs used BF16, fused AdamW, `--fast`, four 1,024-position rows per update, seed 41 and the same generated IDs. Each of three rounds rotates execution order. Each trial has four warmup steps and 16 measured steps. Values below are medians across the three trials. The 25% mask selects every fourth target starting at position 2 (one-based). The trainer trims the last two unused positions.

| Variant | Blocks × passes | Parameters | Checkpoint MB | Peak MiB | Dense targets/s | Masked targets/s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shallow | 6 × 1 | 28,770,316 | 345.3 | 1,166 | 93,624 | 29,769 |
| Loop | 6 × 2 | 28,770,316 | 345.3 | 1,626 | 59,697 | 17,298 |
| Dense | 12 × 1 | 41,156,632 | 494.0 | 1,793 | 57,938 | 16,709 |

Checkpoint size and peak PyTorch allocation use the dense-target runs. The checkpoint includes FP32 weights and optimizer state. Peak allocation includes validation; throughput excludes checkpoint I/O and validation. The loop saved 9.3% of peak allocation versus dense. A small throughput difference on one workstation is insufficient to predict cloud performance. [All 18 trials](results/pilot-depth.json).

**Communication hypothesis.** One FP32 gradient vector falls from 164,626,528 to 115,081,264 bytes per Pilot replica. Actual bytes transferred depend on collective topology, compression, protocol and retries. We did not measure network traffic. Neither KV storage nor the number of forward calls is halved.

### Associative recall: a separate small-model experiment

Each prompt has four distinct key/value records and a query key. The paired prompt exchanges the target value with a distractor while keeping the query and set of values fixed. **Both answers must be right** to score a pair. The longer test uses eight records. A predictor that ignores the bindings and gives the same answer twice cannot score.

The test uses synthetic token IDs, vocabulary 64, width 128, two or four physical blocks, 64 examples per update, one supervised token per example and final-checkpoint FP32 greedy evaluation. Each cell pools three seeds × 1,024 pairs. The four-record prompts are checked against the training set. The eight-record length never appears in training. Each variant sees the same examples within a seed.

| Budget | Seeds | Shallow 2 × 1 | Loop 2 × 2 | Dense 4 × 1 |
| :--- | :--- | ---: | ---: | ---: |
| [400 steps](results/recall-400.json), 4 records | 41–43 | 31.97% | 35.51% | 1.40% |
| 400 steps, 8 records | 41–43 | 22.43% | 15.33% | 1.04% |
| [800 steps](results/recall-800.json), 4 records | 44–46 | 99.93% | 79.72% | 83.50% |
| 800 steps, 8 records | 44–46 | 92.06% | 59.15% | 69.69% |

The 800-step follow-up used new seeds and a longer cosine schedule. Differences between budgets cannot be attributed solely to additional steps. Seed sensitivity is large: the loop solved 129, 722 and 966 of 1,024 eight-record pairs in the follow-up. The shallow model uses fewer calls. This compares training at equal example counts, not equal FLOPs or wall time. These scores say nothing directly about Russian or English proficiency.

## Reproduce the GPU runs

See [GPU setup](gpu.md). Use fresh output paths. No accounts, model downloads or private corpora are required after dependency installation.

```shell
python tools/benchmark_gpu.py --mode fast --compare-depth --steps 20 --rounds 3 --out runs/pilot-depth.json
python tools/depth_study.py --device cuda:0 --out runs/recall-400.json
python tools/depth_study.py --device cuda:0 --steps 800 --seeds 44 45 46 --out runs/recall-800.json
```

For a small CPU smoke test: `python tools/depth_study.py --device cpu --steps 12 --seeds 41 --out runs/smoke.json`. This checks the harness only.

## Compiler experiment

The [Emmy probe](../tools/emmy_probe.py) compares a PyTorch expansion of residual mixing and RMSNorm with a hook on the actual Pilot-width attention input. In the [Linux CI run](https://github.com/MoteGPT/MoteGPT-Architecture/actions/runs/53341741254), the maximum absolute difference was zero. [CloudRift Emmy](https://github.com/cloudrift-ai/emmy) 0.3.27 emitted one PTX entry for `sm_90` offline. The numerical comparison covers the PyTorch expression only. The generated kernel has **not** been executed or timed on an H100.

```shell
python tools/emmy_probe.py --check-only
```

To cross-compile, follow the isolated Linux/Python 3.12 environment in [the workflow](../.github/workflows/emmy.yml) and run `python tools/emmy_probe.py --target sm_90`. This probe is independent of the Triton training path.

## What additional compute would test

These are proposed experiments. No provider hardware or award is assumed.

| Question | Proposed first allocation | Measurement and stopping rule |
| :--- | :--- | :--- |
| Can smaller state reduce synchronization and restart time? [Templar Community Grants](https://www.tplr.ai/grants) | One two-GPU A100 or H100 node, at most 2 wall hours (4 GPU-hours) | Compare all three Pilot variants with the same global batch. Log collective time, measured link traffic, checkpoint bytes, time to recover and validation loss. Stop on any nonfinite update or failed restart parity. |
| Does generated code improve a real block? [CloudRift AI Grant](https://www.cloudrift.ai/ai-grant) | One RTX 5090 or compatible GPU, at most 2 GPU-hours | Generate for the actual target. Compare eager PyTorch, Inductor and Emmy on several inputs. Require FP32 agreement at `atol=rtol=2e-5` before timing. Report compile cost and p50/p95 latency for both the operator and the enclosing block. |

Keep the two work packages and costs separate. Publish the exact revision, environment, commands, all seeds, failures and negative results. Do not extrapolate the single-node study to low-bandwidth wide-area training. Before any Core training, measure held-out RU and EN losses separately on a licensed corpus, compare the shallow control, and repeat impaired-link and recovery tests on the available hardware.

The [license](../LICENSE) permits noncommercial research outside corporate use. Corporate testing requires prior written permission, including for reviewers who want to run the code on behalf of a company. Contact [MoteGPT.ai@gmail.com](mailto:MoteGPT.ai@gmail.com).

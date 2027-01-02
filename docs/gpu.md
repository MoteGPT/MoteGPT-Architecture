# GPU training · CUDA BF16

[Руководство на русском](foundation-ru.md#ускоренное-обучение) · [Training guide](foundation.md) · [Implementation](../tools/gpu_training.py)

`--fast` selects a training-only path for NVIDIA GPUs with native BF16, Triton and a fused SDPA backend. The default trainer still runs without importing Triton. CPU uses FP32. For AMD, use a compatible ROCm PyTorch build and the standard path with `--device cuda:0`. AMD and multi-GPU acceleration were not measured here.

## Reproduce the comparison

Install the PyTorch 2.11.0 build for your device, then `python -m pip install -r foundation/requirements.txt`. Keep the compatible Triton version supplied with Linux CUDA wheels. The Windows test used `python -m pip install triton-windows==3.8.0.post28` in a separate environment. This is an optional third-party Windows port.

```shell
python -B -m unittest discover -s tests -p test_acceleration.py -v
python tools/benchmark_gpu.py --steps 60
```

Check that the `FastCUDA` tests ran. They skip on hosts without NVIDIA BF16 and Triton. The benchmark generates temporary token arrays and writes one local checkpoint per run. It needs no external data, credentials or model downloads.

**One RTX 5060, 8 GB · Windows · PyTorch 2.11.0+cu128 · Triton 3.8.0**

Pilot (41,156,632 parameters), 4 × 1,024 positions/update, BF16 autocast, fused AdamW, seed 41. Same generated IDs, initial weights, masks and optimizer settings. The masked workload selects one in four targets. The first four of 60 steps are excluded from throughput and median latency. Validation and checkpoint I/O count toward wall time only.

| Workload | Mode | Targets/s | Median step | Peak allocated | Trainer wall time |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Dense | Standard | 38,302 | 103.54 ms | 3,080 MiB | 9.71 s |
| Dense | Fast | 55,621 | 71.35 ms | 1,793 MiB | 6.53 s |
| Masked | Standard | 9,344 | 104.55 ms | 3,079 MiB | 7.43 s |
| Masked | Fast | 14,714 | 70.96 ms | 1,593 MiB | 9.48 s |

Warm throughput increased 45% and 57% respectively. The short masked run took longer overall. Compilation, kernel selection, disk I/O, run order and other GPU activity can affect timings. Repeat on the target machine before choosing a configuration. The benchmark uses synthetic IDs and cannot establish language quality or convergence.

Peak memory covers the PyTorch allocator through validation, excluding other applications and driver memory. `live_cuda_bytes` samples allocations after gradients are cleared. Across the 56 measured steps the range was zero in each trial. The first trial retained 16.25 MiB after return; subsequent trials reported zero additional live bytes. This bounded observation cannot rule out leaks on other workloads.

## Train on your own data

After preparing data as shown in [Training and recovery](foundation.md#training-and-recovery), choose a new output directory:

```shell
python -m foundation train --data datasets/base --out runs/fast --device cuda:0 --precision bf16 --fast --fused --batch 2 --steps 20 --every 10
python -m foundation resume --data datasets/base --out runs/fast --steps 30
python -m foundation export --device cuda:0 --checkpoint runs/fast/latest.pt --data datasets/base --out runs/fast/bundle
```

For masked SFT, supply the matching `--init` bundle and prepared SFT data. Add `--checkpointing` for activation recomputation. In `tools/cloud_train.py`, the optimizer flag is `--fused-adamw`. `demo` deliberately uses the standard path.

## Execution and numerical limits

- Triton combines Q/K RMS normalization and rotary positions. PyTorch SDPA uses native grouped-query attention through Flash or cuDNN. Unsupported fused kernels fail explicitly.
- For masked training, positions are selected after trimming the batch. All context tokens participate in attention; only supervised positions reach the vocabulary projection. Gradients are weighted by the global supervised-token count.
- Cross-entropy uses FP32 reductions and overwrites a private BF16 logits buffer with the gradient. This still allocates a vocabulary matrix for selected tokens. Only first-order derivatives are supported.
- Supported head widths: 32, 64 and 128. Vocabulary limit: 32,768. No smear or logit cap. All three profiles fit these shape limits; actual device memory remains a separate constraint.
- Different reduction order and BF16 rounding change training trajectories. The test compares masked loss within 0.005 and full gradient relative L2 error below 0.03. It also checks a two-step Tiny restart and export. These are engineering checks on bounded inputs.
- Resume uses the original recipe, trainer hash, kernel hash and library versions. For an older run, keep the original code for exact resume or export weights there and start a fresh training phase. Exported bundles retain the standard Native interface.

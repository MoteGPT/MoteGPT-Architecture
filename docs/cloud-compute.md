# Cloud compute: plan first, train after the hardware gate

Foundation supports standard and [shared-depth](shared-depth.md) Native profiles.
The [CUDA trainer](gpu.md) adds an optional Triton implementation. The commands
below inspect a target machine and run on local token IDs. The Windows launcher
checks the archived research modules independently.

For a fixed 32,768 positions per update, compare `core` with `core-loop`:

```shell
python -m foundation plan --profile core-loop --global-batch 32 --checkpointing --provider templar --gpu H100 --gpus 1
python -m foundation plan --profile core-loop --global-batch 32 --checkpointing --provider cloudrift --gpu RTX-5090 --gpus 1
```

Repeat with `--profile core` and compare the reported precision before comparing
memory. At nominal 32 GB the planner may select FP32 for Core and BF16 for Core
Loop. The loop retains 28 calls but stores 14 blocks. The corresponding FP32
gradient vectors are 3.96 GB and 2.11 GB (decimal), respectively. These are
payload sizes, not measurements of link traffic. Recheck with `--probe cuda`
in place of provider, GPU and count on the actual node.

## Provider inventory (2026-12-30)

| Provider | Catalog entries (nominal memory, decimal GB) | Backend |
| --- | --- | --- |
| [Modal](https://modal.com/docs/guide/gpu) | T4 16, L4 24, A10 24, L40S 48, A100 40/80, H100 80, H200 141, RTX PRO 6000 96, B200 180, B300 288 | CUDA |
| [Templar Community Grants](https://www.tplr.ai/grants) | A100 (40/80 planning variants), H100 80; exact award node not confirmed | CUDA |
| [CloudRift](https://www.cloudrift.ai/gpu-rentals) | V100 16/32, RTX 4090 24, RTX 5090 32, L40S 48, A100 40/80, RTX PRO 6000 96, H100 80, H200 141, B200 180, B300 288, GB200 186, GB300 288, MI350X 288 | CUDA or ROCm |
| Local | RTX 5060 8, CPU | CUDA / CPU |

Thirty catalog entries include the local RTX 5060; CPU can be probed separately.
This is a planning catalog, not a quote, availability check, guarantee of credit
redemption or certification of the provider's runtime. Rack counts are not
single-node counts. Multi-GPU memory is not pooled by DDP.

## Installation and preflight

Use a provider VM/container with a supported driver and the matching
[official PyTorch build](https://pytorch.org/get-started/locally/).
Python 3.11+ and NumPy are required for the native trainer. CUDA and ROCm builds
are separate; do not install the Windows CPU launcher's environment as a GPU
runtime. New Blackwell devices require a build supporting the actual compute
capability (see Modal's CUDA requirements for B300). For V100 and T4, use FP16
or FP32; native BF16 is not assumed. Ampere and newer NVIDIA cards and MI350X
still require a real dtype operation check.

No cloud API, rental, network connection or GPU initialization is needed for
the catalog. Commands with an explicit CUDA/ROCm probe will actually initialize
the accelerator and perform tiny dtype operations.

~~~bash
python tools/cloud_profiles.py catalog
python tools/cloud_profiles.py probe --backend cpu
# On an allocated NVIDIA instance only:
python tools/cloud_profiles.py probe --backend cuda
# On an allocated AMD instance only:
python tools/cloud_profiles.py probe --backend rocm
~~~

## Estimate fixed-batch configurations

Example: parameter-matched 990,380,088-parameter native shape (28 blocks, width
2048, 16 Q heads, 4 KV heads, feed-forward width 5504, vocabulary 32000).
Use total *executed* block calls in --layers for looped or recurrent models.

~~~bash
python tools/cloud_profiles.py plan --provider templar --gpu H100 --gpus 1 --parameters 990380088 --layers 28 --hidden 2048 --heads 16 --context 1024 --vocab 32000 --global-batch 32 --mode dense --native-runner
# After allocation, replace --provider/--gpu/--gpus with --probe-backend cuda or rocm.
~~~

The planner selects a divisor of global batch using per-device free memory,
common precision, conservative heuristics and headroom. Auto tries supported BF16, FP16, FP32 in that order, reports each estimate, and may prefer the first fitting precision; an explicitly requested dtype never changes. It calculates candidate
micro-batch and accumulation, never changes context or parameter count, and
refuses when none fits. Use --native-runner for the native trainer: applies dense-mode bounds including up to eight ranks, 262144 tokens/microbatch, and up to 4096 accumulation steps. The generic planner also estimates PEFT and larger topologies but does not execute them. Default reserve is 20%. For LoRA specify --mode lora and
--trainable; for QLoRA also supply --quantized. QLoRA estimates include full
dequantized workspace unless a smaller verified bound is specified. The
--checkpoint and --attention sdpa switches are assumptions about execution
(backward recomputation and non-materialized attention respectively), not
instructions that alter the native implementation. The native trainer matches the checkpoint assumption only with --activation-checkpoint. Never enable an assumption
without a matching runtime and numerical check.

Example estimates under default 20% reserve, global batch 32, context 1024,
dense AdamW, eager attention, no recomputation; one GPU. Shapes respectively
990,380,088 parameters (above) and 3,118,202,960 parameters (40 blocks, width
3072, 24 Q/8 KV heads, FF 8192, vocabulary 32000). b = micro-batch, a =
accumulation. These are conservative forecasts, not actual GPU peaks.

| Nominal GPU | ~1B | ~3.1B |
| --- | --- | --- |
| RTX 5090 32 GB | No estimated fit | No estimated fit |
| A100 40 GB | No estimated fit | No estimated fit |
| L40S 48 GB | b1/a32, 32.72 GB | No estimated fit |
| A100 80 / H100 80 | b4/a8, 53.63 GB | No estimated fit |
| RTX PRO 6000 96 GB | b4/a8, 53.63 GB | No estimated fit |
| H200 141 GB | b8/a4, 81.51 GB | b2/a16, 110.05 GB |
| B200 180 / GB200 186 GB | b16/a2, 137.27 GB | b4/a8, 139.02 GB |
| B300 / GB300 / MI350X 288 GB | b16/a2, 137.27 GB | b8/a4, 196.96 GB |

A checkpointed 1B estimate on RTX 5090 at the same context and reserve selects FP32 b1/a32, 24.73 GB (BF16 does not fit this conservative budget). This is only a possible pilot, not a measured fit or speed recommendation. A no-fit result means change the execution plan (smaller context, verified
checkpointing, sharded states, or smaller model), not bypass the guard by
summing memory across devices. The 1B target is a research goal and the 3B
target is conditional. Prioritize a small pilot, then compare equal-token AND
equal-GPU-hour performance. Separately report Russian and English held-out
loss and independent evaluation, with no benchmark test samples in training.

## Native pretraining

Supply user-owned tokenized corpora as separate 1D integer NPY arrays; no
tokenizer, weights, dataset or cloud credentials are shipped here. Use the same
verified tokenizer for all splits, with token IDs in [0,vocab). Distinct file and canonical ID sequence hashes do not prove linguistic or near-duplicate separation.

~~~bash
python tools/cloud_train.py --device cpu --precision fp32 --train train.npy --validation val.npy --checkpoint checkpoints/native.pt --steps 2
~~~

Use a new checkpoint path per experiment and a small geometry first. For
example, after a successful tiny test and actual memory probe on an H100 80 GB,
the 1B-shape pilot (fixed global batch 32, conservative b4/a8 candidate) is:

~~~bash
python tools/cloud_train.py --device cuda:0 --precision bf16 --train train.npy --validation val.npy --checkpoint checkpoints/native-1b.pt --steps 2 --width 2048 --layers 28 --heads 16 --kv-heads 4 --ff 5504 --vocab 32000 --context 1024 --micro-batch 4 --accum 8 --save-every 1
~~~

This command is a proposed pilot, not a measured fit. Confirm the pilot's
memory and loss on the actual device; decrease micro-batch and proportionally
increase accumulation if required before starting a fresh run. On an
allocated GPU, explicitly choose --device cuda:0 and --precision bf16/fp16/fp32
following the successful probe. PyTorch uses cuda:N names for ROCm devices too.
Use the same model geometry, data, environment and device on resume with
--resume and a larger total --steps. Creating a sibling checkpoint .pt.STOP
file requests a stop at the next completed optimizer-update boundary; remove
the STOP file before resuming. Keep checkpoints on durable user-controlled
storage and do not upload them to this source repository.

JSON events contain optimizer steps, target token exposures and elapsed
training time (excludes checkpoint/evaluation overhead). Compare measured
validation loss, tokens/sec and both peak allocated and reserved memory where
available (per-device PyTorch allocator peaks include initialization through validation; they are not whole-device physical usage). Before a long paid run, verify a small 2-step job, resume, then
a short real-shape pilot; only extrapolate cost from measured throughput. Do
not use unverified QLoRA, historical CPU fixtures or custom CUDA kernels as
the cloud trainer's backend.

## Single-node multi-GPU and activation recomputation

After verifying all ranks locally, run a small two-device pilot with torchrun
on a supported cloud Linux environment. For example, with equal-capacity
CUDA or ROCm devices and a trusted local rendezvous:

~~~bash
torchrun --standalone --nproc-per-node=2 tools/cloud_train.py --ddp --device cuda --precision bf16 --train train.npy --validation val.npy --checkpoint checkpoints/native-ddp.pt --steps 2 --activation-checkpoint --micro-batch 1 --accum 4
~~~

This runs 8 sequences per global optimizer update (2 ranks x 1 sequence x
4 accumulation microsteps). The runner is replicated DDP, not FSDP/ZeRO;
each device must fit the whole model and full AdamW state. Reserve enough host RAM and disk for rank-local model/checkpoint loading and data mapping. Neither the planner nor this trainer certifies host-memory peaks. It accepts two
through eight same-node ranks, using Gloo on CPU and NCCL/RCCL on supported
accelerator builds. Rank 0 owns checkpoint writes and validation. Resume
requires matching topology/device/precision and run identity. Only trusted
ranks on the same node are supported; no shared public rendezvous. The
collective timeout defaults to 120 seconds and can be set with
--collective-timeout (30 to 3600 seconds), including time for rank-zero
checkpoint saves and validation. Set a reasonable timeout for a real-shape
pilot and keep checkpoints on durable storage.

For single or multiple devices, --activation-checkpoint recomputes native
blocks using non-reentrant PyTorch checkpointing instead of retaining their
full intermediate graph; it does not change trainable parameters. Opt in
at the start, not mid-resume. CPU parity is tested; accelerator resource
benefit remains unmeasured.

## Local validation

~~~bash
python -B -m unittest -v tools.test_cloud_profiles tools.test_cloud_train
python -B tools/test_cloud_ddp.py
~~~

Verified on Windows CPU with PyTorch 2.11.0+cu128 (CUDA hidden), NumPy 2.4.6: 21 planner tests and 10 training tests passed (2.96 s), plus 1/1 Gloo integration test (30.25 s). On a 2,306-parameter model, two ranks processed 96 supervised labels over three updates; uninterrupted vs one-to-three-step resume matched every model tensor, AdamW state and validation loss exactly. Matched global-batch one-rank control agreed within rtol 2e-5, atol 2e-6. Plain vs activation recompute matched model and optimizer tensors exactly on the tiny single-rank fixture.

The second test is opt-in and launches tiny local Gloo processes; no external
service, GPU, external dataset or downloads are required. On Windows the
installed torchrun agent could not start because its PyTorch build lacked
libuv. The integration test instead launches direct loopback rank environments,
which successfully exercises actual Gloo collectives. Linux torchrun and GPU
collectives still need verification on allocated hardware. A skipped Gloo test
is not a distributed PASS.

## Limits

The cloud layer is portable PyTorch reference code; it does not yet certify
real GPU correctness or throughput, integrated PEFT, model-parallel sharding,
multi-node training, Emmy backward kernels, or the legacy N-series release
artifacts. CloudRift's Emmy compiler should only be evaluated on documented
supported operations with matched outputs/dtypes/shapes; no pretraining
speedup is established.

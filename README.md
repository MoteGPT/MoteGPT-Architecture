<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/header.png">
  <img src="assets/mote.gif" width="100%" alt="MoteGPT Architecture — Small language models. From scratch to chat.">
</picture>

<p align="center">
  <a href="README-RU.md"><b>Русский</b></a>　·　
  <a href="#run-tiny">Quickstart</a>　·　
  <a href="docs/gpu.md">GPU benchmarks</a>　·　
  <a href="docs/foundation.md">Training guide</a>　·　
  <a href="docs/shared-depth.md">Research</a>　·　
  <a href="#license">License</a>　·　
  <a href="https://github.com/MoteGPT/MoteGPT-Architecture/issues/new?template=problem.yml">Report a problem</a>
</p>

**Train, fine-tune and serve a Russian–English Transformer.** MoteGPT includes the [Native decoder](modules/MoteGPT-Native/model.py), a byte-level tokenizer, [training loop](tools/cloud_train.py) and local chat API. Start with the [tiny conversations](examples/foundation-mini.jsonl) or prepare your own corpus.

### Can six blocks do the work of twelve?

`pilot-loop` runs the same six blocks twice. In a local RTX 5060 experiment it kept 12 block calls and reduced the full training checkpoint **from 494 MB to 345 MB**. The shallow control was faster and won the longer-budget recall test on a smaller model. We keep all three variants in the comparison.

[Read the experiment](docs/shared-depth.md) · [Inspect raw runs](docs/results) · [Recompute the tables](tools/review_depth.py) · [Architecture](docs/architecture.md)

| [Profile](foundation/profiles.json) | Standard | Shared depth | Block calls | Context |
| :--- | ---: | ---: | ---: | ---: |
| Tiny | 999,432 | 761,860 | 4 | 128 |
| Pilot | 41.2M | 28.8M | 12 | 1,024 |
| Core · [planned](docs/cloud-compute.md) | 990.4M | 528.0M | 28 | 1,024 |

These are model configurations. The repository ships source and examples; you train the weights.

<details>
<summary><b>What does Tiny say after 60, 120 and 240 steps?</b></summary>

| SFT step | `Hello!` | `Кто ты?` · Who are you? |
| ---: | :--- | :--- |
| 60 | Я MoteGPT. | Привет! Долго |
| 120 | Hi! How is your day going? | Я MoteGPT,, Мира! |
| 240 | Hi! How is your day going? | Я MoteGPT,, небольшая языковая модель. |

These are greedy replies from one [Tiny demo](foundation/demo.py), with trailing spaces removed. Even the double comma came from the model. Both questions appear in training, so this shows memorization. Results can vary between runs.

</details>

## Run Tiny

Use **Python 3.11 x64** on Windows or Linux. No pretrained weights or API key required.

```shell
git clone https://github.com/MoteGPT/MoteGPT-Architecture.git
cd MoteGPT-Architecture
python -m venv .venv
```

Activate the environment with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash. Install [PyTorch 2.11.0 for your hardware](https://pytorch.org/get-started/previous-versions/), then `python -m pip install -r foundation/requirements.txt`.

| Hardware | Device | Training |
| :--- | :--- | :--- |
| Automatic | `auto` | Test CUDA/ROCm, Intel XPU, then CPU for an FP32 update |
| NVIDIA · CUDA | `cuda:0` | FP32; optional FP16, BF16 or [Triton acceleration](docs/gpu.md) on compatible cards |
| Intel and AMD Ryzen CPUs | `cpu` | FP32 training and inference |
| AMD GPU · ROCm (beta) | `cuda:0` | Start with FP32 and a compatible ROCm wheel |
| Intel GPU · XPU (beta) | `xpu:0` | Single-device FP32 with the XPU wheel |

Set `CUBLAS_WORKSPACE_CONFIG=:4096:8` for the [CUDA reproducibility demo](docs/foundation.md#cuda-demo). Hardware support depends on drivers and the installed PyTorch build. See [setup and limitations](docs/hardware.md).

```shell
python -m foundation doctor
python -m foundation demo --device auto --out runs/demo
python -m foundation chat --device auto --bundle runs/demo/bundle
```

Try **`Hello!`** or **`Кто ты?`**. Use `/reset` between questions to clear the 128-token context and `/exit` to quit. Pick a fresh output directory for each demo.

**Something went wrong?** Use `/report` in chat, [open a public issue](https://github.com/MoteGPT/MoteGPT-Architecture/issues/new?template=problem.yml) or [email privately](mailto:MoteGPT.ai@gmail.com). Review diagnostics before sharing. Nothing is sent automatically.

<details>
<summary><b>What happens during the demo?</b></summary>

1. A byte-level BPE tokenizer learns from the training split only.
2. The trainer compares three continuous updates with one update followed by a restart and two more updates.
3. Tiny fine-tunes for 240 steps on assistant replies and their end tokens.
4. A new process reloads the exported weights and compares cached decoding with full recomputation.

Look in `runs/demo/demo.json` for `resume_equal`, `verification.weights_equal` and `cached_text_equal`. The report contains five final replies. To inspect earlier replies, export a copy of `runs/demo/tune/latest.pt` at the corresponding save step with `--data runs/demo/masked`.

</details>

### Take it further

| I want to… | Start here |
| :--- | :--- |
| Train on my own conversations | [Data format, restart and supervised fine-tuning](docs/foundation.md#training-and-recovery) |
| Accelerate training | [BF16, Triton and memory measurements](docs/gpu.md) · [Multi-GPU planning](docs/cloud-compute.md) |
| Connect a local application | [Chat completions and streaming on localhost](docs/foundation.md#local-api) |
| Read the implementation | [Tokenizer](foundation/codec.py) · [Checkpoints](foundation/training.py) · [Inference](foundation/runtime.py) |

## Research notes

Foundation uses the **[Native decoder](modules/MoteGPT-Native)**. It has grouped-query attention, rotary positions and tied embeddings. The [architecture guide](docs/architecture.md) covers the forward pass. [LoRA](modules/MoteGPT-Native/docs/LoRA.md) and [QLoRA](modules/MoteGPT-Native/docs/QLoRA.md) have separate experiments.

Seven other modules can be tested independently. Their results include some useful failures:

- **[MoteMemory](modules/MoteMemory)** — an n-gram baseline beat hashed suffix memory on the recorded byte-level task.
- **[MoteReason](modules/MoteReason)** — shared blocks worked with a known graph depth. Confidence alone was unreliable for choosing when to stop.
- **[MoteFrontier](modules/MoteFrontier)** — none of eight synthetic curriculum candidates passed the second-round quality gate.

| Module | What to inspect |
| :--- | :--- |
| [MoteTrain](modules/MoteTrain) | Tiled NF4 projection and input gradients for frozen CPU weights |
| [MoteDirect](modules/MoteDirect) | Packed INT4/NF4 projections for single-token CPU decoding |
| [PEFT Research](modules/MoteGPT-PEFT-Research) | Sharing a prefix across examples and constraining adapter changes |
| [MoteEval](modules/MoteEval) | Strict answer parsing and paired comparisons on Russian tasks |

<details>
<summary><b>Verify all eight modules on Windows</b></summary>

Double-click `MoteGPT.cmd` with Python 3.11 or 3.12 x64 installed. The launcher checks [source hashes](MODULES.json), sets up `.mote\venv` and downloads pinned CPU dependencies. Compiled checks require 64-bit MinGW-w64 GCC on `PATH`. Missing C coverage is marked **PARTIAL**.

```powershell
.\MoteGPT.cmd doctor
.\MoteGPT.cmd live --module MoteTrain
.\MoteGPT.cmd check --plain --strict
```

To check file hashes alone, run `python tools/verify_modules.py`. The [recorded Windows run](docs/source-hardening.md) passed 17 check groups including three C kernels. Kernel timings only cover the measured operation. See the [launcher guide](docs/launcher.md), [source inventory](docs/source-inventory.md) and [validation policy](docs/validation.md).

</details>

---

[![CPU checks](https://github.com/MoteGPT/MoteGPT-Architecture/actions/workflows/cpu.yml/badge.svg?branch=main)](https://github.com/MoteGPT/MoteGPT-Architecture/actions/workflows/cpu.yml)　 [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Project history](docs/project-history.md)

## License

**Free for noncommercial use outside a business.** You can study, run, modify and share the code under the [MoteGPT Noncommercial Code License 1.0](LICENSE). Keep attribution, document changes and include the same license when sharing.

**Companies and commercial projects need prior written permission**, including internal business trials. Email [MoteGPT.ai@gmail.com](mailto:MoteGPT.ai@gmail.com?subject=MoteGPT%20license%20request) with your name or organization, components and intended use. Wait for written approval before starting.

The license applies to code. It places no additional restrictions on weights or outputs you produce yourself. Third-party terms still apply.

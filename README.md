<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/header.png">
  <img src="assets/mote.gif" width="100%" alt="MoteGPT Architecture — Train a language model on your own CPU. A pixel moth hovers beside a smiling computer.">
</picture>

<p align="center">
  <a href="README-RU.md"><b>Русский</b></a>　·　
  <a href="#run-tiny">Quickstart</a>　·　
  <a href="docs/architecture.md">Architecture</a>　·　
  <a href="docs/foundation.md">Training guide</a>　·　
  <a href="#research-notes">Research</a>
</p>

**What can a model with 999,432 parameters learn on your laptop?** MoteGPT lets you watch a four-layer Transformer go from random weights to its first Russian and English replies. The [training conversations](examples/foundation-mini.jsonl), [decoder](modules/MoteGPT-Native/model.py) and [training loop](tools/cloud_train.py) are all here.

### Same prompt, different checkpoints

| SFT step | `Hello!` | `Кто ты?` · Who are you? |
| ---: | :--- | :--- |
| 60 | Я MoteGPT. | Привет! Долго |
| 120 | Hi! How is your day going? | Я MoteGPT,, Мира! |
| 240 | Hi! How is your day going? | Я MoteGPT,, небольшая языковая модель. |

These are greedy replies from one [Tiny demo](foundation/demo.py) on CPU, with trailing spaces removed. Even the double comma came from the model. Both questions appear in training, so this shows memorization. Results can vary between runs.

## Run Tiny

Use **Python 3.11 x64** on Windows or Linux. No pretrained weights or API key required.

```shell
git clone https://github.com/MoteGPT/MoteGPT-Architecture.git
cd MoteGPT-Architecture
python -m venv .venv
```

Activate the environment with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash. Then run:

```shell
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r foundation/requirements.txt
python -m foundation demo --device cpu --out runs/demo
python -m foundation chat --device cpu --bundle runs/demo/bundle
```

Try **`Hello!`** or **`Кто ты?`**. Use `/reset` between questions to clear the 128-token context and `/exit` to quit. Pick a fresh output directory for each demo.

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
| Use a GPU | [CUDA setup](docs/foundation.md#cuda-demo) · [Plan GPU memory and batch size](docs/cloud-compute.md) |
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

The repository includes source and small fixtures. Private corpora, fitted tokenizers, model weights and benchmark answers are excluded. No new license is granted. Third-party terms still apply.

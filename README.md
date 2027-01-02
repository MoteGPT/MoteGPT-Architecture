# ![MoteGPT Architecture](assets/header.svg)

[![CPU checks](https://github.com/MoteGPT/MoteGPT-Architecture/actions/workflows/cpu.yml/badge.svg?branch=main)](https://github.com/MoteGPT/MoteGPT-Architecture/actions/workflows/cpu.yml)　 **English** · [Русский](README-RU.md)　 /　 [Architecture](docs/architecture.md) · [Foundation](docs/foundation.md) · [Windows](docs/launcher.md) · [Validation](docs/validation.md)

Train a small Russian–English language model from scratch, resume from a checkpoint and chat with it locally. **Foundation** connects the Native decoder to a tokenizer, trainer and inference engine. Seven independent [research modules](#choose-a-module) explore quantization, reasoning, memory, adaptation and evaluation.

## Train a tiny model on CPU

Foundation trains a 999,432-parameter decoder from scratch on [short Russian and English conversations](examples/foundation-mini.jsonl). Start in the repository root with Python 3.11 x64. Create an environment with `python -m venv .venv` and activate it with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash.

```shell
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r foundation/requirements.txt
python -m foundation demo --device cpu --out runs/demo
python -m foundation chat --device cpu --bundle runs/demo/bundle --prompt "Hello!"
```

Use an unused output path for each run. Check `runs/demo/demo.json` for `resume_equal`, `cached_text_equal` and `verification.weights_equal`. The five sample questions come from training and measure memorization. Omit `--prompt` to chat interactively.

**Next:** [CUDA, custom data, SFT and the local API](docs/foundation.md) · [CPU tests and contribution guide](CONTRIBUTING.md) · [Reporting a security issue](SECURITY.md)

## Run the CPU checks on Windows

Double-click **`MoteGPT.cmd`** in the project folder. Use Windows x64 with 64-bit Python 3.11 or 3.12. On first launch the script verifies the source inventory, creates `.mote\venv` and downloads pinned CPU dependencies. Later runs reuse the environment. Live mode shows the active check, its output and elapsed time, then a summary for each module.

```powershell
.\MoteGPT.cmd live                       # Full CPU suite; same as double-click
.\MoteGPT.cmd live --module MoteTrain    # One module
.\MoteGPT.cmd doctor                     # Inspect the setup without downloading
.\MoteGPT.cmd check --plain --strict     # Fail if optional C checks are skipped
```

For compiled checks, put 64-bit MinGW-w64 GCC on `PATH`. Without it, the portable checks still run and missing C coverage is marked **PARTIAL**. The launcher does not use a GPU or fetch model assets. [Offline setup, exit codes and exact coverage →](docs/launcher.md)

## Cloud compute

[Cloud configuration planner and portable native training](docs/cloud-compute.md): estimate memory and fixed global batch for Modal, Templar, CloudRift, and local hardware. The cloud catalog does not allocate resources. Accelerator support requires actual device checks; archived CPU research modules remain separately scoped.

## Choose a module

All eight modules are included locally. No separate repositories need to be cloned. [Verified source inventory and provenance](docs/source-inventory.md).

| Module | What to inspect |
| :-- | :-- |
| [Native / Nexus](modules/MoteGPT-Native) | Causal decoder, grouped attention, recurrent execution and [LoRA](modules/MoteGPT-Native/docs/LoRA.md) / [QLoRA](modules/MoteGPT-Native/docs/QLoRA.md). |
| [MoteTrain](modules/MoteTrain) | Tiled NF4 projection and its input gradient for frozen weights on CPU. |
| [MoteDirect](modules/MoteDirect) | Packed INT4/NF4 CPU projections for decoding one token at a time. |
| [MoteReason](modules/MoteReason) | Shared blocks with a fixed number of passes on synthetic graph tasks. |
| [MoteMemory](modules/MoteMemory) | Hashed suffix memory vs. dense and n-gram baselines in small byte-level models. |
| [PEFT Research](modules/MoteGPT-PEFT-Research) | PrefixVJP reuses a shared prefix; Anchor studies which adapter changes a local penalty can constrain. |
| [MoteFrontier](modules/MoteFrontier) | Generation, verification and difficulty-based selection of synthetic curriculum tasks. |
| [MoteEval](modules/MoteEval) | Strict answer parsing and paired comparisons on Russian-language tasks. |

## Read the results

**Verified on Windows CPU:** all 8 modules passed their 17 registered check groups, including the 3 compiled C kernels, using an existing Python environment. The launcher also passed 14 regression tests. [Hardening results](docs/source-hardening.md). This run tested source behavior on bounded inputs, not a fresh dependency install, model quality or all eight methods working in the same decoder.

- **Kernels:** compare MoteTrain and MoteDirect against their numerical references on the documented shapes. Bytes used by packed weights do not measure total RAM; a faster projection need not speed up a whole training step.
- **Model experiments:** an n-gram control beat MoteMemory in its recorded byte-model experiment. MoteReason used a known graph depth; confidence alone did not route reliably. None of the eight MoteFrontier R2 candidates passed the quality gate.

To check just the snapshot inventory and content hashes, run `python tools/verify_modules.py` against [MODULES.json](MODULES.json). For full native training, the original hash-pinned assets must be supplied separately.

The repository includes small test fixtures. It excludes pretrained weights, fitted tokenizers, private corpora and benchmark answers. No new license is granted. Third-party terms still apply. Pretraining a model of around 1B parameters, with a possible scale-up to 3B, remains a project goal. [Project history →](docs/project-history.md)

![MoteGPT Architecture](assets/header.svg)

[Русская документация](README-RU.md) · [Architecture](docs/architecture.md) · [Validation policy](docs/validation.md) · [Project history](docs/project-history.md)

MoteGPT is an independent small-language-model project. The problem we work on is straightforward: useful language understanding and generation should not depend on expensive hardware. Our research focuses on the cost of training, adapting and running compact models, especially for Russian-language use.

This repository is the source catalogue and integration point. Each component is also maintained as a separate repository. The `modules/` directory contains the same source snapshots, so one clone is enough to inspect the entire architecture.

**Current scope:** private source review. No pretrained 1B/3B model, model weights, training datasets, tokenizer assets or benchmark answers are distributed here. Research modules are not automatically enabled in the native architecture.

## Windows: one-command source check

Double-click **MoteGPT.cmd**, or run `.\MoteGPT.cmd live` from PowerShell. Requires 64-bit x86 Python 3.11 or 3.12. On first run it creates a local virtual environment, installs pinned CPU dependencies and tests all eight source snapshots. A second run reuses that environment. No GitHub credentials, weights or datasets are requested. GCC (64-bit MinGW-w64 on Windows) also enables the compiled CPU kernel checks; a missing compiler is reported, not installed.

See [launcher commands, exit codes and test scope](docs/launcher.md).

## Design

| Layer | Component | Responsibility |
| :-- | :-- | :-- |
| Model | [Native / Nexus](modules/MoteGPT-Native) | Decoder, attention, local windows, recurrent block execution and native training/adapter paths |
| Adaptation | [LoRA](modules/MoteGPT-Native/docs/LoRA.md), [QLoRA](modules/MoteGPT-Native/docs/QLoRA.md) | Low-rank updates, native NF4, parameter and checkpoint validation |
| Training | [MoteTrain](modules/MoteTrain) | Tiled NF4 frozen projection and input-gradient primitives |
| Inference | [MoteDirect](modules/MoteDirect) | CPU packed INT4/NF4 projection research |
| Reasoning | [MoteReason](modules/MoteReason) | Shared repeated blocks and explicit bounded computation |
| Memory | [MoteMemory](modules/MoteMemory) | Parameter-matched hashed conditional memory |
| Adaptation research | [MoteGPT-PEFT-Research](modules/MoteGPT-PEFT-Research) | Shared-prefix VJP and activation-sketch retention experiments |
| Data curriculum | [MoteFrontier](modules/MoteFrontier) | Verifiable synthetic curriculum selection and controlled adaptation |
| Evaluation | [MoteEval](modules/MoteEval) | Independent scoring and base/candidate comparisons |

## Repository structure

```text
MoteGPT-Architecture/
  assets/          visual identity
  docs/            technical notes and validation policy
  modules/         self-contained source snapshots and their READMEs
  MODULES.json     file counts and reproducible content hashes
  tools/           integrity verification for these snapshots
```

```bash
python tools/verify_modules.py
```

That command verifies the included module files against the catalogue's exact inventory and hashes. For a method-specific check or installation, follow the README in its module. There is deliberately no command that turns all research fixtures on in a real model.

## What the evidence says

- Native/Nexus provides the original model and adaptation research paths, including grouped attention and checkpoint contracts. Full original training requires separately supplied, hash-pinned assets.
- MoteTrain and MoteDirect target CPU efficiency on supported projection shapes. Isolated kernel results and compressed persistent weight sizes are not complete-model memory or speed measurements.
- MoteMemory and MoteReason demonstrate specific tiny-model mechanisms. Neither establishes general language reasoning improvement. The stronger conventional n-gram baseline and the failed confidence-only routing controls are documented.
- The tested MoteFrontier self-improvement candidates failed their quality gate. They remain experiments rather than defaults.

The next larger model target is original pretraining around 1B parameters, with a possible scale-up to 3B. That work requires validated data, measured compute budgets and independently evaluated checkpoints. No leaderboard ranking is claimed.

## Module repositories

| Repository | Source |
| :-- | :-- |
| [MoteGPT-Native](https://github.com/MoteGPT/MoteGPT-Native) | Native model and Nexus |
| [MoteTrain](https://github.com/MoteGPT/MoteTrain) | Training kernels |
| [MoteDirect](https://github.com/MoteGPT/MoteDirect) | Packed inference kernels |
| [MoteReason](https://github.com/MoteGPT/MoteReason) | Recurrent computation research |
| [MoteMemory](https://github.com/MoteGPT/MoteMemory) | Conditional memory research |
| [MoteGPT-PEFT-Research](https://github.com/MoteGPT/MoteGPT-PEFT-Research) | Adapter research |
| [MoteFrontier](https://github.com/MoteGPT/MoteFrontier) | Curriculum and self-improvement research |
| [MoteEval](https://github.com/MoteGPT/MoteEval) | Evaluation infrastructure |

This collection is private pending source and licensing review. There is no new license grant; third-party methods and dependencies retain their respective attribution and licenses.

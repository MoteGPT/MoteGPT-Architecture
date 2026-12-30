# Project history

MoteGPT began as a small-model experiment and grew into two related lines of work:

- **Native small language models:** the early V1, V2, V2.5, and Nexus designs; later the N-series and unified training/release work. The native line is the basis for future training from random initialization.
- **Model adaptation:** controlled LoRA and QLoRA experiments on an existing open-weight model, Nanbeige4.3-3B. The upstream model is not a native MoteGPT architecture. Its weights and model-specific source are not re-published here.

The project also studies optional methods for conditional computation, memory, adaptation, and low-resource execution. Experiments on tiny models or isolated primitives do not establish large-model accuracy or speed. Failed comparisons are retained as evidence, not silently turned into defaults.

The project target is an independently trained compact model (approximately 1B parameters initially, potentially scaling to 3B) suitable for modest hardware. It is a research and engineering goal, not a released 1B/3B checkpoint or a claimed MERA leaderboard ranking.

# Source hardening — 2026-12-30

The following measurements are controlled Windows CPU fixtures compared with the
previous public source revision, not whole-model or accelerator benchmarks.

| Module / workload | Before | After | Scope |
| --- | ---: | ---: | --- |
| Native, last-token prefill, B1 T128 V30003 W64, 2 layers | 10.74 ms | 1.96 ms | Median 31 paired trials, one thread; equivalent last logits. Output tensor payload 15,361,536 to 120,012 bytes, not peak RAM. |
| V2 toy, capacity 40, window 4 | 84,480 B | 35,328 B | Persistent KV storage, identical outputs including eviction. A separate 80-pair decode test measured 5.22 to 5.72 ms/token with safety checks. |
| Direct, 96-token fixture | 331,776 B | 221,184 B | Retained KV backing storage, not total process RSS. |
| Direct INT4 unpack, 1024 x 3072 | 4.64 ms | 3.41 ms | Median 40 alternating pairs, one CPU thread; exact unpack parity. |
| Memory, 16k unique contexts, 128 reference train contexts | 34.79 MiB | 10.22 MiB | Python tracemalloc peak; unchanged NLL and accuracy. |
| Effort, 4096 rows | 72.96 us | 37.47 us | Median 10 rounds of 300 calls; identical routing. |
| Frontier, 768 tasks | 13,506,172 B | 663,388 B | Python tracemalloc peak; exact task digest, 7 paired trials (median 139.20 to 126.24 ms). |
| Evolve candidate selection | 54.71 ms | 2.08 ms | Seven seeds; exact ordered results, separate 20 Adam updates matched. |
| Launcher, synthetic 8 MiB stdout with no newline | 16,856,124 B | 321,161 B | Python tracemalloc peak in paired fixture before final child-gate hardening; not process RSS or speed. |
| Nexus prompt-key representation (2049 token IDs) | 16,432 B | 4,131 B | Key object size only; no hash collision or semantic approximation. |

Corrections include request-owned caches and failure cleanup, last-logit projection,
validation of mutable quantized tiles, bounded checkpoint/NPZ parsing, detached
anchor references, finite probability calculations, bounded curriculum/HTTP
responses, rollback on invalid optimizer updates, and subprocess output/descendant
lifetime limits. Historical hash-pinned implementations are retained; use the
maintained Native inference facade documented in its module README. Original
release receipts and weights remain necessary for archived replay.

No CUDA/ROCm tests, total VRAM measurements, new full-size training, model quality
claim, or proof that all defects are eliminated. Results do not transfer
automatically to another OS, device, model shape, or dtype.

## Integration check

Windows x64, actual torch 2.11.0+cu128 used CPU-only with CUDA hidden, NumPy 2.4.6 and MinGW-w64 GCC. Source hashes: 8 modules / 288 files. Launcher regression tests: 14/14. Command: MoteGPT.cmd live --use-current --offline --strict. All 17/17 registered check groups passed (8/8 modules, three compiled C kernels; 57.5 s total). Historical artifact-dependent tests are out of scope.

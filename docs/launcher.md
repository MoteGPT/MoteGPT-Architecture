# Windows source launcher

From an extracted archive or a Git checkout, double-click **MoteGPT.cmd**. In PowerShell, use:

~~~powershell
.\MoteGPT.cmd live
~~~

First run: verify all source hashes, create **.mote\venv**, install the pinned Python dependencies, then run bounded CPU checks. Later runs reuse the environment. The console shows live child output, per-check elapsed time and a final table; bounded UTF-8 logs are in **.mote\logs**. A double-click leaves the result on screen until Enter. Redirected output contains no animation.

### Commands

| Command | Use |
| --- | --- |
| MoteGPT.cmd list | List registered modules and exact tests. No setup. |
| MoteGPT.cmd setup | Prepare the isolated Python environment and check dependencies; do not run the suite. |
| MoteGPT.cmd doctor | Verify sources, inspect the existing managed environment, check CPU packages and report GCC. Never downloads. |
| MoteGPT.cmd live --module MoteDirect | Run only the named module. Repeat --module to select more. |
| MoteGPT.cmd check --plain --strict | Line-oriented output; missing optional C kernel coverage is an error. |
| MoteGPT.cmd live --verbose | Stream child output instead of a single updating line (the diagnostic cap still applies). |
| MoteGPT.cmd check --offline | Use the installed managed environment; missing packages block the run. |

**Existing Python (no installs).** Set MOTE_PYTHON to the full executable path if needed; --use-current uses that interpreter without changing it. The managed profile pins NumPy 2.3.5 and PyTorch 2.11.0+cpu; an explicit existing environment reports its actual versions and is not certified as that profile.

~~~powershell
$env:MOTE_PYTHON = 'C:\path to environment\Scripts\python.exe'
.\MoteGPT.cmd live --use-current --offline
~~~

**Requirements:** Windows x64; 64-bit CPython 3.11 or 3.12. Internet is needed only for a new managed setup (PyPI binary wheels and the [official CPU PyTorch index](https://download.pytorch.org/whl/cpu/torch/)). No package is installed globally. Optional C paths need **x86_64-w64-mingw32 GCC** on PATH; MSVC alone is not used. No compiler is installed by the launcher. Each selected module's manifest-listed files are copied to a fresh temporary directory and SHA-256 verified before execution. Untracked files are not copied. Generated libraries and synthetic test outputs stay there and are removed after the run. Three vendored loaders expect names ending in .so; on Windows the compiler still emits native Windows shared libraries.

### What the table means

- **PASS:** the registered CPU checks for this module actually ran and passed. This does not certify every historical experiment.
- **PARTIAL / SKIP:** the portable tests passed but optional C checks could not run because GCC was absent. The reason is printed for each missing check.
- **BLOCKED:** a required runtime or dependency is missing. **FAIL:** build, import, checksum, timeout or numerical test failed. A present but broken compiler is a failure, not a skip.
- **OUT OF SCOPE:** capabilities intentionally excluded from this source-only suite, with the missing prerequisite named. They do not become PASS in strict mode.
- Exit codes: **0** selected required checks passed (or the requested utility completed), **1** failing checks, blocked module(s), integrity failure or strict-mode skips, **2** unavailable environment or invalid arguments, **130** interrupted. A failing module stops its remaining checks. Other selected modules still run.

### Coverage

| Module | What is exercised |
| --- | --- |
| MoteGPT-Native | Synthetic microdecoder checks, Nano1M CPU forward/backward, maintained request cache parity/lifetime, and Nexus RC lifecycle guards. No full-size training session. |
| MoteTrain | Tiled NF4 forward/input gradients versus dense reconstruction; compiled decoder tests if GCC is present. |
| MoteDirect | Packed INT4 projection versus a rounding oracle; compiled INT4/NF4 numerical, fallback and guard tests if GCC is present. |
| MoteReason | Explicit-depth routing fixture; shared pointer gradients, number of block calls, synthetic save/load. Not trained-checkpoint replay. |
| MoteMemory | Synthetic CPU checks of hashed memory, gradients, causal features, finite probability calculations, bounded restore and round trip. |
| MoteGPT-PEFT-Research | Four Anchor/Prox CPU numerical/edge suites. PrefixVJP needs the exact separately pinned upstream source release. |
| MoteFrontier | Curriculum and verification tests, including a temporary loopback HTTP mock, plus eight source-only Evolve regression tests. No remote teacher or model-quality measurements. |
| MoteEval | Strict answer parsing and loopback endpoint validation; no model answers or leaderboard run. |

Checks use disposable synthetic tensors, including backward and optimizer-state checks where the original unit tests require them. Training jobs, GPU tests, actual model inference, uploads and sourcing external model assets are not part of this launcher. Each module runs independently; this is a shared entry point, not a single model with all research methods switched on.

MoteTrain compares FP32 results bit for bit. Its child process sets **MKL_CBWR=COMPATIBLE** to use the reproducible Intel MKL code path when available. This setting is not a performance benchmark or a relaxation of the numerical assertions.

The launcher limits diagnostic memory even when a subprocess prints a huge line or floods stdout: fixed 8 KiB reads and a bounded queue, clipped diagnostic records, and a per-check log cap (256 Ki characters or 2,048 lines). The last six nonempty records are retained for errors. On Windows, the actual child starts only after a Job Object owns the gated base CPython wrapper (not the venv redirector); on POSIX, the child owns a new process group. Timeouts and cancellation clean up descendants. Source validation streams file hashes, rejects symbolic links and Windows reparse points, and refuses edited manifests during a run. The verified source collection is not a sandbox for running hostile code. File checks are not a defense against every possible concurrent filesystem reparse race; the disposable copy's bytes are independently verified before execution.

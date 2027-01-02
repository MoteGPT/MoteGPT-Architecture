# Working on MoteGPT

Bug reports and proposed changes can be written in English or Russian. Include the command, expected behavior, actual result, Python and PyTorch versions, OS and device. Use a minimal synthetic example. For sensitive reports, follow [SECURITY.md](SECURITY.md).

## Local checks

Use Python 3.11 x64 and the [Foundation setup](docs/foundation.md) from the repository root. The first command only needs the standard library. The [GPU checks](docs/gpu.md) skip automatically without compatible hardware and Triton.

```shell
python tools/verify_modules.py
python -B -X utf8 -m unittest discover -s tests
python -B -X utf8 -m unittest discover -s tools
```

The last command starts local Gloo workers. Allow loopback connections. For full Windows module coverage, see the [launcher guide](docs/launcher.md). Report skipped checks and indicate whether you used a GPU.

## Before submitting

- Keep changes focused. Add a regression test for behavior changes and update both README files if setup changes.
- Preserve exact bytes in `modules/`. Coordinate intentional module changes with updates to `MODULES.json` and any affected snapshot manifests. Review the diff before changing hashes.
- If Foundation gains a runtime dependency, update `foundation/requirements.txt` or the explicit file list in `tools/pack_foundation.py` as appropriate.
- Keep local inputs in `datasets/` or `private/` and outputs in `runs/`. Check `git status --short` and `git diff --cached` for private content. Only include fixtures you have permission to share.
- Follow the [validation policy](docs/validation.md) for performance and quality claims. Include hardware, precision, workload and the baseline.

The [MoteGPT Noncommercial Code License](LICENSE) permits noncommercial sharing of code and changes outside corporate use under the same terms. Preserve attribution, describe changes and include the license. Corporate or commercial use requires prior written permission from [MoteGPT.ai@gmail.com](mailto:MoteGPT.ai@gmail.com). Third-party terms still apply.

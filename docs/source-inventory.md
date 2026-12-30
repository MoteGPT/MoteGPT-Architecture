# Consolidated source inventory

MoteGPT-Architecture contains all eight modules from the private architecture repositories as ordinary tracked files (not submodules). Their Git tree IDs were compared with the standalone main commits on 2026-12-30; all eight matched exactly. The table records the source revisions before consolidation; later edits belong in this repository. No weights or data were transferred.

| Module | Files | Source commit | Source tree |
| :-- | --: | :-- | :-- |
| [MoteDirect](../modules/MoteDirect) | 16 | `6b629558c98e3e2be1365f8d8e437203a2fc3973` | `e19801f8f0020163b653051be0a8231cbf513a0c` |
| [MoteEval](../modules/MoteEval) | 6 | `c1a7eca9d1d820dc69f4051a6b8468b5939cdd64` | `247fa4c048d2c851705b99a5cdd5990966f7a38d` |
| [MoteFrontier](../modules/MoteFrontier) | 9 | `d5c7002288b32442d71c6697ef253ceac5eb3d98` | `55cfed93c83ab9d29fe721e5741e1c57fa4c5a10` |
| [MoteGPT-Native](../modules/MoteGPT-Native) | 202 | `1f7e915d5549d6326d4c39f0df2de82e5787d781` | `55030fa258dd0591ca130997c36590b95c7002d9` |
| [MoteGPT-PEFT-Research](../modules/MoteGPT-PEFT-Research) | 19 | `e82602bec7a3a2780614754cbb5ef329876a3c5c` | `25eeb5238618fef1e5edf20ecd2c6d3f15c1bdff` |
| [MoteMemory](../modules/MoteMemory) | 7 | `817433e8909c666df037c9fa59019c65fa8d58f2` | `01a4e21833e5416d1eae191d55b10883654e5cbd` |
| [MoteReason](../modules/MoteReason) | 13 | `8bab8a8c74aafb78e557bbfe25d1c8c9fa8e1cbd` | `2f3fc6fd0e718dc35b479d8c4ac14d979e981d6a` |
| [MoteTrain](../modules/MoteTrain) | 12 | `88753fa23a07a7aa816a2d2439b91d7835cdbe5c` | `4c52053a59cb3436e512ea69fce749a49eb677eb` |

At consolidation: 284 module files. Later reviewed updates are reflected in the current `MODULES.json`; the source tree IDs above are historical. Verify SHA-256 contents with `python tools/verify_modules.py`. Run the existing CPU check suite using `MoteGPT.cmd live` on Windows. The source consolidation does not establish integration into a single trained model.

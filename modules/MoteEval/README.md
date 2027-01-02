# MoteEval

![MoteEval: pair baseline and tuned answers by task ID to count gains and losses.](assets/card.svg)

MoteEval compares two models on the same Russian-language questions. It reports which answers the tuned model gained and which it lost, even when the totals are identical.

[Quickstart](#quickstart) · [Inputs and results](#inputs-and-results) · [MoteGPT Architecture](https://github.com/MoteGPT/MoteGPT-Architecture)

## Quickstart

Run the included parser and endpoint checks with Python's standard library. No model or private suite is needed.

```bash
python -B -m unittest -v test_source
python -B score.py --help
python -B local_run.py --help
```

For a real comparison, supply your own held-out suite and prediction files. Use fresh output filenames; the scorer refuses to overwrite an existing report.

```bash
python -B score.py score --suite suite.json --predictions base.jsonl --out baseline-report.json
python -B score.py compare --suite suite.json --base base.jsonl --tuned tuned.jsonl --out paired-report.json
```

## Inputs and results

| File or result | What matters |
| --- | --- |
| Suite | A JSON array with one record per task: `id`, `domain`, `family`, `system`, `prompt`, `answer`, `eligible`, `source`. Keep answer keys out of training and model requests. |
| Predictions | One JSONL file per model. Match rows by `id`; `content` is the model's raw response. Error or missing rows are not complete pairs. |
| Scoring | Strict correctness requires a single JSON `answer` field of the expected type and the correct value. A separate content score accepts some formatting variations. |
| Paired results | Read `complete_pairs` and `missing_pairs` before `gained`, `lost` and `delta_points`. Equal totals may conceal regressions on individual tasks. |

[The local runner](local_run.py) accepts request rows containing only `id`, `system` and `prompt`. It calls an already running chat-completions server on a numeric loopback address and writes a metadata sidecar. Retain both sidecars so [the scorer](score.py) can compare request hashes and generation settings. A local address does not prove which model answered.

The original diagnostic used 127 eligible tasks across five domains. Its questions, source extracts, answer keys and outputs are not distributed. This repository is a local evaluator, not an official MERA runner or leaderboard result.

Source: Workbench Night Eval.

Original MoteGPT code: [noncommercial license](../../LICENSE). Corporate or commercial use requires [prior written permission](mailto:MoteGPT.ai@gmail.com).

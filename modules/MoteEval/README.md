# MoteEval

Strict JSON answer parsing, paired quality comparison and local endpoint harness for Russian-language model evaluation. Original private evaluation tasks, source extracts, answer keys and outputs are intentionally not included. Bring independently authored evaluation inputs; never reuse an evaluation key in training.

```bash
python -B -m unittest -v test_source
python -B score.py --help
python -B local_run.py --help
```

The previous evaluator used 127 eligible fresh tasks across five domains. The infrastructure is not MERA and does not establish a model's leaderboard score. The local endpoint only verifies its configured address, not the identity of a remote upstream model behind it.

Source: Workbench Night Eval. No license grant is added here.

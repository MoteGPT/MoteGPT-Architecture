# MoteFrontier

![MoteFrontier: five attempts per task; the selector targets one correct answer out of five.](assets/card.svg)

MoteFrontier selects practice tasks from the edge of a model's current ability. It grades sampled answers against generated keys, then picks tasks near a 20% solve rate. An equal-quota random sampler provides the control.

[Run the fixture](#run-the-fixture) · [Test an adapter](#test-an-adapter) · [MoteGPT Architecture](https://github.com/MoteGPT/MoteGPT-Architecture)

## Run the fixture

From the repository root, use fresh output names. This path needs Python, not a model server or GPU.

```bash
python -B -m unittest -v test_frontier
python -B frontier.py prepare tasks
python -B frontier.py mock pool.jsonl --samples 5
python -B frontier.py select pool.jsonl selected --method frontier --samples 5 --quota 16 --allow-mock
```

The example writes 96 labeled rows to `selected/mock_train.jsonl`. Those rows exercise the pipeline; the synthetic responses do not measure a model.

| Stage | What to inspect |
| --- | --- |
| Prepare | Six Russian task families; 576 pool, 96 validation and 96 test tasks. IDs are disjoint, but all splits use the same generator families. |
| Sample | For real responses, run `python -B frontier.py rollout --help` and supply an existing loopback server, a model name and a declared checkpoint hash. The runner cannot verify the server's model identity. |
| Select | Compare `--method frontier` with `--method stratified` on the same pool, seed and per-family quota. Leave off `--allow-mock` for actual model runs. |
| Evaluate | Use `grade` or `compare` on validation or test responses. Keep the keys under `tasks/private/` out of training. |

## Test an adapter

The separate [Evolve experiment](evolve/evolve_r2.py) trains a small NumPy MLP on a synthetic task and compares the two sampling methods. From the repository root:

```bash
python -m pip install -r requirements.txt
cd evolve
python -B evolve_r2.py --out evidence
python -B evolve_r2.py --out replay_check
python -B evolve_r2.py --export-run evidence --jsonl evidence/sample-frontier.jsonl --seed 701 --arm frontier --cycle 0
python -B -m unittest -v tests
```

**Reference result:** all eight candidate adapters failed the independent acceptance test. Selecting tasks near the target solve rate did not establish better model quality. No Nanbeige or MERA gain has been measured here.

Source: Frontier Lab R1/R2. This repository distributes the generator and experiment code, not raw tasks or saved weights.

Original MoteGPT code: [noncommercial license](../../LICENSE). Corporate or commercial use requires [prior written permission](mailto:MoteGPT.ai@gmail.com).

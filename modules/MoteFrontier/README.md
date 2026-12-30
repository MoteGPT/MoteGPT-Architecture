# MoteFrontier

Verified curriculum selection and bounded self-improvement experiments. `frontier.py` prepares 768 synthetic Russian tasks and supports an explicitly running local model endpoint; no training or network setup is performed by default. `evolve/` compares a frontier curriculum against equal stratified sampling using a tiny synthetic NumPy MLP.

```bash
pip install -r requirements.txt
python -B -m unittest -v test_frontier
python -B frontier.py prepare tasks
cd evolve
python -B evolve_r2.py --out evidence
python -B evolve_r2.py --out replay_check
python -B evolve_r2.py --export-run evidence --jsonl evidence/sample-frontier.jsonl --seed 701 --arm frontier --cycle 0
python -B -m unittest -v tests
```

All eight original Evolve R2 candidate adapters were rejected by their independent gate. Frontier selection is supported by verified synthetic labels and an isolated mock/localhost protocol, not a measured Nanbeige or MERA improvement. Do not mix the held-out answer keys with training data. No raw tasks or saved checkpoint weights are distributed.

Source: Frontier Lab R1/R2. No license grant is added here.

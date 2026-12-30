# MoteReason

Shared recurrent blocks for small-model research. The pointer experiment trains a 28,800-parameter neural model on synthetic 16-symbol graph composition. The effort controller reuses frozen parameters and executes a third pass for selected rows.

## Run

```bash
pip install -r requirements.txt
cd pointer
python -B -m unittest -v test_pointer test_predict
python -B pointer.py --out results
```

Routing-only source smoke (NumPy, no checkpoint):

```bash
cd effort
python -B -m unittest -v test_source
```

The archived effort fixture hit 4,096/4,096 graph answers on each of two seeds at 2.5 passes rather than 3. This was an **explicit requested-hop router**, not an automatic reasoning controller. Confidence-only routing failed to improve over the random control. No language-model or GPU benefit has been established. Original frozen-weight replay tests are retained in `effort/tests.py`; release checkpoints are not shipped. The source smoke tests routing and call counts with a deterministic non-neural fixture, not trained-model accuracy.

Source: MoteGPT NEXT P1 and Frontier Lab R1. Independent original project research; no license grant is added here.

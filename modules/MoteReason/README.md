# MoteReason

![Effort router: two passes for every row, then a third pass for selected rows.](assets/card.svg)

How much work should a small model spend following a chain? MoteReason separates two questions: can a shared block learn to follow pointers, and can it skip a pass when the requested depth is already known?

[Pointer model](pointer/pointer.py) · [Effort router](effort/effort.py) · [Architecture index](https://github.com/MoteGPT/MoteGPT-Architecture)

| Experiment | What changes | Control |
|---|---|---|
| Pointer (P1) | A 28,800-parameter model follows 1 or 3 edges on synthetic 16-symbol graphs. Each hop reuses the same learned block. | A fixed two-pass model sees the same graphs and hop labels, with the same average block-call budget. |
| Effort (R1) | Frozen P1 weights run two passes on all rows, then a third pass on selected rows. | Fixed depth, random selection and confidence-based selection. |

## Run from source

From the repository root, install the pinned dependencies and run the checks that need no saved weights:

```bash
python -m pip install -r requirements.txt
cd pointer
python -B -m unittest -v test_pointer test_predict.PredictTests.test_reject_malformed
cd ../effort
python -B -m unittest -v test_source
```

The pointer tests check shared gradients, call counts and invariance to table order. The router test uses a deterministic, non-neural stand-in: it checks which rows get a third pass, not answer accuracy.

To train the pointer and run its prediction tests, start **again from the repository root**. The `pointer_results` directory must not already exist. The trainer creates it where the prediction tests expect it.

```bash
cd pointer
python -B pointer.py --out pointer_results
python -B -m unittest -v test_predict
```

## What the routing result means

In the archived effort experiment, the **requested-depth** router answered **4,096/4,096** graphs on each of two seeds at **2.5 block calls per row**, compared with three for fixed depth. The hop count was an input. Confidence alone did not beat random routing. Fewer block calls here do not establish lower wall-clock latency or better language-model reasoning.

The [frozen-weight replay tests](effort/tests.py) are retained for users with the original fixture. Checkpoints are not distributed. Source: MoteGPT NEXT P1 and Frontier Lab R1.

Original MoteGPT code: [noncommercial license](../../LICENSE). Corporate or commercial use requires [prior written permission](mailto:MoteGPT.ai@gmail.com).

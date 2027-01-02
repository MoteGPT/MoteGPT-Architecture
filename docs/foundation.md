# Foundation: from conversations to a local model

[Русский](foundation-ru.md) · [Profiles](../foundation/profiles.json) · [Example input](../examples/foundation-mini.jsonl)

Run commands from the project root using Python 3.11 x64. For CPU, install PyTorch 2.11.0 from the CPU wheel index and run `python -m pip install -r foundation/requirements.txt`. For NVIDIA, use a separate environment with the [PyTorch build](https://pytorch.org/get-started/previous-versions/) for your driver, then install the same requirements. Check `python -c "import torch; print(torch.cuda.is_available())"` before choosing CUDA. Device selection is explicit; CUDA failures stop the run.

For faster NVIDIA training, see [Triton setup, performance and memory measurements](gpu.md). The optional `--fast` flag applies to `train`. For a CPU-only environment, install `python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu` before the requirements.

## CUDA demo

Set `CUBLAS_WORKSPACE_CONFIG` to `:4096:8` before starting Python (`$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'` in PowerShell or `export CUBLAS_WORKSPACE_CONFIG=:4096:8` in Bash).

```shell
python -m foundation demo --device cuda:0 --out runs/demo
python -m foundation chat --device cuda:0 --bundle runs/demo/bundle --cuda-graph
```

Choose a fresh output directory. The demo trains a byte-level BPE tokenizer, compares three uninterrupted updates with a resumed run, fine-tunes on assistant replies and verifies the exported weights in a new process. `demo.json` records cache parity and recall of training prompts. The tiny profile has a 128-token context including the response budget. Use `/reset` to clear history and `/exit` to leave.

## Training and recovery

Start with the included fixture. For your own JSONL, keep related conversations in one `group`, set `split` to `train`, `validation` or `exclude`, and retain `id`, `source`, `license` and `lang` (`ru` or `en`). Supply `text` or alternating user/assistant `messages`. Verify permissions and remove personal data before ingestion. The tokenizer fits on training text only.

```shell
python -m foundation prepare --profile tiny --input examples/foundation-mini.jsonl --out datasets/base
python -m foundation train --device cpu --data datasets/base --out runs/base --steps 2 --every 1 --horizon 4
python -m foundation resume --data datasets/base --out runs/base --steps 4
python -m foundation export --device cpu --checkpoint runs/base/latest.pt --data datasets/base --out runs/base/bundle
python -m foundation verify --device cpu --checkpoint runs/base/latest.pt --data datasets/base --bundle runs/base/bundle
```

`--steps` is the total target. Keep the environment, trainer and data unchanged. To request a stop, create `latest.pt.STOP` in the run directory and remove it before resuming. `recover --help` describes copying the previous checkpoint into a new run.

For supervised fine-tuning, reuse the base tokenizer and initialize from the exported bundle. Only assistant replies and their closing EOS tokens contribute to the loss.

```shell
python -m foundation prepare --profile tiny --input examples/foundation-mini.jsonl --sft-from datasets/base --out datasets/sft
python -m foundation train --device cpu --data datasets/sft --init runs/base/bundle --out runs/sft --steps 2 --every 1
```

These short runs exercise the training pipeline. The larger Pilot experiments require separate data and weights. The private import commands and evaluation suites are optional.

## Shared-depth profiles

Exact resume checks the trainer source hash. Resume existing runs on the revision that created them. For a new training phase, export the weights on that revision and initialize a matching model from the bundle.

`tiny-loop`, `pilot-loop` and `core-loop` are experimental alternatives to the standard profiles. Each runs its physical stack twice. Select the profile at data preparation and keep it through SFT, export and inference. Standard and loop checkpoints are distinct. See the [experiment](shared-depth.md) before choosing a variant.

```shell
python -m foundation prepare --profile tiny-loop --input examples/foundation-mini.jsonl --out datasets/tiny-loop
python -m foundation train --data datasets/tiny-loop --out runs/loop --device cuda:0 --precision bf16 --fast --fused --checkpointing --steps 3 --every 1 --batch 2
python -m foundation export --device cuda:0 --checkpoint runs/loop/latest.pt --data datasets/tiny-loop --out runs/loop/bundle
python -m foundation check-graph --device cuda:0 --bundle runs/loop/bundle --out runs/loop/graph.json --steps 8
```

These are engineering checks. For CPU use `--device cpu`, omit `--precision bf16 --fast --fused` and replace `check-graph` with the CPU verification command above using the loop paths.

## Local API

```shell
python -m foundation serve --device cpu --bundle runs/demo/bundle --port 8091
```

Read `GET http://127.0.0.1:8091/v1/models`, then send the returned model ID and a `messages` array to `POST /v1/chat/completions`. Include the full history on each request. Greedy generation supports `temperature: 0`, `max_tokens` and `stream: true` for SSE. Keep the server on loopback; it handles one request at a time and rejects browser origins. Stop with Ctrl+C.

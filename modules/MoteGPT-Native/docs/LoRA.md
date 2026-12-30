# MoteGPT-LoRA

The implementation lives in `nexus/peft.py` (see `Spec`, `LoRALinear`, attachment and checkpoint paths), with rank profiles in `nexus/rank_profile.py` and unit/integration tests in `nexus/test_peft.py`. It adapts frozen projections with a low-rank A/B update; it is not a standalone language model.

Run the shared native repository with Python, PyTorch and the pinned tokenizer, then `python -B -m unittest nexus.test_peft`. Production use additionally requires the original verified source and model assets. Do not copy only peft.py into a separate repo and claim it is independently runnable.

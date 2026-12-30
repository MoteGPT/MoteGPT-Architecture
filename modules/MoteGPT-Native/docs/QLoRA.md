# MoteGPT-QLoRA

The native NF4 implementation is `nexus/nf4.py`: group-64 NormalFloat4 quantization, packed uint8 storage and a quantized linear module. `nexus/peft.py` attaches the same low-rank adapters and defines the format and cache lifecycle. See `nexus/test_peft.py`, `nexus/test_residual.py` and `nexus/test_preparation.py` for synthetic functional checks.

The codebook follows NF4 from QLoRA/bitsandbytes. The primitive does not retain a dense frozen weight in runtime state; transient dequantization and other model allocations still matter. Full-model quantization, quality and hardware performance depend on the verified original assets and are not demonstrated by the source-only repository.

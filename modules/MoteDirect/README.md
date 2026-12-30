# MoteDirect

CPU-specific packed INT4 and native NF4 inference research. The C kernels operate directly on packed weights for supported single-vector geometries. Scalar and AVX2 paths are available; the NF4 implementation pins its native upstream source by hash.

```bash
pip install -r requirements.txt
gcc -O3 -Wall -Wextra -Werror -fPIC -shared -ffp-contract=off -o int4/direct.so int4/direct.c
gcc -O3 -Wall -Wextra -Werror -fPIC -shared -ffp-contract=off -o nf4/nf4_direct.so nf4/nf4_direct.c
(cd int4 && python -B -m unittest -v test_direct)
(cd nf4 && PYTHONPATH=.. python -B -m unittest -v test_nf4)
```

Prior byte-LM runs compressed persistent parameter bytes by 81.07% and observed 1.24–2.01× packed decoding speedup depending on prompt and seed. Not total RSS, not a result on large language models, not NVFP4/GGUF compatibility. No trained weights are supplied; full QAD recreation additionally requires the original training and teacher artifacts.

Source: Workbench Night Direct. NF4 codebook attribution: QLoRA / bitsandbytes. No license grant is added here.

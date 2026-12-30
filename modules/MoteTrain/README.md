# MoteTrain

Experimental tiled native NF4 training primitive for frozen weights and first-order input gradients; C/AVX2 decoding with a scalar fallback. The canonical NF4 group-64 source is included byte-for-byte to satisfy its original identity guard.

```bash
pip install -r requirements.txt
gcc -O3 -Wall -Wextra -Werror -fPIC -shared -ffp-contract=off -o decode.so decode.c
python -B -m unittest -v tests
```

The earlier S2 experiment observed 1.47–1.98× speedup over S1 for selected isolated large matrix geometries, not a general training-speed result. Tiny paired forward/backward updates matched S1; not CUDA, bitsandbytes double quantization, or a full-size production trainer. Do not install the fixture-only path on a working model automatically.

Source: Workbench Night TrainS2. The standard NF4 codebook originates in QLoRA / bitsandbytes; retain its attribution. No license grant is added here.

# Hardware and problem reports · Оборудование и обращения

[Report a problem / Сообщить о проблеме](https://github.com/MoteGPT/MoteGPT-Architecture/issues/new?template=problem.yml) · [Private email / Личная почта](mailto:MoteGPT.ai@gmail.com)

## Setup

Use Python 3.11 x64 and a fresh environment for each backend. Choose **one** PyTorch 2.11.0 build from the [official wheel list](https://pytorch.org/get-started/previous-versions/). Check the driver, OS and GPU model against the vendor support matrix. CUDA, ROCm and XPU wheels are separate installations. The CPU path also works without a discrete GPU.

| Hardware | Foundation device | Scope |
| --- | --- | --- |
| Intel Core / Xeon, AMD Ryzen / EPYC | `cpu` | FP32. Requires a CPU and OS supported by the installed wheels. |
| NVIDIA CUDA | `cuda:0` | Start in FP32. FP16/BF16 depend on the card. `--fast` requires compatible NVIDIA BF16, Triton and attention kernels. |
| [AMD ROCm](https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html) · beta | `cuda:0` | Start in FP32 on a supported ROCm system. PyTorch exposes HIP devices through its CUDA API. |
| [Intel GPU](https://docs.pytorch.org/docs/stable/notes/get_start_xpu.html) · beta | `xpu:0` | Single-device FP32. No fused AdamW, CUDA Graphs, Triton fast path or DDP in this mode. |

For example, install **one** of these in the selected environment:

```shell
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
```

```shell
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/xpu
```

For NVIDIA or AMD use the matching CUDA or ROCm index from the official list above. Then:

```shell
python -m pip install -r foundation/requirements.txt
python -m foundation doctor
python -m foundation demo --device auto --steps 10 --out runs/device-check
python -m foundation chat --device auto --bundle runs/device-check/bundle
```

For NVIDIA set `CUBLAS_WORKSPACE_CONFIG=:4096:8` before starting the demo. Use a fresh output directory. Ten steps check execution; the model may immediately emit EOS.

`doctor` runs one small Native FP32 forward, backward and AdamW update per visible device. `fp32_update_ok` covers only that update. It cannot certify memory for larger models, exact restart, fast kernels or answer quality. `unavailable` can mean a missing driver or the wrong wheel. If `torch_error` appears, check the active interpreter and wheel installation.

`auto` tries visible CUDA/ROCm devices, then XPU, then CPU. It stops at the first successful check. `demo`, `train`, `export`, `verify`, `chat`, `serve`, `evaluate`, `diagnose` and `benchmark` use this by default. Training records the resolved device. Explicit device selection and resume never switch to CPU. Failures after selection stop the run. Mixed precision, `--fast`, `--fused`, `--vram-fraction` or `--cuda-graph` with `auto` target `cuda:0` directly. DDP requires explicit `cpu` or `cuda`. GPU-only diagnostics, cloud planning and archived modules have their own limits.

There is no NVIDIA model allowlist. Older architectures can lack kernels in current wheels; try a compatible official build or use `--device cpu`. For a failing card run `doctor`, then try an explicit device to see the local error. Local end-to-end checks covered Ryzen 5 7500F and RTX 5060. Intel XPU and AMD ROCm dispatch were tested with mocks; hardware validation is pending.

## Sending feedback

Use `/report` in interactive chat or `python -m foundation feedback` even without PyTorch. Open the form, describe expected and actual behavior and submit it on GitHub. Include the revision, OS, driver and reviewed `doctor` JSON if helpful. Nothing is uploaded automatically. GitHub issues are public. Remove credentials, private paths and conversations. Email sensitive reports or use email if you have no GitHub account.

## По-русски

Выберите одну сборку PyTorch для своей системы по таблице выше. Для Intel и Ryzen без видеокарты подходит `cpu`. Для NVIDIA и AMD ROCm используйте `cuda:0`, для Intel GPU — `xpu:0`. Для каждой сборки нужно отдельное окружение. Поддержка AMD и Intel GPU экспериментальная. Для старых NVIDIA в новых сборках могут отсутствовать ядра.

Запустите `python -m foundation doctor`. Статус `fp32_update_ok` означает, что прошёл один шаг обучения небольшой модели. При `unavailable` проверьте драйвер и сборку PyTorch. Автовыбор проверяет CUDA/ROCm, XPU и CPU по порядку. Явно выбранное устройство сохраняется даже при ошибке: для запуска на процессоре укажите `--device cpu`. При возобновлении обучения используется устройство из сохранённого рецепта.

Для жалобы введите `/report` в чате или `python -m foundation feedback` в терминале. Откройте ссылку и опишите проблему на русском или английском. Отправка вручную. Перед публикацией проверьте отчёт, уберите личные данные, пути и секреты. Без аккаунта GitHub или для приватного обращения пишите на MoteGPT.ai@gmail.com.

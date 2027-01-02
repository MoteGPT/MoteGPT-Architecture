<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/header.png">
  <img src="assets/mote.gif" width="100%" alt="MoteGPT Architecture — компактные языковые модели от обучения с нуля до чата.">
</picture>

<p align="center">
  <a href="README.md"><b>English</b></a>　·　
  <a href="#запуск-tiny">Быстрый старт</a>　·　
  <a href="docs/gpu.md">Замеры GPU</a>　·　
  <a href="docs/foundation-ru.md">Обучение</a>　·　
  <a href="docs/shared-depth.md">Исследование</a>　·　
  <a href="#лицензия">Лицензия</a>　·　
  <a href="https://github.com/MoteGPT/MoteGPT-Architecture/issues/new?template=problem.yml">Сообщить о проблеме</a>
</p>

**Обучите русско-английский трансформер с нуля, дообучите его на диалогах и подключите к приложению.** В MoteGPT есть [декодер Native](modules/MoteGPT-Native/model.py), байтовый токенизатор, [тренер](tools/cloud_train.py) и локальный API. Начните с [учебных диалогов](examples/foundation-mini.jsonl) или подготовьте свой корпус.

### Могут ли шесть блоков заменить двенадцать?

`pilot-loop` дважды проходит через одни и те же шесть блоков. В эксперименте на RTX 5060 при 12 вызовах блоков полный чекпоинт уменьшился **с 494 до 345 МБ**. Короткая модель без повторов оказалась быстрее, а на отдельной задаче поиска по ключу с большим числом шагов показала лучший результат. В сравнении оставили все три варианта.

[Разбор эксперимента](docs/shared-depth.md) · [Результаты запусков](docs/results) · [Пересчитать таблицы](tools/review_depth.py) · [Архитектура](docs/architecture.md)

| [Профиль](foundation/profiles.json) | Обычная модель | Общие веса | Вызовы блоков | Контекст |
| :--- | ---: | ---: | ---: | ---: |
| Tiny | 999 432 | 761 860 | 4 | 128 |
| Pilot | 41,2 млн | 28,8 млн | 12 | 1 024 |
| Core · [план](docs/cloud-compute.md) | 990,4 млн | 528,0 млн | 28 | 1 024 |

В таблице приведены конфигурации моделей. В репозитории есть исходники и примеры, веса создаются при обучении.

<details>
<summary><b>Как меняются ответы Tiny через 60, 120 и 240 шагов?</b></summary>

| Шаг SFT | `Hello!` | `Кто ты?` |
| ---: | :--- | :--- |
| 60 | Я MoteGPT. | Привет! Долго |
| 120 | Hi! How is your day going? | Я MoteGPT,, Мира! |
| 240 | Hi! How is your day going? | Я MoteGPT,, небольшая языковая модель. |

Это ответы из одного [запуска Tiny](foundation/demo.py) с жадным декодированием. Убраны только пробелы в конце строк. Даже двойную запятую поставила сама модель. Оба вопроса есть в обучающей выборке, поэтому пример показывает запоминание. В другом запуске ответы могут отличаться.

</details>

## Запуск Tiny

Понадобится **Python 3.11 x64** на Windows или Linux. Готовые веса и ключи API не нужны.

```shell
git clone https://github.com/MoteGPT/MoteGPT-Architecture.git
cd MoteGPT-Architecture
python -m venv .venv
```

Активируйте окружение через `.\.venv\Scripts\Activate.ps1` в PowerShell или `source .venv/bin/activate` в Bash. Установите [PyTorch 2.11.0 для своего оборудования](https://pytorch.org/get-started/previous-versions/), затем выполните `python -m pip install -r foundation/requirements.txt`.

| Оборудование | Устройство | Обучение |
| :--- | :--- | :--- |
| Автовыбор | `auto` | Проверяет шаг FP32 на CUDA/ROCm, Intel XPU, затем CPU |
| NVIDIA · CUDA | `cuda:0` | FP32; на совместимых картах FP16, BF16 или [ускорение Triton](docs/gpu.md) |
| Процессоры Intel и AMD Ryzen | `cpu` | Обучение и генерация в FP32 |
| AMD GPU · ROCm (бета) | `cuda:0` | Начните с FP32 и совместимой сборки ROCm |
| Intel GPU · XPU (бета) | `xpu:0` | FP32 на одной карте со сборкой XPU |

Для [демо на CUDA](docs/foundation-ru.md#сквозной-пример) задайте `CUBLAS_WORKSPACE_CONFIG=:4096:8`. Поддержка оборудования зависит от драйвера и сборки PyTorch. Подробнее о [настройке и ограничениях](docs/hardware.md).

```shell
python -m foundation doctor
python -m foundation demo --device auto --out runs/demo
python -m foundation chat --device auto --bundle runs/demo/bundle
```

**Что-то пошло не так?** Введите `/report` в чате, [отправьте публичную жалобу](https://github.com/MoteGPT/MoteGPT-Architecture/issues/new?template=problem.yml) или [напишите лично](mailto:MoteGPT.ai@gmail.com). Проверьте диагностику перед публикацией. Автоматической отправки нет.

Попробуйте **`Кто ты?`** или **`Hello!`**. Команда `/reset` очищает контекст на 128 токенов, `/exit` закрывает чат. Для повторного запуска демо выберите новый каталог.

<details>
<summary><b>Что происходит во время демо?</b></summary>

1. Байтовый BPE-токенизатор обучается только на тренировочной части данных.
2. Тренер сравнивает три непрерывных шага с одним шагом и двумя после перезапуска.
3. Tiny проходит 240 шагов дообучения. В ошибке учитываются только ответы ассистента и токены конца ответа.
4. Новый процесс загружает экспортированные веса и сравнивает генерацию с кешем и полным пересчётом.

В `runs/demo/demo.json` проверьте `resume_equal`, `verification.weights_equal` и `cached_text_equal`. В отчёте есть пять финальных ответов. Чтобы получить более ранние ответы, сохраните копию `runs/demo/tune/latest.pt` на нужном шаге и экспортируйте её с `--data runs/demo/masked`.

</details>

### Что попробовать дальше

| Задача | С чего начать |
| :--- | :--- |
| Обучить модель на своих диалогах | [Подготовка корпуса, продолжение обучения и SFT](docs/foundation-ru.md) |
| Ускорить обучение | [BF16, Triton и замеры памяти](docs/gpu.md) · [Рецепты Pilot](docs/pilot-recipes-ru.md) · [Расчёт памяти](docs/cloud-compute.md) |
| Подключить локальное приложение | [Чат и потоковая выдача через HTTP](docs/foundation-ru.md#локальные-варианты) |
| Разобраться в коде | [Токенизация](foundation/codec.py) · [Сохранение](foundation/training.py) · [Генерация](foundation/runtime.py) |

## Эксперименты

В основе Foundation лежит **[декодер Native](modules/MoteGPT-Native)** с групповым вниманием, вращательным кодированием позиций и общими весами входа и выхода. В [разборе архитектуры](docs/architecture.md) показан прямой проход. Для [LoRA](modules/MoteGPT-Native/docs/LoRA.md) и [QLoRA](modules/MoteGPT-Native/docs/QLoRA.md) есть отдельные эксперименты.

Остальные семь модулей можно проверять независимо. Вот три результата, где гипотезы не оправдались:

- **[MoteMemory](modules/MoteMemory)** — на байтовом тексте обычная n-граммная модель обошла хеш-память по суффиксам.
- **[MoteReason](modules/MoteReason)** — блоки с общими весами работали при известной глубине графа. По одной уверенности модели надёжно выбрать момент остановки не удалось.
- **[MoteFrontier](modules/MoteFrontier)** — во втором раунде ни один из восьми кандидатов на синтетических задачах не прошёл проверку качества.

| Модуль | Что изучить |
| :--- | :--- |
| [MoteTrain](modules/MoteTrain) | Блочное умножение на замороженную NF4-матрицу и градиент по входу на CPU |
| [MoteDirect](modules/MoteDirect) | Упакованные INT4/NF4-проекции для генерации по одному токену на CPU |
| [PEFT Research](modules/MoteGPT-PEFT-Research) | Повторное использование префикса и ограничения на изменения адаптера |
| [MoteEval](modules/MoteEval) | Строгий разбор ответов и попарное сравнение на русскоязычных задачах |

<details>
<summary><b>Проверить все восемь модулей на Windows</b></summary>

Установите Python 3.11 или 3.12 x64 и дважды нажмите `MoteGPT.cmd`. Лаунчер сверит [контрольные суммы](MODULES.json), создаст `.mote\venv` и скачает CPU-зависимости закреплённых версий. Для компиляции нужен GCC из 64-битного MinGW-w64 в `PATH`. При пропуске проверок C-ядер появится отметка **PARTIAL**.

```powershell
.\MoteGPT.cmd doctor
.\MoteGPT.cmd live --module MoteTrain
.\MoteGPT.cmd check --plain --strict
```

Проверить только хеши файлов можно командой `python tools/verify_modules.py`. В [контрольном запуске на Windows](docs/source-hardening.md) прошли 17 групп проверок, включая три C-ядра. Замеры ядер относятся только к отдельным операциям. Подробности: [лаунчер](docs/launcher.md), [происхождение исходников](docs/source-inventory.md), [правила проверки](docs/validation.md).

</details>

---

[![Проверки CPU](https://github.com/MoteGPT/MoteGPT-Architecture/actions/workflows/cpu.yml/badge.svg?branch=main)](https://github.com/MoteGPT/MoteGPT-Architecture/actions/workflows/cpu.yml)　 [Вклад в проект](CONTRIBUTING.md) · [Безопасность](SECURITY.md) · [История проекта](docs/project-history.md)

## Лицензия

**Некоммерческое использование вне бизнеса бесплатно.** Можно изучать, запускать, изменять и распространять код. При публикации сохраните авторство, опишите изменения и приложите ту же [лицензию MoteGPT 1.0](LICENSE). [Перевод на русский](docs/license-ru.md).

**Компаниям и коммерческим проектам нужно предварительное письменное разрешение**, в том числе для внутренних экспериментов. Напишите на [MoteGPT.ai@gmail.com](mailto:MoteGPT.ai@gmail.com?subject=MoteGPT%20license%20request), укажите имя или организацию, нужные компоненты и цель использования. До начала работы дождитесь письменного согласия.

Лицензия распространяется на код. На самостоятельно полученные веса и ответы моделей дополнительных ограничений нет. Условия сторонних правообладателей сохраняются.

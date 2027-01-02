# MoteGPT Foundation · локальная работа и подготовка к облаку

Foundation связывает собственный Native-декодер, токенизатор, тренер, диалог и MoteEval. Веса Pilot созданы с нуля. Снимки в `modules/` остаются неизменными. Готовность программной части и качество конкретного чекпоинта оцениваются отдельно.

## Запуск

Выполняйте команды из корня `MoteGPT-Architecture`. Проект рассчитан на Python 3.11 x64 и PyTorch 2.11.0. Для RTX 5060 использовалась сборка `2.11.0+cu128`. Выберите окружение с подходящими драйвером и сборкой PyTorch. В чистом окружении с установленным PyTorch поставьте остальные зависимости командой `python -m pip install -r foundation/requirements.txt`. На Linux вместо `.\Foundation.cmd` используйте `python -m foundation`. В Windows переменная `MOTE_PYTHON` позволяет указать абсолютный путь к нужному python.exe.

Проверьте [поддержку оборудования](hardware.md) командой `python -m foundation doctor`. В режиме `auto` проверяются CUDA/ROCm, Intel XPU и CPU. При явном выборе `cuda:0` автоматического перехода на CPU нет. Для `demo` и `chat` можно явно указать `--device cpu` и убрать `--cuda-graph`. Исторический `MoteGPT.cmd` запускает отдельные проверки исходников.

### Ускоренное обучение

На NVIDIA с аппаратным BF16 доступны `--fast` и `--fused`. Первый включает ядра Triton для нормализации Q/K, RoPE и кросс-энтропии, групповое внимание через Flash или cuDNN и проекцию только целевых позиций при SFT. Второй включает объединённый AdamW. Для Linux используйте совместимую с PyTorch версию Triton. На Windows тестировался сторонний порт `python -m pip install triton-windows==3.8.0.post28`.

```powershell
python tools/benchmark_gpu.py --steps 60
.\Foundation.cmd prepare --profile tiny --input examples/foundation-mini.jsonl --out datasets/base
.\Foundation.cmd train --data datasets/base --out runs/fast --device cuda:0 --precision bf16 --fast --fused --batch 2 --steps 20 --every 10
.\Foundation.cmd resume --data datasets/base --out runs/fast --steps 30
```

На RTX 5060 в [синтетическом тесте Pilot](gpu.md) после прогрева скорость выросла на 45% для плотных целей и на 57% для маски. С учётом всех расходов короткий запуск с маской оказался медленнее. Сравните оба режима на своей задаче. Округление BF16 меняет траекторию обучения. Восстановление требует исходной версии тренера и ядер. Для перехода со старого запуска экспортируйте веса в его окружении и начните новую фазу с `--init`.

Без `--fast` работает обычный режим PyTorch. Для AMD нужна сборка ROCm с `--device cuda:0`, для CPU укажите `--device cpu --precision fp32` без `--fused`. Проверка ROCm на реальной карте ещё требуется.

### Сквозной пример

```powershell
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
.\Foundation.cmd demo --out runs/demo --device cuda:0
.\Foundation.cmd chat --bundle runs/demo/bundle --device cuda:0 --cuda-graph
```

Команда создаёт токенизатор, небольшие выборки RU/EN, два варианта короткого обучения и отдельный этап SFT. Она сравнивает непрерывный запуск с остановкой и возобновлением, затем через новый процесс сверяет экспорт и кеш. Итог сохраняется в `demo.json`. Пять примеров в этом отчёте взяты из обучения. Это проверка запоминания. Для повторного запуска укажите новое имя каталога.

### Локальные варианты

На Windows с CUDA запустите `FoundationChat.cmd` после сборки `runs/demo`. Команды `/reset` и `/exit` очищают историю и закрывают чат. Ctrl+C во время генерации отменяет ответ. При переполнении контекста уменьшите `--limit` или сбросьте историю. Вторая команда ниже запускает API и занимает терминал до Ctrl+C. Для собственной модели замените путь к пакету.

```powershell
.\Foundation.cmd chat --bundle runs/demo/bundle --device cuda:0 --cuda-graph --limit 64
.\Foundation.cmd serve --bundle runs/demo/bundle --device cuda:0 --cuda-graph --port 8091
```

API доступен только на 127.0.0.1. Клиент получает имя модели через `GET /v1/models` и отправляет JSON в `POST /v1/chat/completions`. Поддерживаются `temperature=0`, `max_tokens` и поток SSE через `stream=true`. Каждое обращение передаёт всю историю. Системное сообщение объединяется с первым вопросом через пустую строку. Сервер последовательно обслуживает запросы, отклоняет чужой Host, запросы из браузера с Origin и неподдерживаемые параметры. Сервер не предназначен для открытой сети.

```powershell
$base = 'http://127.0.0.1:8091/v1'
$name = (Invoke-RestMethod "$base/models").data[0].id
$msg = @{role='user'; content='Привет!'}
$body = @{model=$name; messages=@($msg); temperature=0; max_tokens=48} | ConvertTo-Json -Depth 4
Invoke-RestMethod "$base/chat/completions" -Method Post -Body ([Text.Encoding]::UTF8.GetBytes($body)) -ContentType 'application/json'
```

## От текста к весам

В каждом JSONL должна быть одна строка на документ или беседу. Поля `id`, `group`, `source`, `license`, `lang`, `split` обязательны. Связанные примеры используют общий group. Поддерживаются ru и en, разделы train, validation и exclude. Нужен один из вариантов содержимого — text либо messages с чередующимися user и assistant. Формат показан в [примере](../examples/foundation-mini.jsonl).

Сначала выделяются исключённые и проверочные группы, затем удаляются точные и часть близких повторов, строки с подозрительными идентификаторами и испорченным текстом. Эвристики не исключают все пересказы, персональные данные и ошибки. Права на источники проверяются отдельно. Подготовка пилота ограничена 100 тысячами строк и 256 МиБ на исходный файл. Масштабная потоковая обработка миллиардов токенов потребует разбиения корпуса.

BPE обучается только на train. Пять служебных ID зарезервированы вне обычного байтового алфавита. Текст пользователя не создаёт управляющих токенов. Формат одной пары — BOS, USER, вопрос, EOS, ASSISTANT, ответ, EOS. SFT учитывает только ответы и завершающие их EOS. Позиции со значением -100 исключены из ошибки. Сдвиг целей выполняется ровно один раз в загрузчике пакета.

```powershell
.\Foundation.cmd prepare --profile pilot --input datasets/local.jsonl --out datasets/pilot
.\Foundation.cmd train --data datasets/pilot --out runs/model --device cuda:0 --precision bf16 --fused --batch 4 --steps 600 --every 150 --horizon 600 --warmup 30 --lr 0.0009 --seed 41 --vram-fraction 0.70
.\Foundation.cmd export --checkpoint runs/model/latest.best.pt --data datasets/pilot --out runs/model/bundle --device cuda:0
.\Foundation.cmd verify --checkpoint runs/model/latest.best.pt --data datasets/pilot --bundle runs/model/bundle --device cuda:0
```

Параметры выше воспроизводят размер пилота. Число шагов подбирайте под размер своего корпуса. В `manifest.json` указаны число полных окон, объём целей и отброшенный хвост. За одно обновление берётся `batch × accum × world_size` окон. При переходе через границу эпохи последние строки дополняются началом следующей перестановки. Повторные предъявления учитываются отдельно от объёма уникальных данных. Версии tiny, pilot и core заданы в [profiles.json](../foundation/profiles.json). У tiny ёмкость словаря 4096, а фактическое число активных ID зависит от корпуса. У pilot и core требуется полный словарь 32000.

### Профили с общими весами

При возобновлении обучения проверяется хеш кода тренера. Для точного продолжения используйте исходную ревизию. Чтобы начать новый этап, экспортируйте веса на той ревизии и загрузите их в модель с тем же профилем.

В `tiny-loop`, `pilot-loop` и `core-loop` число физических блоков уменьшено вдвое. Модель проходит через весь стек два раза, сохраняя для каждого вызова отдельный KV-кеш. Выберите профиль на этапе `prepare` и сохраняйте его при SFT. Обычная и повторная архитектуры требуют разных чекпоинтов.

```powershell
.\Foundation.cmd prepare --profile tiny-loop --input examples/foundation-mini.jsonl --out datasets/tiny-loop
.\Foundation.cmd train --data datasets/tiny-loop --out runs/loop --device cuda:0 --precision bf16 --fast --fused --checkpointing --steps 3 --every 1 --batch 2
.\Foundation.cmd export --device cuda:0 --checkpoint runs/loop/latest.pt --data datasets/tiny-loop --out runs/loop/bundle
.\Foundation.cmd check-graph --device cuda:0 --bundle runs/loop/bundle --out runs/loop/graph.json --steps 8
```

В [сравнении на RTX 5060](shared-depth.md) при той же глубине вычислений чекпоинт Pilot уменьшился на 30,1%, пик памяти при плотных целях — на 9,3%. В отдельном тесте поиска значений по ключу на меньшей модели при 800 шагах обучения лучше сработал короткий вариант без повторов. Для пересчёта таблиц выполните `python tools/review_depth.py`.

### Диалоговое обучение

```powershell
.\Foundation.cmd prepare --profile pilot --input datasets/dialogues.jsonl --sft-from datasets/pilot --out datasets/assistant
$env:PYTORCH_ALLOC_CONF = 'garbage_collection_threshold:0.80,roundup_power2_divisions:8'
.\Foundation.cmd train --data datasets/assistant --out runs/assistant --init runs/model/bundle --device cuda:0 --precision bf16 --fused --batch 8 --steps 2960 --every 740 --horizon 2960 --warmup 100 --lr 0.00015 --seed 42 --vram-fraction 0.70
```

Вторая фаза начинает новый AdamW с проверенных весов. На всех устройствах градиент нормируется по сумме размеченных токенов в общем обновлении. Пустой хвост батча обрезается. `processed_positions` обозначает номинальный объём окон вместе с дополнением. Для скорости SFT используйте `processed_target_tokens`, для полного времени — `invocation_seconds` и журналы отдельных запусков. При возобновлении итоговый счётчик накопительный, а скорость одного вызова относится только к пройденному в нём отрезку.

## Остановка и восстановление

`latest.pt` содержит параметры, оптимизатор, состояние масштабирования, шаг и число размеченных токенов. `latest.previous.pt` сохраняет предыдущую полную версию. `latest.best.pt` хранит лучшую по валидационной ошибке модель без оптимизатора. Для inference используется `bundle/model.safetensors`. Возобновляйте только доверенные локальные чекпоинты.

```powershell
New-Item -ItemType File -Path runs/assistant/latest.pt.STOP
# Дождитесь записи status=stopped в result.json.
Remove-Item -LiteralPath runs/assistant/latest.pt.STOP
.\Foundation.cmd resume --data datasets/assistant --out runs/assistant --init runs/model/bundle --steps 2960 --vram-fraction 0.70
```

Указывайте целевой суммарный шаг. При фиксированном горизонте планировщика шаги ограничены этим горизонтом. Устройство, код тренера, версии библиотек, данные и параметры сверяются с рецептом. Ограничение аллокатора памяти задаётся при каждом запуске. Для переноса предыдущего целого сохранения в новый каталог после повреждения последнего используйте следующие команды.

```powershell
.\Foundation.cmd recover --data datasets/assistant --run runs/assistant --out runs/restored --init runs/model/bundle
.\Foundation.cmd resume --data datasets/assistant --out runs/restored --init runs/model/bundle --steps 2960 --vram-fraction 0.70
```

Восстановление сохраняет исходный каталог. Полная проверка состояния оптимизатора происходит при resume. В новой директории отсчёт лучшего сохранения начинается заново. Контрольные суммы помогают обнаружить подмену частей набора и случайное повреждение, но не подтверждают происхождение чужого пакета.

## Сравнение

```powershell
.\Foundation.cmd check-graph --bundle runs/model/bundle --device cuda:0 --out runs/graph.json
.\Foundation.cmd accept --bundle runs/model/bundle --device cuda:0 --out runs/accept.json
.\Foundation.cmd benchmark --bundle runs/model/bundle --data datasets/pilot --device cuda:0 --out runs/bench.json
.\Foundation.cmd diagnose --bundle runs/model/bundle --data datasets/pilot --masked datasets/assistant --device cuda:0 --cuda-graph --out runs/diagnostic.json
.\Foundation.cmd evaluate --bundle runs/model/bundle --suite private/suite.json --requests private/requests.jsonl --device cuda:0 --cuda-graph --out runs/eval-base
.\Foundation.cmd compare --suite private/suite.json --base runs/eval-base --tuned runs/eval-tuned --out runs/comparison.json
```

Для второго запуска evaluate используйте другой bundle и каталог eval-tuned. Протокол обоих запусков должен совпадать. Приватные ключи ответов остаются в оценщике. Локальный MoteEval-RU и синтетические задания не дают балл официальной MERA.

## Подготовка к CloudRift и Templar

```powershell
.\Foundation.cmd plan --profile core --global-batch 32 --provider templar --gpu H100 --gpus 1
.\Foundation.cmd plan --profile core --global-batch 32 --provider cloudrift --gpu A100-80GB --gpus 2
.\Foundation.cmd plan --profile pilot --global-batch 4 --probe cuda
.\Foundation.cmd budget --run runs/model --hours 1 --reserve 20
```

Первые две команды используют таблицу оценок. На выданном узле повторите план с `--probe cuda` или `--probe rocm`. Рекомендованная команда на два шага служит для проверки памяти и возобновления. Для нескольких карт нужен один Linux-узел с общей файловой системой, torchrun и флагом --ddp. Память карт в этом режиме не суммируется. Прогноз budget относится к последнему запуску на таком же оборудовании с теми же данными. Указание --node-hourly добавляет расчёт цены всего узла. Эти команды не арендуют ресурсы.

Локальные пакеты с весами и исходные диалоги не следует распространять без сверки происхождения и прав. Внешние сервисы модели не требуются.
## Сборка для GPU-сервера

Команда ниже создаёт локальный ZIP с явным перечнем зависимостей Native и MoteEval, примерами, контрольными суммами файлов и командами запуска. Копии реальных весов, результатов экспериментов, закрытых заданий и исходных диалогов в архиве нет. Никаких запросов к облаку при упаковке не происходит.

```powershell
python tools/pack_foundation.py --out runs/Foundation-GPU.zip
```

В распакованном каталоге сначала установите совместимую сборку PyTorch и зависимости, затем запустите `python -m foundation demo --device cuda:0 --out runs/gpu-demo`. Для новой подготовки корпуса сохраняется список хешей групп и первых реплик из отложенных данных. Для старого набора без такого списка укажите `--parent-input` при подготовке SFT. Этот аргумент ссылается на исходный JSONL предобучения. Тренер проверяет версию кода перед продолжением. Для старых запусков от 30–31 декабря соответствующая версия тренера сохранена отдельно в `runs/foundation/original-recipe-61dde3b3.zip`.

## Локальный эксперимент на перенос

В текущей рабочей копии используется пять пакетов Pilot. Перед проверкой программа требует завершённый проход по данным, последний шаг и совпадение контрольных сумм. Нужны закрытая выборка и файлы подготовки данных. Команда выполняется из полной рабочей папки с результатами, самодостаточного ZIP для её запуска недостаточно. Путь вывода должен быть новым.

```powershell
$m = "private/eval"  # Локальный каталог с suite.json и requests.jsonl
python -B -X utf8 -m foundation.trial --device cuda:0 --suite "$m/suite.json" --requests "$m/requests.jsonl" --out runs/foundation/cuda/recheck
```

Набор из 160 пар использует другие формулировки и значения. Для каждой пары измеряются точный свободный ответ, точность обеих версий и предпочтение правильного ответа перед альтернативой по среднему логарифму вероятности. Если направление изменения вероятности правильное, модель всё ещё может ошибаться при самостоятельной генерации. Дополнительный контроль требует четырёх правильных ответов при двух порядках фактов и двух разных вопросах. Это ограниченные задачи на чтение коротких записей. Сравнение MoteEval-RU хранится отдельно. Формат, число верных по содержанию и строгий балл считаются раздельно.

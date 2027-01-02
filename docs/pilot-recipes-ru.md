# MoteGPT Native · рецепты пяти запусков на RTX 5060

Все кандидаты используют конфигурацию pilot с окном 1024 и полным обучением параметров. В этом эксперименте у всех SFT-веток общий предок на шаге 600. Они не продолжают обучение друг друга. В ходе работы оптимизатор сбрасывался только при переходе между фазами. Точность BF16, оптимизатор AdamW c fused, накопление 1, детерминированная перестановка строк. Первый проход короткий относительно числа параметров. Использовать эту серию для оценки качества модели на 1B преждевременно.

| Запуск | Данные | Batch | Шаги | LR | Warmup | Интервал сохранения | Seed |
|---|---|---:|---:|---:|---:|---:|---:|
| pilot-1 | data-pilot | 4 | 600 | 0,0009 | 30 | 150 | 41 |
| pilot-sft | sft-pilot | 8 | 2960 | 0,00015 | 100 | 740 | 42 |
| pilot-dialogue | sft-dialogue | 8 | 4432 | 0,00022 | 120 | 1108 | 42 |
| pilot-pairs | sft-pairs | 16 | 4143 | 0,00028 | 160 | 690 | 318 |
| pilot-transfer | sft-transfer | 16 | 5171 | 0,00027 | 180 | 900 | 318 |

У каждой ветки свой состав данных. Разницу между ними нельзя приписать одной технологии. Отдельно проверялись сохранённые ответы, чувствительность к подстановке факта и удержание исходных навыков.

## Повторная сборка данных

Для повторения нужен старый каталог MoteGPT с точными исходниками датасетов. Экспортированные веса и ответы в закрытые задачи туда не добавляются. При отсутствии каталога запуск примера demo остаётся доступен из исходников.

```powershell
$old = "private/MoteGPT"  # Укажите путь к локальному архиву
$r = "runs/rebuild"
.\Foundation.cmd import-local --root $old --out "$r/source"
.\Foundation.cmd prepare --profile pilot --input "$r/source/local.jsonl" --out "$r/data-pilot"
.\Foundation.cmd prepare --profile pilot --input "$r/source/local.jsonl" --sft-from "$r/data-pilot" --out "$r/sft-pilot"
.\Foundation.cmd import-dialogue --root $old --source "$r/source/local.jsonl" --data "$r/data-pilot" --out "$r/source-dialogue"
.\Foundation.cmd prepare --profile pilot --input "$r/source-dialogue/chat.jsonl" --sft-from "$r/data-pilot" --out "$r/sft-dialogue"
.\Foundation.cmd grounding-data --source "$r/source/local.jsonl" --dialogue "$r/source-dialogue/chat.jsonl" --data "$r/data-pilot" --out "$r/source-pairs" --pairs 22000
.\Foundation.cmd prepare --profile pilot --input "$r/source-pairs/mix.jsonl" --sft-from "$r/data-pilot" --out "$r/sft-pairs"
.\Foundation.cmd transfer-data --source "$r/source/local.jsonl" --dialogue "$r/source-dialogue/chat.jsonl" --data "$r/data-pilot" --out "$r/source-transfer" --count 58000
.\Foundation.cmd prepare --profile pilot --input "$r/source-transfer/mix.jsonl" --sft-from "$r/data-pilot" --out "$r/sft-transfer"
```

Контрольный файл source-transfer/unseen.jsonl хранится отдельно. При повторном обучении не передавайте в prepare контрольные пары, ответы или задания MoteEval. В первой версии метаданных исходные и синтетические беседы попадали в общий счётчик conversation_train. В новых сборках архивные реплики выделены отдельно. Для фактически отобранного объёма используйте train.rows и train.targets в манифесте после фильтров.

## Порядок запуска

Сначала обучите базу и экспортируйте её лучший шаг. Пример следующей команды предполагает, что подкаталог pilot-1/bundle уже создан внутри нового запуска. Число шагов при пересборке вычисляйте по новому манифесту, поскольку обновлённый фильтр защищает также от пересечений с отложенной выборкой предыдущей фазы.

```powershell
$env:PYTORCH_ALLOC_CONF = 'garbage_collection_threshold:0.80,roundup_power2_divisions:8'
$windows = (Get-Content "$r/sft-transfer/manifest.json" -Raw | ConvertFrom-Json).splits.train.windows
$steps = [int][Math]::Ceiling($windows / 16)
.\Foundation.cmd train --data "$r/sft-transfer" --out "$r/pilot-transfer" --init "$r/pilot-1/bundle" --steps $steps --batch 16 --device cuda:0 --precision bf16 --fused --lr 0.00027 --every 900 --warmup 180 --horizon $steps --seed 318 --vram-fraction 0.65
.\Foundation.cmd export --checkpoint "$r/pilot-transfer/latest.pt" --data "$r/sft-transfer" --out "$r/pilot-transfer/bundle" --device cuda:0
.\Foundation.cmd pairs --bundle "$r/pilot-transfer/bundle" --pairs "$r/source-transfer/unseen.jsonl" --out "$r/transfer-pairs.json" --device cuda:0
```

Инструкция по проверке полного сравнения приведена в [руководстве](foundation-ru.md). Для пересборки локального отчёта после завершённого опыта используйте `python tools/report_transfer.py`. Новые исходники не должны записываться поверх существующих чекпоинтов. После изменения хеша тренера используйте архив соответствующей версии, чтобы продолжить прежнюю фазу с оптимизатором. Экспортированные пакеты работают с текущим интерфейсом.

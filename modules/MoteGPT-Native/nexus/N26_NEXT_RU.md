# MoteGPT Next N26: две независимо включаемые технологии
N26 — source-only кандидат из точного запечатанного N25 StripeCE и TempoTrace
T2. Это не обученная новая модель, не результат реального обучения на RTX
5060. N24, standalone T1.1/T2 и N25 остаются отдельными неизменёнными
артефактами. В исходных N25 файлах изменена только точка запуска генерации
`nexus/chat.py`, по умолчанию Tempo выключен. Старый N25 train, StripeCE,
preflight, doctor, контракт checkpoint и 270 исходных стабильных файлов
не изменены.

## Как выбирать режим
1. Обычный N25 dense / StripeCE: прежний `nexus.train`; без opt-in точная
   историческая dense ветвь; Stripe opt-in по документу `N25_NEXT_RU.md`.
2. Нужен долговременный multiscale след TempoTrace: **отдельный**
   `nexus.tempo_train`. Только четыре side-матрицы, замороженные backbone,
   исходная голова и все A/B. Никакого совместного StripeCE VJP, никаких
   N24 aux/teacher/anchor или совместного обучения LoRA/QLoRA. Параметр
   `--train-backend` тут не поддерживается. Используется обычный точный
   chunked mixture NLL и полный block VJP только Tempo. Сохранение в
   `nexus/tempo_runs`, не в обычном `nexus/runs`.
3. Исторический N24/N25 dense trained anchor принимается по независимо
   указанному SHA файла, исходной цепочке и профилю. N25 Stripe-trained
   anchor **только как замороженные уже обученные веса** и только с
   дополнительным явным `--allow-stripe-frozen-anchor`, проверенным
   точным N25 Stripe receipt и реальными исходными весами. Не включается
   ни один Stripe шаг: историческое происхождение записывается отдельно
   в Tempo binding и anchor. Неподдерживаемые статический rank, W8,
   derived или merged исходники отклоняются. QA не превращаются в real.
4. Чат для фактически обученного side: отдельный `nexus.tempo_chat`.
   Точная публичная модельная генерация с аргументом tempo_side;
   обычный `nexus.chat` без этого аргумента остался прежним.

## Безопасная проверка исходников
Сам архив и оба манифеста сверить по независимым SHA из N26 receipt,
затем проверить отдельный пустой sibling через прежний pinned
`release_stage.py` / `nexus.doctor --source-only` по правилам N24/N25.
Расширение не потребовало меня́ть исходный stager. Перед каждым новым
Tempo-запуском нужны **оба** SHA из нового проверенного N26 receipt:

```powershell
.\.win\Scripts\python.exe -B -m nexus.tempo_train --release-manifest-sha N26_RELEASE_SHA --patch-manifest-sha N26_PATCH_SHA --verify-source
.\.win\Scripts\python.exe -B -m nexus.tempo_train --help
.\.win\Scripts\python.exe -B -m nexus.tempo_chat --help
```

Команда проверки читает полное установленное N26 inventory, 343 старых
N25 неизменённых file pin, проверяет новый seam и старые Stripe dependencies.
Никаких исходных весов, train-set или обучения для неё не требуется.
Проверенные хеши реализации и N26 манифестов связывают новый side run.
Standalone T2 checkpoint не является N26 exact-resume: понадобился бы
отдельный проверенный перенос state с новой привязкой. Реальных
пользовательских side-run пока нет. Исторический N24/N25 обычный checkpoint
не требует нового Tempo профиля и продолжает работать по своим правилам.

После верификации реальных оригинальных весов, корпуса и trained anchor,
отдельного реального smoke (не QA), например:
```powershell
.\.win\Scripts\python.exe -B -m nexus.tempo_train --release-manifest-sha N26_RELEASE_SHA --patch-manifest-sha N26_PATCH_SHA --adapter VERIFIED_N24_RUN --adapter-sha VERIFIED_ADAPTER_SHA --run tempo-first --device cpu --context 2048 --rank 32 --block 64 --query-chunk 16 --max-steps 4 --deadline ISO_TIMESTAMP_WITH_TIMEZONE
```
Resume с теми же хешами/параметрами и `--resume-sha LAST_COMMITTED_SHA`;
`--max-steps` абсолютное число. STOP в `nexus/tempo_runs/tempo-first/STOP`.
Чат:
```powershell
.\.win\Scripts\python.exe -B -m nexus.tempo_chat --release-manifest-sha N26_RELEASE_SHA --patch-manifest-sha N26_PATCH_SHA --adapter VERIFIED_N24_RUN --adapter-sha VERIFIED_ADAPTER_SHA --run tempo-first --side-sha VERIFIED_T2_SHA --rank 32 --block 64 --device cpu --prompt "Какой цвет?" --context "Кружка янтарная."
```
Если использован Stripe-trained frozen anchor, та же исходная SHA и
явный флаг должны использоваться и в train/resume/chat. Ни один новый
путь не выбирается по умолчанию, не продвигает модель в stable и не
перезаписывает пользовательский проект. Реальная качественная оценка,
скорость, CUDA и потребление всей RAM/VRAM не подтверждены.

"""Write a local Russian report from the saved GPU trial. Does not launch inference."""
from pathlib import Path
import json
import argparse

NAMES={"pilot-1":"База","pilot-sft":"Инструкции","pilot-dialogue":"Диалог","pilot-pairs":"Пары","pilot-transfer":"Transfer"}
FAMILIES={"museum":"Инвентарный номер","shift":"Итог смены","shelf":"Два стеллажа","phrase":"Надпись",
          "catalog":"Два артикула","correction":"Исправление","abstract":"Диалог с историей","letters":"Буквы и цифры"}
LABELS={
    "pair_exact_both_min":"Две точные генерации в паре",
    "positive_paired_margin_min":"Положительная разница оценок в паре",
    "assistant_nll_max":"NLL ответов на прежней выборке",
    "english_dense_nll_max":"NLL на английском",
    "repetition_max":"Ответы с повтором фразы",
    "no_empty":"Пустых ответов нет",
    "novel_short_exact_min":"Точные короткие ответы",
}


def read(path):
    return json.loads(path.read_text("utf8"))


def num(x):
    if isinstance(x,bool):
        return "да" if x else "нет"
    if isinstance(x,float):
        return f"{x:.4f}".replace(".",",")
    return f"{x:,}".replace(","," ")


def cell(text,width=120):
    text = " ".join(text.split())
    if not text:
        return "∅"
    if len(text)>width:
        text = text[:width-1]+"…"
    return text.replace("|","&#124;").replace("<","&lt;").replace(">","&gt;").replace(chr(96),"'").replace("*","\\*")


def generate(root,trial):
    r=read(trial/"results.json")
    models=r["models"]
    verdict=r["verdict"]
    training=read(root/"pilot-transfer/result.json")
    data=read(root/"sft-transfer/manifest.json")["splits"]["train"]
    new=models["pilot-transfer"]
    tps=training["processed_target_tokens"]/training["invocation_seconds"]
    graph=r["graph"]
    gpu=training["cuda_allocator"][0]
    lines=[]
    add=lines.append
    add("# MoteGPT Foundation · Transfer и четыре контрольные версии\n")
    add(f"Все пять вариантов используют Native с 41 156 632 параметрами, словарём 32 000 и окном 1 024. Вычисления выполнены на {r['gpu']}. Все SFT-ветки обучались отдельно от одного базового чекпоинта. Результаты относятся к локальному пилоту.\n")
    add("**Отбор по заранее записанным порогам " + ("пройден." if verdict["passed"] else "не пройден.") + "** "
        +f"Выполнено {len(verdict['criteria'])-len(verdict['failed'])} из {len(verdict['criteria'])} условий. Автоматического назначения релизной версии нет.\n")
    add("## Новые вопросы и замена фактов\n")
    add("В каждой из 160 пар изменяется факт при одинаковом вопросе. Первые две колонки измеряют свободную генерацию. В колонке выбора показано, сколько раз модель в обеих версиях предпочла правильную строку альтернативной, когда оценивались два известных ответа. В последнем контроле порядок двух записей и цель вопроса изменялись независимо. Балл за группу даётся только за четыре верных ответа. Все пробы синтетические и короткие.\n")
    add("| Модель | Точно / 320 | Обе версии / 160 | Выбор обеих / 160 | Перестановки / 128 | Все четыре / 32 |")
    add("|---|---:|---:|---:|---:|---:|")
    for k,name in NAMES.items():
        s=models[k]["paired"]
        add(f"| {name} | {s['exact_answers']} | {s['both_exact']} | {s['ranked_correctly_both_ways']} | {models[k]['order']['answers']} | {models[k]['order']['all_four']} |")
    add("\nИзменение свободного ответа само по себе не доказывает понимание. В двух типах вопросов порядок фактов частично предсказуем. Контроль с перестановками нужен для отделения выбора записи от позиционной подсказки.\n")
    add("| Тип вопроса | База / 40 | Пары / 40 | Transfer / 40 |")
    add("|---|---:|---:|---:|")
    subsets=[read(trial/k/"pairs.json")["by_family"] for k in ("pilot-1","pilot-pairs","pilot-transfer")]
    for f,label in FAMILIES.items():
        add("| "+label+" | "+" | ".join(str(s[f]["exact_answers"]) for s in subsets)+" |")
    add("\n### Первые пары из контрольной выборки\n")
    add("| Пример | Цель A | Ответ A | Цель Б | Ответ Б |")
    add("|---|---|---|---|---|")
    questions=[json.loads(line) for line in (root/"source-transfer/unseen.jsonl").read_text("utf8").splitlines()]
    examples=read(trial/"pilot-transfer/pairs.json")["details"]
    for q, row in zip(questions[:8],examples):
        x,y = q["items"]
        add(f"| {FAMILIES[q['family']]} | {cell(x[1])} | {cell(row['replies'][0],55)} | {cell(y[1])} | {cell(row['replies'][1],55)} |")
    add("\n## Сохранение навыков\n")
    add("На одном наборе из 30 реплик автоматически оцениваются 20 коротких ответов. Остальные 10 ответов открытые. Повтором считается четырёхсловная последовательность, встретившаяся в ответе минимум трижды. Символьные циклы считаются отдельно. Для NLL меньшее значение лучше. Ошибка на тексте и ошибка только на ответах имеют разные маски.\n")
    add("| Модель | Точно / 20 | Повторы / 30 | Циклы символов / 30 | NLL RU | NLL EN | NLL ответов |")
    add("|---|---:|---:|---:|---:|---:|---:|")
    for k,name in NAMES.items():
        d=models[k]["diagnostic"]
        add(f"| {name} | {d['exact']} | {d['repeated']} | {d['character_loops']} | {num(d['dense']['validation-ru']['mean_nll'])} | {num(d['dense']['validation-en']['mean_nll'])} | {num(d['assistant']['validation']['mean_nll'])} |")
    add("\n## MoteEval-RU\n")
    add("Локальная диагностика. В каждой версии использованы одни и те же 127 заданий, greedy-декодирование FP32 с CUDA Graph и предел 128 токенов. Это отдельный набор, он не даёт места в официальном рейтинге MERA.\n")
    add("| Модель | Код / 24 | Культура / 15 | Логика / 32 | Математика / 32 | Русский / 24 | Строго / 127 | Содержание / 127 | Формат / 127 |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for k,name in NAMES.items():
        g=models[k]["mote_eval"]
        add(f"| {name} | "+" | ".join(str(g[f]["strict_correct"]) for f in ("code","culture","logic","math","ru","all"))+f" | {g['all']['content_correct']} | {g['all']['format_valid']} |")
    add("\n### Насколько уникальны совпавшие ответы\n")
    for k,name in NAMES.items():
        metrics=trial/k/"evaluation"
        correct={item["id"] for item in read(metrics/"report.json")["rows"] if item["content_correct"]}
        answers={item["id"]:item["content"] for item in map(json.loads,(metrics/"predictions.jsonl").read_text("utf8").splitlines())}
        for key in sorted(correct):
            freq=list(answers.values()).count(answers[key])
            add(f"- {name}, {key}. Ответ «{cell(answers[key])}» встретился на {freq} заданиях из 127.")
    add("\nЕдиничные совпадения распространённых ответов могут быть случайными.\n")
    add("\n## Условия отбора Transfer\n")
    add("| Показатель | Нужно | Получено | Итог |")
    add("|---|---:|---:|---|")
    for k,label in LABELS.items():
        lower="≥ " if k.endswith("_min") else "≤ " if k.endswith("_max") else ""
        add(f"| {label} | {lower}{num(verdict['criteria'][k])} | {num(verdict['observed'][k])} | "+("не пройдено" if k in verdict["failed"] else "пройдено")+" |")
    add("\n## Примеры ответов\n")
    add("Первые фрагменты ограничены 120 символами. Ответы целиком сохранены в JSON.\n")
    add("| Вопрос | База | Transfer |")
    add("|---|---|---|")
    pre,post=[read(trial/k/"diagnostic.json")["responses"] for k in ("pilot-1","pilot-transfer")]
    for x,y in zip(pre,post):
        add(f"| {cell(' / '.join(m['content'] for m in x['messages']))} | {cell(x['response'])} | {cell(y['response'])} |")
    add("\n## Обучение и скорость\n")
    add(f"Transfer обучался в BF16 на {num(data['rows'])} примерах. За {num(training['completed_steps'])} шагов обработано {num(training['processed_target_tokens'])} размеченных позиций, из которых {num(training['processed_target_tokens']-data['targets'])} добавились из-за округления границы эпохи. Средняя скорость от начала вызова тренера до результата составила {num(round(tps))} целевых токенов/с за {training['invocation_seconds']:.1f} с. Время подготовки данных, запуска Python и последующих тестов в этот интервал не входит. Пик выделенных тензоров равен {gpu['peak_allocated_bytes']/2**20:.1f} МиБ, резерв аллокатора — {gpu['peak_reserved_bytes']/2**20:.1f} МиБ.\n")
    add("Замер FP32 на фактическом чекпоинте Transfer. По пять прогретых серий на длину с 32 шагами после первого токена. Время включает выбор максимума и чтение ID на хосте. HTTP и токенизация исключены. Обе серии учитывают память загруженного графа.\n")
    add("| Вход | Обычный KV, ток./с | Graph, ток./с | Ускорение | Первый токен Graph, мс | Пик Graph, МиБ |")
    add("|---:|---:|---:|---:|---:|---:|")
    for x in graph["timing"]:
        g=x["graph"]
        add(f"| {x['input']} | {x['eager']['tps_p50']:.1f} | {g['tps_p50']:.1f} | {x['speedup']:.2f}× | {g['ttft_p50_ms']:.2f} | {g['peak_mib']:.1f} |")
    add("\n## Артефакты\n")
    add("[Общие результаты](results.json) · [Пороги](../transfer-criteria.json) · [GPU и кеш](graph.json) · [Потоковый API](api.json) · [Тренировка](../../pilot-transfer/result.json)\n")
    for k,name in NAMES.items():
        add(f"- {name} · [веса и логиты]({k}/verified.json) · [160 пар]({k}/pairs.json) · [порядок]({k}/order.json) · [реплики]({k}/diagnostic.json) · [MoteEval]({k}/evaluation/report.json) · [ответы]({k}/evaluation/predictions.jsonl)")
    add("\nТестовые ответы и лицензии исходных данных хранятся локально. Права на распространение всех компонентов корпуса не подтверждены.")
    (trial/"REPORT-RU.md").write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,default=Path("runs/foundation"))
    cli.add_argument("--trial",type=Path,default=Path("runs/foundation/cuda/transfer-trial"))
    args=cli.parse_args()
    generate(args.root,args.trial)

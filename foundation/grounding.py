"""Small, controlled reading experiment. Holdout templates and value ranges are disjoint.

All questions are generated from the records supplied here. No benchmark is
used for generation or scoring. The private instruction replay is a training
source only and never sent to any external service.
"""
from collections import Counter
import json
from pathlib import Path
import random

from .codec import Codec
from .corpus import norm, verify_data
from .files import ROOT, publish, sha, write
from .import_local import rows

NAMES = "Лев Антон Игорь Роман Дима Артур Марат Олег Никита Саша Иван Глеб Тарас Алексей Сергей Марк Стас Ян Андрей Максим Артём Виктор Илья Кирилл Руслан Пётр Михаил Егор Василий Борис".split()
WORDS = "лес песок орех миндаль кедр флаг круг сон камень мяч парус ветер билет сад мост хлеб шар ключ клён чай сыр знак туман автобус лёд торт свет карандаш тигр дом снег дождь сок кран сокол дождевик конверт апельсин телефон файл глобус альбом облако ручка рисунок фильм город велосипед ноутбук источник рюкзак чайник маркер магнит шарф журнал проект экран трамвай блокнот чайка лимон компас".split()
PLACES = "Арка Липа Берег Туча Луч Сосна Скала Звезда Дуб Фонарь Сказка Планета Радуга Роса Шторм Искра Поляна Факел Снегирь Орбита".split()
HELD = "бархат клевер тюльпан гидрант мозаика комета фонтан изумруд флюгер сапфир вереск корица абрикос иней ракушка лютик керамика флейта лотос фиалка".split()
SUFFIXES = ["", " Без пояснений.", " Напиши только ответ.", " Одним словом или числом.",
            " Больше ничего не пиши.", " Дай короткий ответ.", " Верни только значение."]


def turns(parts):
    return [{"role":"assistant" if j%2 else "user","content":t} for j,t in enumerate(parts)]


def pair(rng, index, mode):
    """Two versions of one fact. Only a value is changed, never the question."""
    family = ("number","symbol","binding","revision","history","label")[index%6]
    held = mode == "test"
    low,high = {"train":(10,5999),"validation":(6000,6999),"test":(7000,9999)}[mode]
    first,second,other,extra = map(str,rng.sample(range(low,high+1),4))
    a,b,c = rng.sample(NAMES,3)
    place,elsewhere = rng.sample(PLACES,2)
    word,alt = rng.sample(HELD if held else WORDS,2)
    suffix = " Ответь без комментариев." if held else rng.choice(SUFFIXES)
    pattern = rng.randrange(4)
    if family in {"symbol","history"}:
        first,second = word,alt
    if held:
        forms = {
            "number":[f"В журнале выдачи напротив фамилии «{a}» стоит номер {{v}}. Какой это номер?"],
            "symbol":[f"На обложке брошюры «{place}» напечатан заголовок «{{v}}». Выпиши заголовок."],
            "binding":[f"Согласно реестру, {a} получил бирку {{v}}, а {b} — {other}. Укажи номер бирки, которую получил {a}."],
            "revision":[f"На черновике было {other}. При сверке его зачеркнули и вписали {{v}}. Укажи окончательное значение."],
            "history":[f"Для коллекции №{other} я выбрал в качестве названия слово «{{v}}».", "Принято.", "Какое название я только что выбрал?"],
            "label":[f"Лист назначений. {place} → {{v}}. {elsewhere} → {other}. Что указано напротив «{place}»?"],
        }
        parts = forms[family]
    elif family=="number":
        item = rng.choice(["номер","индекс","результат","маршрут","тираж","заказ","этаж"])
        parts = [[f"Наш {item} — {{v}}. Какой у нас {item}?"],
                 [f"Выпиши число из записи «{place}: {{v}}»."],
                 [f"Скажи, какой {item} указан у {a}. Запись: {item} {{v}}."],
                 [f"Записано: {item} {{v}}. Повтори число."]][pattern]
    elif family=="symbol":
        parts = [[f"В заметке {other} написано «{{v}}». Какое слово записано?"],
                 [f"Скопируй слово из кавычек: «{{v}}». Запись {other}."],
                 [f"Загадано слово {{v}}. Что загадано в раунде {other}?"],
                 [f"Дай одно слово из строки {other}: {{v}}."]][pattern]
    elif family=="binding":
        sequence = [f"{a} — {{v}}",f"{b} — {other}",f"{c} — {extra}"]
        rng.shuffle(sequence)
        line = ", ".join(sequence)
        parts = [[f"{line}. Назови число для имени {a}."],
                 [f"Укажи результат игрока {a}. Таблица: {line}."],
                 [f"Результаты игры: {line}. Сколько у игрока {a}?"],
                 [f"Участник: {a}. Выпиши его номер из списка. {line}."]][pattern]
    elif family=="revision":
        parts = [[f"Старый номер {other}. Новый номер {{v}}. Повтори новый."],
                 [f"Раньше было {other}, теперь {{v}}. Сколько теперь?"],
                 [f"Запиши {other}.", "Записано.", "Я ошибся, замени на {v}. Что осталось?"],
                 [f"Сначала я указал {other}, затем исправил на {{v}}. Назови исправленное число."]][pattern]
    elif family=="history":
        parts = [[f"Моё слово на сегодня — {{v}}. Номер встречи {other}.","Хорошо.","Какое у меня слово?"],
                 [f"Тема встречи {other} — {{v}}.","Понял.","Какая у нас тема?"],
                 [f"На карточке {other} я напишу «{{v}}».","Запомнил.","Что я напишу на карточке?"],
                 [f"Для игры номер {other} выбрано слово «{{v}}».","Хорошо.","Напомни, что за слово мы выбрали."]][pattern]
    else:
        sequence = [f"{place}: {{v}}",f"{elsewhere}: {other}"]
        rng.shuffle(sequence)
        line = " | ".join(sequence)
        parts = [[f"{line}. Что записано в поле «{place}»?"],
                 [f"Значение поля {place}? {line}"],
                 [f"Найди число для «{place}» по таблице: {line}."],
                 [f"Список: {line}. Мне нужен только номер «{place}»."]][pattern]
    parts[-1] += suffix
    return family, [(turns([part.format(v=answer) for part in parts]),answer)
                    for answer in (first,second)]


def build(source: Path, dialogue: Path, data: Path, out: Path, pairs=22000):
    if not 100 <= pairs <= 30000:
        raise ValueError("Use 100..30000 training pairs")
    info = verify_data(data)
    if info["profile"]!="pilot" or sha(source)!=info["source_sha256"]:
        raise ValueError("Pilot text revision differs")
    codec = Codec.load(data/"tokenizer.json")
    rng = random.Random(1837)
    kept = Counter()
    held = {norm(m["content"]) for r in rows(ROOT/"examples/diagnostic.jsonl")
            for m in r["messages"] if m["role"]=="user"}
    seen = set()
    with publish(out) as stage:
        with (stage/"pairs.jsonl").open("x", encoding="utf8",newline="\n") as f:
            independent = random.Random(4129)
            for attempt in range(1200):
                if kept["test_pairs"] == 120:
                    break
                idx = kept["test_pairs"]
                family,items = pair(independent,idx,"test")
                prompts = [norm(" ".join(m["content"] for m in msgs)) for msgs,_ in items]
                if any(prompt in seen for prompt in prompts):
                    continue
                seen.update(prompts)
                held.update(prompts)
                f.write(json.dumps({"id":idx,"family":family,"items":items},ensure_ascii=False)+"\n")
                kept["test_pairs"]+=1
            if kept["test_pairs"] != 120:
                raise ValueError("Insufficient independent holdout pairs")
        with (stage/"mix.jsonl").open("x",encoding="utf8",newline="\n") as f:
            def add(row):
                f.write(json.dumps(row,ensure_ascii=False,separators=(",",":"))+"\n")

            for split,n in [("validation",240),("train",pairs)]:
                for idx in range(n):
                    for _ in range(100):
                        family,items=pair(rng,idx,split)
                        prompts=[norm(" ".join(m["content"] for m in msgs)) for msgs,_ in items]
                        if not seen.intersection(prompts) and not held.intersection(prompts):
                            break
                    else:
                        raise ValueError("Could not draw a new pair")
                    seen.update(prompts)
                    key=f"paired-{split}-{idx}"
                    for j,(msgs,answer) in enumerate(items):
                        add(dict(id=f"{key}-{j}",group=key,split=split,lang="ru",source="paired-records-v1",
                                 license="Original synthetic records for the project",
                                 messages=[*msgs,{"role":"assistant","content":answer}]))
                        kept[f"{split}_{family}"]+=1

            for path,kind in ((source,"replay"),(dialogue,"dialogue")):
                for row in rows(path):
                    if kind=="dialogue" and (row["split"]!="train" or row["id"].startswith(("v2-","ready20-"))):
                        continue
                    if row["split"]=="train" and rng.random() > (0.66 if kind=="replay" else 0.28):
                        continue
                    msgs = row["messages"]
                    prompt = norm(" ".join(m["content"] for m in msgs[:-1]))
                    if (prompt in seen or prompt in held
                            or any(norm(m["content"]) in held for m in msgs if m["role"]=="user")
                            or len(codec.conversation(msgs)[0])>192):
                        continue
                    seen.add(prompt)
                    add(row)
                    kept[f"{row['split']}_{kind}"]+=1

        receipt={"mix":sha(stage/"mix.jsonl"),"test":sha(stage/"pairs.jsonl"),
                 "source":sha(source),"dialogue":sha(dialogue),"seeds":[1837,4129],"rows_before_filters":dict(kept),
                 "limits":"Synthetic controlled edits. Test uses separate formulations and answer pools. Replay may overlap historical training. No release rights inferred."}
        write(stage/"receipt.json",receipt)
    return receipt

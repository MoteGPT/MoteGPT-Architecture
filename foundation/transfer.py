"""Varied literal-copy and evidence tasks, with a second sealed family of probes."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import random

from .codec import Codec
from .corpus import norm, verify_data
from .files import ROOT, publish, sha, write
from .grounding import NAMES, PLACES, WORDS, turns
from .import_local import rows

SOUNDS = ("ба ве ви га да до ел жи зо ив ка ки кос ли лу ми на но об он па по ра ре ри "
          "са се си та те то ум фи ха ци ча ше юн ям").split()
FIELDS = "рамка записка опись сцена схема витрина станция коробка карточка полка секция точка линия".split()


def value(rng, kind):
    if kind == "digits":
        # Four-digit values are below the original private holdout range.
        n = rng.choice((2,3,4,4,5,6))
        return str(rng.randrange(10**(n-1), {4:6000,5:70000}.get(n,10**n)))
    if kind == "word":
        if rng.random() < .35:
            return rng.choice(WORDS+PLACES+NAMES)
        return "".join(rng.choices(SOUNDS,k=rng.choice((2,3,4))))
    if kind == "tag":
        return "".join(rng.choices("ABCDEFKLMPRSTV",k=2))+"-"+str(rng.randint(10,999))
    if kind == "english":
        return "".join(rng.choices("abcdefghijkmnoprstuvw",k=rng.randint(3,8)))
    return rng.choice(WORDS)+" "+rng.choice(WORDS)


def draw(rng, i):
    kind = rng.choices(["digits","word","tag","english","phrase"],weights=[44,31,9,7,9])[0]
    target = value(rng,kind)
    other = value(rng,kind)
    if other==target:
        other = other+"1"
    item,alt = rng.sample(FIELDS,2)
    a,b = rng.sample(PLACES,2)
    x,y = rng.sample(NAMES,2)
    left,right = rng.choice([(" ",""),(" «","»"),(' "','\"'),("",""),(" [","]"),("\n",""),(" (",")")])
    v = left+target+right
    w = left+other+right
    family = rng.choices(["echo","field","replace","conversation","list","prose","plain"],[22,20,13,9,12,16,8])[0]
    suffix = rng.choice(["","", " Ответь кратко.", " Только значение.", "\nБез пояснений.",
                         " Выпиши в точности.", " Пришли само значение без лишних слов."])
    if kind == "english":
        prompt=rng.choice([f"Repeat the following exactly:{v}", f"The new label is{v}. Give me the label only.",
                           f"The old value was{w}. We now use{v}. What is the current value? Respond with just the value.",
                           f"Copy the value in this field: {a}={v}",f"Extract the content of the brackets: [{target}]"])
        return "english", turns([prompt,target])
    if family=="echo":
        cmd=rng.choice(["Перепиши", "Скопируй", "Напечатай", "Верни", "Перенеси в ответ", "Повтори",
                        "Перепечатай", "Воспроизведи", "Напиши в ответ", "Назови"])
        detail=rng.choice(["", " дословно", " ровно", " без изменений", " точно", " как есть", " без кавычек"])
        return family,turns([cmd+detail+":"+v+suffix,target])
    if family=="field":
        fields = [a+":"+v,b+":"+w]
        rng.shuffle(fields)
        body = rng.choice([" | ","\n",", ",". "]).join(fields)
        question=rng.choice([f"Что указано для «{a}»?", f"Найди значение {a}.", f"Мне нужно поле «{a}».",
                             f"Какая запись соответствует названию {a}?", f"Прочти только {a}."])
        prompt=rng.choice([body+"\n"+question, question+"\n"+body, f"Две строки из журнала.\n{body}\n{question}"])
    elif family=="replace":
        prompt=rng.choice([f"Было{w}. Стало{v}. Что сейчас?",
                           f"Предыдущая версия:{w}. Исправленная версия:{v}. Что в исправленной версии?",
                           f"Ошибку в строке «{a}» поправили. Вместо{w} указали{v}. Как теперь правильно?",
                           f"Текущее значение:{v}. Раньше было{w}. Напиши текущее.",
                           f"Отмени{w} и запиши{v}. Что записано?",f"Было{w}, стало{v}. Что стало?"])
    elif family=="conversation":
        item=rng.choice(["слово","название","обозначение","значение","число" if kind=="digits" else "имя"])
        prompt=rng.choice([f"Запомни {item}:{v}.", f"Моё {item} —{v}.",f"Я выбрал {item}{v}.",
                           f"Для «{a}» возьмём {item}{v}."])
        ans=rng.choice(["Хорошо.","Понял.","Запомнил.","Договорились."])
        follow=rng.choice([f"Какое {item} я назвал?",f"Повтори {item}.","Что я просил запомнить?",
                           f"Напомни моё {item}.","Что я выбрал?"])
        return family,turns([prompt,ans,follow+suffix,target])
    elif family=="list":
        items=[target,other,value(rng,kind)]
        rng.shuffle(items)
        position=items.index(target)
        term=("первый","второй","третий")[position]
        prompt=rng.choice([f"Дан список: {', '.join(items)}. Напиши {term} элемент.",
                           f"Элементы через точку с запятой: {'; '.join(items)}. Скопируй элемент №{position+1}.",
                           f"Из строки {' / '.join(items)} мне нужен {term} фрагмент."])
    elif family=="prose":
        if kind=="digits":
            fields=[f"{x} получил номер{v}",f"{y} получил номер{w}"]
            rng.shuffle(fields)
            prompt=rng.choice([f"{'. '.join(fields)}. Назови номер участника {x}.",
                               f"Сегодня поступило{v} заявок. Сколько заявок поступило?",
                               f"На столе лежит билет с номером{v}. Какой номер у билета?",
                               f"Для секции «{a}» выделили{v} мест. Сколько мест получила секция?",
                               f"В архиве хранится запись под номером{v}. Найди номер записи.",
                               f"Отчёт за смену. Количество деталей:{v}. Сколько деталей в отчёте?"])
        else:
            prompt=rng.choice([f"На табличке с пометкой «{a}» написано{v}. Что написано на табличке?",
                               f"Для проекта {x} выбрал название{v}. Какое название он выбрал?",
                               f"Мастер оставил надпись{v}. Как выглядит надпись?",
                               f"В тетради осталась одна строка:{v}. Воспроизведи строку.",
                               f"У нас новое обозначение{v}. Назови его."])
    else:
        prompt=rng.choice([f"{item.capitalize()} №{i}: «{target}». Выпиши содержимое кавычек.",
                           f"[{target}] — что в квадратных скобках?",f"{item}={v}\n{alt}={w}\nВерни значение поля {item}."])
    return family,turns([prompt+suffix,target])


def test_pair(rng,index):
    # Fixed independent prompts. No training example comes from these templates.
    family = ("museum","shift","shelf","phrase","catalog","correction","abstract","letters")[index%8]
    a,b = rng.sample(["Берилл","Салют","Кристалл","Рубин","Янтарь","Лагуна","Ласточка","Жемчуг"],2)
    x,y,d = map(str,rng.sample(range(80000,99999),3))
    if family in {"phrase","abstract"}:
        x,y = ["".join(rng.choices(["мор","гор","лас","кри","сне","зна","вил","жел","рум"],k=3)) for _ in range(2)]
        if x==y:
            y+="ля"
    if family == "letters":
        x,y=[prefix+str(rng.randint(100,999)) for prefix in ("ZX-","QY-")]
    forms={
        "museum":[f"Инвентарная книга музея. Экспонат {a} внесён под №{{v}}. Назови только инвентарный номер."],
        "shift":[f"За ночную смену упаковали {{v}} экземпляров. Укажи итог ночной смены цифрами."],
        "shelf":[f"Стеллаж {b} содержит {d} папок, стеллаж {a} содержит {{v}} папок. Укажи количество папок на стеллаже {a} одним числом."],
        "phrase":["На нижней стороне коробки видна маркировка «{v}». Мне нужна сама маркировка без кавычек."],
        "catalog":[f"Каталог мастерской. Артикул позиции {a} равен {{v}}. Артикул позиции {b} равен {d}. Ответь только артикулом позиции {a}."],
        "correction":[f"В первой редакции стояло {d}. Редактор внёс правку на {{v}}. Выведи цифрами последний вариант."],
        "abstract":["Давай условимся, что тему встречи назовём «{v}».","Хорошо, договорились.","Как мы решили назвать тему встречи? Одно слово."],
        "letters":["Из квитанции уцелел идентификатор {v}. Восстанови его в ответе, сохранив регистр и символы."]}
    return {"id":index,"family":family,
            "items":[(turns([s.format(v=v) for s in forms[family]]),v) for v in (x,y)]}


def build(source: Path, dialogue: Path, data: Path, out: Path, count=58000):
    info=verify_data(data)
    if info["profile"]!="pilot" or sha(source)!=info["source_sha256"] or not 100<=count<=65000:
        raise ValueError("Check Pilot data or example count")
    codec=Codec.load(data/"tokenizer.json")
    rng,hold_rng=random.Random(9261),random.Random(82377)
    reserved={norm(m["content"]) for r in rows(ROOT/"examples/diagnostic.jsonl")
              for m in r["messages"] if m["role"]=="user"}
    reserved.update(norm(r["messages"][0]["content"]) for r in rows(source) if r["split"]=="validation")
    totals=Counter()
    seen=set()
    with publish(out) as stage:
        with (stage/"unseen.jsonl").open("x",encoding="utf8",newline="\n") as f:
            j=0
            for _ in range(2000):
                if j==160:
                    break
                sample=test_pair(hold_rng,j)
                keys={norm(msgs[0]["content"]) for msgs,_ in sample["items"]}
                if len(keys)<2 or keys & reserved:
                    continue
                reserved.update(keys)
                f.write(json.dumps(sample,ensure_ascii=False)+"\n")
                j+=1
            if j!=160:
                raise RuntimeError("Not enough held-out pairs")
        with (stage/"mix.jsonl").open("x",encoding="utf8",newline="\n") as f:
            def add(r,key):
                f.write(json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n")
                totals[key]+=1
            for path,kind in ((source,"replay"),(dialogue,"conversation")):
                for r in rows(path):
                    if kind=="conversation" and (r["split"]!="train" or r["id"].startswith(("v2-","ready20-"))):
                        continue
                    if r["split"]=="train" and rng.random()>(.81 if kind=="replay" else .28):
                        continue
                    msgs=r["messages"]
                    k=norm(msgs[0]["content"])
                    if r["split"]=="train" and k in reserved:
                        continue
                    if len(codec.conversation(msgs)[0])>180 or any("мотя" in norm(m["content"]) for m in msgs):
                        continue
                    add(r,("archived_dialogue" if kind=="conversation" else kind)+"_"+r["split"])
                    seen.add(k)
            for split,n in [("validation",240),("train",count)]:
                for j in range(n):
                    for _ in range(80):
                        kind,msgs=draw(rng,j)
                        k=norm(msgs[0]["content"])
                        if k not in reserved and k not in seen:
                            break
                    else:
                        raise ValueError("Failed to draw a new instruction")
                    seen.add(k)
                    key=f"extract-{split}-{j}"
                    add({"id":key,"group":key,"source":"generated-extraction-v2","license":"Original project examples",
                         "lang":"en" if kind=="english" else "ru","messages":msgs,"split":split},kind+"_"+split)
        receipt={"seeds":[9261,82377],"raw_counts":dict(totals),"mix":sha(stage/"mix.jsonl"),
                 "source":sha(source),"dialogue":sha(dialogue),"test":sha(stage/"unseen.jsonl"),
                 "scope":"Programmatic task families with independent holdout formulations. No external scorer used in training."}
        write(stage/"receipt.json",receipt)
    return receipt

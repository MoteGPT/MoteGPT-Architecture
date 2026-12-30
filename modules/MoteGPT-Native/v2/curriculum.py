"""Deterministic synthetic curriculum. Never executes input code."""
from pathlib import Path
import json,random,re,hashlib
D=Path(__file__).resolve().parent
quotas=dict(dialog=100000,logic=50000,math=80000,python=40000,instruction=70000,
            context=100000,rephrase=50000,correction=30000,unknown=30000)
def row(kind,rng,split):
    a,b,c=rng.sample(range(11,500 if split=='train' else 450),3)
    i,j=rng.sample(range(100,999),2)
    names={'train':'Лена Дима Роман Вера Олег Илья Жанна Семён Игорь Ира Антон Инна Пётр Стас Нина Мила',
           'dev':'Лидия Захар Матвей Марат Софья Фёдор Юрий','test':'Эмма Савва Глеб Алла Егор Полина Агата'}
    x,y,z=rng.sample(names[split].split(),3)
    def pick(u,v,w):return [u,v,w][('train','dev','test').index(split)]
    k=''
    if kind=='dialog':
        k=f'Пользователь: Меня зовут {x}. Мой номер {i}. Номер заказа {j}. Ассистент: Запомнил.'
        q=pick('Какой у меня номер?','Я называл номер, повтори его.','Какой номер я тебе сообщил?')
        ans=str(i)
    elif kind=='logic':
        k=f'У {x} сейчас {a} очков. У {y} сейчас {b} очков.'
        q=pick('Кто набрал больше очков?','Назови лидера.','Кто впереди по очкам?')
        ans=x if a>b else y
    elif kind=='math':
        if rng.randrange(2):
            q=pick(f'Чему равно {a} + {b}?',f'Вычисли сумму {a} и {b}.',f'Было {a} книг, добавили {b}. Сколько теперь?')
            ans=str(a+b)
        else:
            a,b=max(a,b),min(a,b)
            q=pick(f'Чему равно {a} - {b}?',f'Отними {b} от {a}.',f'В кассе {a} билетов, купили {b}. Сколько осталось?')
            ans=str(a-b)
    elif kind=='python':
        q=pick(f'Вывод Python: print(max({a}, {b}, {c}))',f'Что вернёт max([{a}, {b}, {c}])?',f'Python: чему равно sorted([{a}, {b}, {c}])[-1]?')
        ans=str(max(a,b,c))
    elif kind=='instruction':
        q=pick(f'Повтори точно: {x} {a} {b}',f'Скопируй без комментариев: {x} {a} {b}',f'Напечатай в точности строку «{x} {a} {b}».')
        ans=f'{x} {a} {b}'
    elif kind=='context':
        k=f'{x}: {i}. {y}: {j}.'
        key,ans=rng.choice([(x,str(i)),(y,str(j))])
        q=pick(f'Значение поля {key}?',f'Чему соответствует {key}?',f'Какое число записано рядом с именем {key}?')
    elif kind=='rephrase':
        q=pick(f'Из двух чисел {a} и {b} укажи большее.',f'Сравни {a} и {b}. Напиши максимум.',f'Какое из значений крупнее: {a} или {b}?')
        ans=str(max(a,b))
    elif kind=='correction':
        q=pick(f'Исправь запись {a} + {b} = {a+b+c}. Дай только верное число.',f'Ошибка в сумме {a} и {b}: {a+b+c}. Исправь.',f'Я сложил {a} и {b} и получил {a+b+c}. Какой ответ верный?')
        ans=str(a+b)
    else:
        k=f'{x}: {i}. {y}: {j}.'
        q=pick(f'Значение поля {z}?',f'Чему соответствует {z}?',f'Какое число записано рядом с именем {z}?')
        ans='нет данных'
    return dict(group=kind,q=q,context=k,a=ans)
def stream(split='train',number=None):
    rng=random.Random(dict(train=380,dev=113,test=254)[split])
    seen=set()
    for key,n in quotas.items():
        accepted=0
        while accepted<(number or n):
            x=row(key,rng,split)
            ident=hashlib.blake2b((x['q']+'|'+x['context']).encode(),digest_size=12).digest()
            if ident in seen:continue
            seen.add(ident)
            accepted+=1
            yield x
if __name__=='__main__':
    import gzip
    for split,n in [('dev',12),('test',24),('train',None)]:
        with gzip.open(D/(split+'.jsonl.gz'),'wt',encoding='utf8') as out:
            for count,x in enumerate(stream(split,n),1):print(json.dumps(x,ensure_ascii=False),file=out)
        print(split,count,flush=True)


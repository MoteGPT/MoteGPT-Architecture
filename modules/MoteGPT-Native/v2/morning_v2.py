"""Read-only comparison of the reviewed V2 and the overnight run, with no training imports."""
import collections, ctypes, datetime as dt, json, math, os, random, re, sys, time, traceback
from pathlib import Path
from fractions import Fraction
from pilot import MoteGPT, load_base, load_delta, DELTA_PATH, ROOT, score, prompt, TOKEN, torch, F, run_path
from checkpoint_contract import BASE_SHA, DELTA_SHA, checked_load, validate_tensors
from eval_integrity import load_split
from data_contract import prepared, sha, TOKENIZER_SHA
from fastv2 import Corpus
import inference_bench
from token_pacing import TokenPacer

RUN=run_path('dec18_v2_night')
OUT=ROOT/'runs'/'V2-comparison-20261219'
CATS={'coding':24,'biology':32,'chemistry':32,'math':48,'dialogue':48,'agentic':64}
LABELS={'dialog':'Память диалога','logic':'Логика','math':'Математика','instruction':'Следование инструкциям',
'python':'Python','correction':'Исправление ошибок','rephrase':'Перефразированные вопросы','context':'Контекст',
'unknown':'Недостаточно данных','coding':'Код','biology':'Биология','chemistry':'Химия','dialogue':'Диалог',
'agentic':'Многошаговые задания','translation':'Перевод','fact':'Факты','identity':'Самоидентификация',
'arithmetic':'Арифметика','word_problem':'Текстовые задачи','capital':'Столицы','algebra':'Алгебра',
'number_theory':'Теория чисел','sequence':'Последовательности','comparison':'Сравнения','binary':'Да или нет',
'geometry':'Геометрия','combinatorics':'Комбинаторика','physics':'Физика','code':'Код','percentage':'Проценты',
'average':'Среднее','probability':'Вероятность','number_property':'Свойства чисел','greeting':'Приветствия',
'ru_chat':'Диалог на русском','en_chat':'Диалог на английском','summary':'Суммаризация','rewrite':'Переписывание',
'ops':'Python · списки, строки, диапазоны','max':'Python · максимум','open':'Открытые ответы'}
def save(path,text):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(text,encoding='utf8')
    tmp.replace(path)
def dump(path,data):
    save(path,json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False))
def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))
def norm(x):
    return ' '.join(str(x).casefold().replace('ё','е').split()).rstrip('.!?')
def matches(pred,row):
    for ref in [row['a'],*row.get('alts',[])]:
        if norm(pred) and norm(pred)==norm(ref):return True
        if row.get('type') in ('number','fraction'):
            try:
                if Fraction(pred.strip().replace(',','.'))==Fraction(str(ref).replace(',','.')):return True
            except (ValueError,ZeroDivisionError):pass
    return False
def word_f1(p,a):
    def bag(t):return collections.Counter(re.findall(r'\w+',norm(t)))
    x,y=bag(p),bag(a)
    return 2*sum((x&y).values())/max(1,sum(x.values())+sum(y.values()))

def suites():
    yield 'Контроль V2',load_split('test'),24
    rng=random.Random(618211)
    rows=[]
    for i in range(96):
        v=rng.sample(range(1700,5000),4)
        rows.append(dict(q=f'Каков результат Python max({v})? Напиши число.',a=str(max(v)),group='max'))
        k=rng.randint(1,3)
        w=''.join(rng.sample('abcdefghijklmnopqrstuvw',7))
        expr,ans=[(f'{v}[{k}]',v[k]),(f'{v}[-{k}]',v[-k]),(f'min({v})',min(v)),
            (f"'{w}'[1:4]",w[1:4]),(f"'{w}'[::-1]",w[::-1]),(f'sorted({v})[{k}]',sorted(v)[k]),
            (f'len(range({v[0]}, {v[0]+11}, {k}))',len(range(0,11,k))),(f'{v[0]} % 11',v[0]%11)][i%8]
        rows.append(dict(q=f'Выведи только результат Python print({expr})',a=str(ans),group='ops'))
    yield 'Новые задачи',rows,24
    for cat,limit in CATS.items():
        items=[json.loads(l) for l in (ROOT/'benchmarks'/(cat+'.jsonl')).read_text(encoding='utf8').splitlines() if l.strip()]
        yield 'Bench6',[dict(q=x['prompt'],context=x.get('context') or '',group=cat,a=x['gold'],
                       alts=x.get('alts') or [],type=x.get('type')) for x in items],limit
    for name,file,key in [('Gold40','compare40','prompts'),('Bench1000','bench1000','results')]:
        items=read(ROOT/'runs/big86_sft'/(file+'.json'))[key]
        yield name,[dict(q=x['prompt'],context=x.get('context') or '',group=x['category'],
                    a=x['gold'] if x['gold'] is not None else '',alts=x.get('alts') or []) for x in items],48
    rows,_=prepared(ROOT/'continuation_data/v2-sft','test')
    yield 'Развёрнутые ответы',sorted(rows,key=lambda z:z['resp_start']),192

def retrieval(width,j):
    rng=random.Random(805219+width*101+j)
    keys=rng.sample(range(2100,9900),6)
    values=rng.sample(range(1000,9999),6)
    k=j%6
    encode=lambda text:TOKEN.encode(text).ids
    facts=[encode(f' Ячейка {x} хранит код {y}. ') for x,y in zip(keys,values)]
    suffix=[7376,7375]+encode(f'Какой код в ячейке {keys[k]}? Только число.')+[7376,7374]
    ans=encode(str(values[k]))+[7376]
    free=width-2-sum(map(len,facts))-len(suffix)-len(ans)+1
    if free<0:raise ValueError('Context too short')
    ids=[30000,30002]
    for i,fact in enumerate(facts):
        n=free//6+int(i<free%6)
        filler=[]
        while len(filler)<n:
            filler.extend(encode(f' На складе {rng.randint(10,99)} коробок. '))
        ids+=filler[:n]+fact
    ids+=suffix
    assert len(ids)+len(ans)-1==width
    return ids,ans

@torch.inference_mode()
def context_test(m,device):
    # Exact greedy match via a single causal pass. No forced tokens are counted as predictions.
    for width in (256,512,1024,2048):
        for j in range(32):
            ids,ans=retrieval(width,j)
            x=torch.tensor([ids+ans[:-1]],device=device)
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=device=='cuda'):
                h,_=m(x,2)
                pred=m.head(h[0,-len(ans):]).argmax(-1).tolist()
            ok=pred[:-1]==ans[:-1] and pred[-1] in (7376,30001)
            yield dict(suite='Поиск кода',group=str(width),ok=ok,position=j%6,
                       a=TOKEN.decode(ans[:-1]),predicted_ids_on_reference=pred)

@torch.inference_mode()
def losses(m,device):
    data=Corpus('test')
    sums=collections.defaultdict(lambda:[0.,0])
    groups=[x['group'] for x in prepared(ROOT/'continuation_data/v2-sft','test')[0]]
    if len(groups)!=len(data.idx):raise ValueError('Test cache mismatch')
    for i in range(0,len(groups),4):
        x,y,mask,_=data.batch(list(range(i,min(i+4,len(groups)))),device=device)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=device=='cuda'):
            h,_=m(x,2,valid=mask)
            for n in range(len(x)):
                keep=y[n]!=-100
                labels=y[n,keep]
                loss=F.cross_entropy(m.head(h[n,keep]).float(),labels,reduction='sum').item()
                for key in ('all',groups[i+n]):
                    sums[key][0]+=loss
                    sums[key][1]+=len(labels)
    return {k:v/n for k,(v,n) in sums.items()}

def evaluate(m,device,tag,folder):
    m.eval()
    rows=[]
    start=time.monotonic()
    if device=='cuda':torch.cuda.reset_peak_memory_stats()
    with (folder/(tag+'.jsonl')).open('w',encoding='utf8') as out:
        def add(z):
            rows.append(z)
            print(json.dumps(z,ensure_ascii=False),file=out)
        for name,items,limit in suites():
            print(dt.datetime.now(),tag,name,len(items),flush=True)
            for i in range(0,len(items),16):
                for r in score(m,items[i:i+16],max_new=limit):
                    a=r['a']
                    pred=r['prediction']
                    add(dict(suite=name,group=r['group'],q=r['q'],context=r.get('context',''),a=a,pred=pred,
                             ok=matches(pred,r) if str(a).strip() else None,f1=word_f1(pred,a)))
            out.flush()
        for z in context_test(m,device):add(z)
    nll=losses(m,device)
    if device=='cuda':torch.cuda.synchronize()
    return rows,dict(loss=nll,seconds=round(time.monotonic()-start,2),
                peak_gb=round(torch.cuda.max_memory_allocated()/1e9,3) if device=='cuda' else None)

def paired(left,right):
    groups=collections.defaultdict(list)
    for a,b in zip(left,right,strict=True):
        if any(a.get(k)!=b.get(k) for k in ['suite','group','q','context','a','position']):
            raise ValueError('Unpaired answers')
        if a['ok'] is not None:
            groups[a['suite'],a['group']].append((a,b))
            groups[a['suite'],'ВСЕГО'].append((a,b))
    result=[]
    for (suite,skill),pairs in groups.items():
        n=len(pairs)
        x=sum(a['ok'] for a,b in pairs)
        y=sum(b['ok'] for a,b in pairs)
        win=sum(not a['ok'] and b['ok'] for a,b in pairs)
        fail=sum(a['ok'] and not b['ok'] for a,b in pairs)
        change=win+fail
        p=min(1.,2*sum(math.comb(change,k) for k in range(min(win,fail)+1))/(2**change))
        entry=dict(suite=suite,skill=skill,n=n,before=x,after=y,delta=100*(y-x)/n,fixed=win,lost=fail,p=p)
        if suite=='Развёрнутые ответы':
            entry['f1']=[100*sum(pair[i]['f1'] for pair in pairs)/n for i in (0,1)]
        result.append(entry)
    return result

def render(result):
    lines=['# MoteGPT V2 · проверка 19 декабря 2026','',result['status'],'',result['note'],'',
           'Исходная версия — chat100.pt с выбранной до обучения надстройкой selected.pt. Обе версии отвечают жадно с двумя проходами. Тест не меняет веса и не выбирает победителя для установки.','']
    for tag,table in result['tables'].items():
        info=result['models'][tag]
        title='Последний сохранённый шаг' if tag=='resume' else 'Отобранный при обучении шаг'
        lines.extend([f"## {title} {info['step']}",''])
        lines.extend(inference_bench.tables(result['models']['before'].get('performance'), info.get('performance')))
        for suite in dict.fromkeys(z['suite'] for z in table):
            lines.extend([f'### {suite}','','| Навык | До | После | Δ, п. п. | Исправлено | Потеряно | p |',
                          '|---|---:|---:|---:|---:|---:|---:|'])
            for z in sorted((r for r in table if r['suite']==suite),key=lambda r:r['skill']=='ВСЕГО'):
                name=LABELS.get(z['skill'],z['skill'])
                lines.append(f"| {name} | {z['before']}/{z['n']} | {z['after']}/{z['n']} | {z['delta']:+.1f} | {z['fixed']} | {z['lost']} | {z['p']:.3g} |")
            lines.append('')
        lines.extend(['### Развёрнутые ответы · вспомогательные метрики','',
                      '| Навык | F1 слов до, % | F1 после, % | Loss до ↓ | Loss после ↓ |','|---|---:|---:|---:|---:|'])
        for z in table:
            if 'f1' in z:
                k=z['skill']
                name=LABELS.get(k,k)
                if k=='ВСЕГО':k='all'
                lines.append(f"| {name} | {z['f1'][0]:.1f} | {z['f1'][1]:.1f} | {result['models']['before']['loss'][k]:.4f} | {info['loss'][k]:.4f} |")
        lines.append('')
    lines.extend(['## Как читать результаты','',
      'До и после — число точных ответов из числа заданий. Для текста игнорируются регистр, ё/е, лишние пробелы и конечная пунктуация. Учитываются указанные альтернативы и численно равные дроби. Совпадение части строки балла не даёт. Эта шкала строже старого отчёта Bench6.',
      '',
      'Исправлено и потеряно — смена результата на одной и той же задаче. p — двусторонний точный тест Мак-Немара без поправки на множество сравнений. Малые изменения могут быть случайными.',
      '',
      'Контроль V2 содержит очищенный тест. Bench6, Gold40 и Bench1000 — старые диагностические вопросы, возможны пересечения с обучением и устаревшие имена модели. Ответы без эталона сохранены без балла. Общий балл по пересекающимся наборам не рассчитывается.',
      '',
      'Поиск кода измеряет точность полного ответа и маркера завершения по позициям эталонной последовательности с причинной маской. Длина включает запрос и ответ. Это узкая проверка извлечения факта. Python проверяет предсказание вывода, сгенерированные программы не запускаются.',
      '',
      'Для развёрнутых ответов точное совпадение и F1 слов не измеряют смысловую правильность. Loss усреднён по токенам эталонного ответа. Для ручной проверки сохранены ответы в JSONL.'])
    return '\n'.join(lines)+'\n'

def load_after(m,tag):
    receipt=read(RUN/(tag+'.json'))
    slot=receipt['slot']
    if type(slot)!=int or slot not in (0,1):raise ValueError('Bad checkpoint slot')
    data=checked_load(RUN/f'{tag}-{slot}.pt',root=RUN,sha256=receipt['sha256'],max_bytes=1600*1024**2)
    if data['progress']!=receipt['progress']:raise ValueError('Mismatching checkpoint progress')
    meta=data['meta']
    if (meta['base'],meta['delta'],meta['tokenizer'])!=(BASE_SHA,DELTA_SHA,TOKENIZER_SHA):
        raise ValueError('Unrelated model or tokenizer')
    validate_tensors(data['model'],m.state_dict())
    m.load_state_dict(data['model'],strict=True)
    return dict(step=receipt['progress']['step'],sha256=receipt['sha256'],progress=receipt['progress'])

def run_tests(m,tag,folder,errors):
    # The validation pacer is detached before running timed, single-request tests.
    with TokenPacer(torch.cuda.synchronize).scoring(m):
        rows,metrics=evaluate(m,'cuda',tag,folder)
    try:
        metrics['performance']=inference_bench.profile(m,tag)
        dump(folder/(tag+'-performance.json'),metrics['performance'])
    except Exception as error:
        traceback.print_exc()
        errors.append(f'{tag} — замер генерации прерван. {error}')
        torch.cuda.empty_cache()
    return rows,metrics

def main(folder):
    folder.mkdir(parents=True,exist_ok=True)
    result=dict(status='Проверка выполняется.',note='',models={},tables={},errors=[])
    def publish():
        dump(folder/'comparison.json',result)
        save(folder/'REPORT.md',render(result))
    publish()
    try:
        if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
        # A controlled pause also writes summary.json. A later start invalidates it.
        def finished():
            if not (RUN/'summary.json').is_file():return False
            if (RUN/'events.jsonl').is_file():
                with (RUN/'events.jsonl').open('rb') as f:
                    f.seek(max(0,f.seek(0,2)-8192))
                    lines=f.read().splitlines()
                if not lines:return False
                try:last=json.loads(lines[-1])
                except ValueError:return False
                if last.get('event')!='done' or last.get('mode')!='night':return False
            return read(RUN/'summary.json').get('mode')=='night'
        deadline=time.monotonic()+180
        while time.monotonic()<deadline and not finished():time.sleep(5)
        complete=finished()
        summary=read(RUN/'summary.json') if complete else {}
        accepted=summary.get('accepted') if complete else None
        result['training']=summary
        result['note']=('Ночной этап завершён.' if complete else 'Нет подтверждения завершения ночного этапа. Использован доступный снимок, если он найден.')
        result['note']+=f' Отбор при обучении прошёл шаг {accepted}.' if accepted is not None else ' Подтверждённого кандидата для установки нет.'
        if (RUN/'resume.json').exists():
            rc=read(RUN/'resume.json')
            if complete and rc['progress']!=summary['progress']:result['note']+=' Последняя запись не совпадает с итоговой сводкой.'
            if not rc['metrics'].get('skills'):result['note']+=' Снимок мог быть записан до ночного этапа.'
        publish()
        m=MoteGPT(load_base('cuda'))
        load_delta(m,DELTA_PATH)
        m.mem.cuda()
        torch.manual_seed(20261219)
        baseline,info=run_tests(m,'before',folder,result['errors'])
        result['models']['before']=dict(info,base=BASE_SHA,delta=DELTA_SHA)
        publish()
        for tag in ('resume','best'):
            if tag=='best' and (accepted is None or result['models'].get('resume',{}).get('step')==accepted):continue
            try:
                info=load_after(m,tag)
                if tag=='best' and info['step']!=accepted:raise ValueError('Unconfirmed best checkpoint')
                after,metrics=run_tests(m,tag,folder,result['errors'])
                result['models'][tag]=dict(info,**metrics)
                result['tables'][tag]=paired(baseline,after)
            except Exception as error:
                traceback.print_exc()
                result['errors'].append(f'{tag} — {error}')
            publish()
        result['status']='Проверка завершена.' if not result['errors'] else 'Неполный результат. '+' '.join(result['errors'])
        publish()
        return int(bool(result['errors']))
    except Exception as error:
        result['errors'].append(str(error))
        result['status']=f'Проверку не удалось завершить. {error}'
        publish()
        raise

if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    if OUT.resolve()!=OUT:raise ValueError('Unsafe output path')
    with (OUT/'evaluation.log').open('a',encoding='utf8',buffering=1) as log:
        sys.stdout=sys.stderr=log
        print(dt.datetime.now(),'begin',flush=True)
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        try:
            rc=main(OUT)
            print(dt.datetime.now(),'exit',rc)
            sys.exit(rc)
        except Exception:
            traceback.print_exc()
            sys.exit(1)
        finally:ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)

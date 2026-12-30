"""Single-request MoteGPT latency benchmark, matching chat.py's fixed two passes."""
import gc
import hashlib
import statistics
import time
import datetime
import torch
from architecture import TOKEN, prompt
from v2.incremental import RequestKV

LENGTHS=(64,256,512,1024,1536,2000)
OUTPUT=48
TRIALS=5
MIB=1024**2

def make_input(length):
    suffix=prompt('Какой номер у синего заказа?')[1:]
    header=[30000,30002]
    tail=TOKEN.encode(' У синего заказа номер 417.').ids+[7376]+suffix
    filler=TOKEN.encode(' Список заказов за неделю. На складе есть книги, бумага и карандаши.').ids
    n=length-len(header)-len(tail)
    if n<0:raise ValueError('Prompt too short')
    return header+(filler*(1+n//len(filler)))[:n]+tail

@torch.inference_mode()
def generate(m,seq,cached,count=OUTPUT):
    if count<2 or len(seq)+count>2048:raise ValueError('Unsupported generation length')
    device=m.base.embed.weight.device
    cuda=device.type=='cuda'
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        idle=torch.cuda.memory_allocated()
    start=time.perf_counter()
    x=torch.tensor([seq],device=device,dtype=torch.long)
    cache=RequestKV(m,2,len(seq)+count) if cached else None
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=cuda):
        for i in range(count):
            h=(cache.step(x) if cached else m(x,2)[0])[:,-1]
            y=m.head(h).argmax(-1)[:,None]
            token=int(y.item())  # synchronize at the same point as the CLI
            if i==0:
                first=time.perf_counter()
                first_id=token
            if i+1<count:x=y if cached else torch.cat((x,y),1)
        end=time.perf_counter()
    row=dict(first_id=first_id,ttft_ms=1000*(first-start),tps=(count-1)/(end-first),
             elapsed_ms=1000*(end-start))
    if cuda:
        peak=torch.cuda.max_memory_allocated()
        row.update(idle_mib=idle/MIB,peak_mib=peak/MIB,extra_mib=(peak-idle)/MIB,
                   reserved_mib=torch.cuda.max_memory_reserved()/MIB)
    return row

def profile(m,tag):
    m.eval()
    points=[]
    for length in LENGTHS:
        seq=make_input(length)
        for cached in (False,True):
            gc.collect()
            torch.cuda.empty_cache()
            samples=[]
            for j in range(TRIALS+1):
                row=generate(m,seq,cached)
                if j:samples.append(row)
                # Keep the card cooler between requests without inflating measured latency.
                if datetime.datetime.now().hour<12:
                    time.sleep(row['elapsed_ms']*.0015)
            point=dict(length=length,cache=cached,samples=samples,
                       input_sha=hashlib.sha256(str(seq).encode()).hexdigest())
            for key in ('ttft_ms','tps','elapsed_ms','idle_mib','peak_mib','extra_mib','reserved_mib'):
                aggregate=max if key in ('peak_mib','reserved_mib','extra_mib') else statistics.median
                point[key]=aggregate(s[key] for s in samples)
            points.append(point)
            print(datetime.datetime.now(),tag,'generation',length,cached,point['tps'],flush=True)
    return dict(gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),cuda=torch.version.cuda,
                output=OUTPUT,repeats=TRIALS,points=points)

def tables(before,after):
    if not before or not after:return ['Замеры скорости неполны. Подробности в журнале.','']
    lines=['### Генерация на '+before['gpu'],'']
    for cached in (False,True):
        lines.extend(['#### '+('С KV-кешем' if cached else 'Без KV-кеша · обычный чат'),'',
                      '| Вход | Ток/с до → после | Δ скорости | Первый токен, мс до → после | Δ, мс | Пик, МиБ до → после | Δ, МиБ |',
                      '|---:|---:|---:|---:|---:|---:|---:|'])
        for a,b in zip(before['points'],after['points'],strict=True):
            if a['cache']!=cached:continue
            if (a['input_sha'],a['cache'])!=(b['input_sha'],b['cache']):raise ValueError('Inputs differ')
            lines.append(f"| {a['length']} | {a['tps']:.1f} → {b['tps']:.1f} | {100*(b['tps']/a['tps']-1):+.1f}% | {a['ttft_ms']:.1f} → {b['ttft_ms']:.1f} | {b['ttft_ms']-a['ttft_ms']:+.1f} | {a['peak_mib']:.1f} → {b['peak_mib']:.1f} | {b['peak_mib']-a['peak_mib']:+.1f} |")
        lines.append('')
    lines.extend(['Один запрос, два прохода, BF16, один прогрев и пять замеров для каждой длины и режима. Для одинакового объёма работы выполняются 48 шагов даже после стоп-токена. Контекст 2000 плюс 48 позиций заполняет окно 2048.',
         'Первый токен измерен с момента передачи готовых идентификаторов на GPU до получения первого идентификатора на CPU. Загрузка модели, токенизация и интерфейс исключены. Скорость по следующим 47 токенам. Показаны медианы времени и скорости, паузы между запросами исключены.',
         'VRAM — максимальная выделенная тензорам PyTorch память с весами модели. Память драйвера и других процессов исключена. В JSON также есть резерв, прирост сверх загруженной модели и все отдельные прогоны. Малые различия могут быть шумом измерений.',''])
    return lines

"""Reproducible local V1/V2/V2.5 inference comparison; no writes unless requested."""
import argparse
from collections import defaultdict
from contextlib import nullcontext
import json
from pathlib import Path
import platform
import random
import re
import statistics
import subprocess
import sys
import time

import torch

from checkpoint_contract import BASE_PATH, BASE_PROFILE, BASE_SHA, DELTA_PATH, DELTA_SHA, checked_load, check_config, validate_tensors
from model import ModelConfig,Nano1M
from v2.incremental import RequestKV as V2KV
from v25.architecture import Engine25,Profile,STOP,TOKEN,load_reviewed,prompt

ROOT=Path(__file__).resolve().parent.parent
NAMES=("v1_chat100","v2_reference","v2_kv","v25_portable","v25_fast")
LENGTHS=(32,128,384,768,1536,1984)


def fixtures():
    # Fixed neutral synthetic prompts; no project train, test or user data.
    common=[
      ("What colour is the mug? Answer in one word.","The red mug is on the table.","red"),
      ("Какого цвета шар? Ответь одним словом.","На столе лежит синий шар.","синий"),
      ("What is the name of the town?","The town is called Cedar.","cedar"),
      ("Как зовут кота? Назови только имя.","Собаку зовут Рекс. Кота зовут Барсик.","барсик"),
      ("What is the total of 17 and 25? Only the number.","","42"),
      ("Чему равно 12 + 19? Ответь только числом.","","31"),
      ("What is 8 times 9? Only the number.","","72"),
      ("Сколько будет 56 минус 29? Только число.","","27"),
      ("What fruit was mentioned? One word.","On the counter there is a pear.","pear"),
      ("Что лежит на полке? Назови предмет.","Пустая коробка стоит на полу. На полке лежит тетрадь.","тетрадь"),
      ("Name the month that follows June. One word.","","july"),
      ("Какой день идёт после среды? Одно слово.","","четверг"),
      ("Copy exactly: maple.","","maple"),
      ("Повтори только слово: берёза.","","берёза"),
      ("How many pencils are on the desk? Only the number.","On the desk there are six pencils and four erasers.","6"),
      ("Сколько чашек на столе? Только число.","На столе стоят две чашки и пять тарелок.","2"),
      ("What is the string after Reference?","Reference: LIME42.","lime42"),
      ("Какой город указан в журнале?","Журнал: город Томск, дата 15 мая, номер 27.","томск"),
      ("If both badges are green, answer yes. Are they both green?","One is green and the other is blue.","no"),
      ("Есть ли ключ на полке? Ответь да или нет.","Ключ лежит в другом шкафу. Полка пуста.","нет"),
      ("Do all three lights work? Answer yes or no.","The first and second lights work. The third light is broken.","no"),
      ("Какого цвета дверь? Одно слово.","Дверь во дворе жёлтая. Окно синее.","жёлтая"),
      ("What is the largest of 7, 15 and 12? Only the number.","","15"),
      ("Какое из чисел 14, 9 и 17 больше? Только число.","","17"),
    ]
    paragraphs=["A small boat is tied to the pier. No label is printed on the deck.",
                "A notebook lies on the bench under the willow; it is closed.",
                "Several clouds passed north of the hill before midday.",
                "The stone path leads to a gate; the side door is locked."]
    long=[]
    for n in (36,66,100):
        filler=" ".join(paragraphs[i%len(paragraphs)] for i in range(n))
        long.append(("What is the locker code? Only the code.",
                     filler[:len(filler)//2]+" The locker code is RIV29. "+filler[len(filler)//2:],"riv29"))
    return common,long


def normalize(s):
    return s.strip().casefold().replace("ё","е").strip(" .!?,:;\"'«»")


def summary(values):
    a=sorted(values)
    return {"median":statistics.median(a),"p10":a[round(.10*(len(a)-1))],"p90":a[round(.90*(len(a)-1))]}


def actual_weights(model):
    return {"parameters":sum(p.numel() for p in model.parameters()),
            "resident_tensors_bytes":sum(t.numel()*t.element_size() for t in list(model.parameters())+list(model.buffers()))}


def same_signature(device):
    ck=checked_load(BASE_PATH,root=ROOT/"runs",sha256=BASE_SHA)
    cfg=check_config(ck.get("config"),{BASE_PROFILE})
    v1=Nano1M(ModelConfig(**cfg))
    validate_tensors(ck["model"],v1.state_dict(),validate_values=False)
    v1.load_state_dict(ck["model"],strict=True)
    return v1.to(device).requires_grad_(False).eval()


class Harness:
    def __init__(self,device):
        self.device=device
        self.v1=same_signature(device);self.v2=load_reviewed(device)
        self.portable=Engine25(self.v2,Profile.portable())
        self.fast=Engine25(self.v2,Profile())

    def sync(self):
        if self.device.type=="cuda":torch.cuda.synchronize(self.device)

    def phase(self,name,seq,n,greedy_stop=False):
        d=self.device
        engine={"v25_fast":self.fast,"v25_portable":self.portable}.get(name)
        self.sync()
        baseline=torch.cuda.memory_allocated(d) if d.type=="cuda" else None
        if d.type=="cuda":torch.cuda.reset_peak_memory_stats(d)
        started=time.perf_counter()
        seq_tensor=torch.tensor([seq],device=d,dtype=torch.long)
        state=old=None
        if name=="v1_chat100":
            old={"layers":[{"k":None,"v":None} for _ in self.v1.blocks],"prev_emb":None}
        elif name=="v2_kv":
            state=V2KV(self.v2,2,len(seq)+n)
        elif engine:
            state,seq_tensor=engine.begin(seq,n,2)
        prefix=seq_tensor
        ids=seq_tensor
        result=[]
        ttft=None
        with torch.inference_mode(),(torch.autocast("cuda",dtype=torch.bfloat16) if d.type=="cuda" else nullcontext()):
            for i in range(n):
                if name=="v1_chat100":
                    logits=self.v1(ids,cache=old,pos=0 if not i else len(seq)+i-1)[0][:,-1]
                elif state:
                    logits=self.v2.head(state.step(ids)[:,-1])
                else:
                    logits=self.v2.head(self.v2(prefix,2)[0][:,-1])
                nxt=logits.argmax(-1)[:,None]; token=int(nxt.item())
                if not i:
                    self.sync()
                    ttft=time.perf_counter()-started
                if greedy_stop and token in STOP:break
                result.append(token)
                if name=="v2_reference" and i+1<n:prefix=torch.cat((prefix,nxt),dim=1)
                ids=nxt
        self.sync();elapsed=time.perf_counter()-started
        live_cache=(state.permanent_cache_bytes if engine else
                    sum(t.numel()*t.element_size() for tensors in state.slots.values() for t in tensors) if state else
                    sum(layer[k].numel()*layer[k].element_size() for layer in old["layers"] for k in ("k","v")) if old else 0)
        peak=(torch.cuda.max_memory_allocated(d)-baseline) if d.type=="cuda" else None
        return {"ttft_ms":ttft*1000,"prefill_tok_s":len(seq)/ttft,
                "decode_tok_s":((n-1)/max(elapsed-ttft,1e-9)) if not greedy_stop and n>1 else None,
                "total_ms":elapsed*1000,"peak_request_cuda_bytes":peak,"live_kv_bytes":live_cache,
                "native_attention_calls":state.native_steps if engine else None,
                "native_fallbacks":state.gqa_fallbacks if engine else None,"tokens":result}


def synthetic(length,seed):
    strings=("The willow overlooks a blue pond; a narrow path leads between the trees.",
             "A cotton ribbon lies beside a ceramic bowl and a book on the shelf.",
             "Under the bridge the slow river curves past the quiet village.")
    t=TOKEN.encode(strings[seed%len(strings)]).ids
    return [30000,7375]+(t*((length+len(t))//len(t)))[:length-4]+[7376,7374]


def cold_process(repeats,modes=None):
    q="What is the colour of the mug?"
    c="The red mug is on the table."
    paths={"v1_chat100":[str(ROOT/"runs/context_v1/assistant_local.py"),"--raw"],
           "v2_reference":[str(ROOT/"v2/chat.py")],
           "v25_portable":["-m","v25.cli"],
           "v25_fast":["-m","v25.cli","--experimental-kernels"]}
    result={}
    for mode,head in paths.items():
        if modes is not None and mode not in modes:continue
        results=[]
        for _ in range(repeats):
            t=time.perf_counter()
            ps=subprocess.run([sys.executable,"-B",*head,"--prompt",q,"--context",c],cwd=ROOT,
                              capture_output=True,text=True,encoding="utf-8",timeout=80,check=False)
            results.append({"process_ms":(time.perf_counter()-t)*1000,"exit":ps.returncode,
                            "answer":ps.stdout.strip() if ps.returncode==0 else None})
        result[mode]=results
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repeats",type=int,default=5)
    p.add_argument("--decode",type=int,default=16)
    p.add_argument("--cold",type=int,default=2)
    p.add_argument("--out",type=Path,help="write a new JSON file in the v25 directory")
    a=p.parse_args()
    if not (1<=a.repeats<=9 and 4<=a.decode<=32 and 0<=a.cold<=3):p.error("Repeat/decode limits exceeded")
    if a.out:
        out=a.out.resolve()
        if out.parent!=ROOT/"v25" or out.suffix!=".json" or out.exists():p.error("Choose a new v25/*.json file")
    torch.set_num_threads(4)
    torch.manual_seed(88064)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    timings=cold_process(a.cold) if a.cold else {}
    if any(x["exit"] for v in timings.values() for x in v):
        print("At least one cold launch failed; raw receipt records the exit.",file=sys.stderr)
    h=Harness(device)
    for mode in NAMES:
        h.phase(mode,synthetic(128,0),8)
    raw=[]
    for n in LENGTHS:
        modes=[m for m in NAMES if m!="v1_chat100" or n+a.decode<=512]
        order=random.Random(919+n)
        for i in range(a.repeats):
            plan=modes[:];order.shuffle(plan)
            seq=synthetic(n,i)
            for mode in plan:
                row=h.phase(mode,seq,a.decode)
                raw.append(dict(mode=mode,length=n,repeat=i,**row))
        print("Length",n,"complete",flush=True)
    performance={}
    for n in LENGTHS:
        performance[str(n)]={}
        for mode in NAMES:
            sub=[x for x in raw if x["length"]==n and x["mode"]==mode]
            if not sub:continue
            perf={k:summary([x[k] for x in sub]) for k in ("ttft_ms","prefill_tok_s","decode_tok_s","total_ms","live_kv_bytes")}
            if device.type=="cuda":perf["peak_request_cuda_bytes"]=summary([x["peak_request_cuda_bytes"] for x in sub])
            perf["native_attention_calls"]=sum(x["native_attention_calls"] or 0 for x in sub)
            perf["native_fallbacks"]=sum(x["native_fallbacks"] or 0 for x in sub)
            performance[str(n)][mode]=perf
    common,long=fixtures()
    qa=[]
    for i,(q,c,gold) in enumerate(common+long):
        seq=prompt(q,c)
        if len(seq)+16>2048:raise ValueError('Benchmark fixture exceeds the window')
        full={}
        for mode in NAMES:
            if mode=="v1_chat100" and len(seq)+16>512:continue
            y=h.phase(mode,seq,16,True)["tokens"]
            text=TOKEN.decode(y).strip()
            z=normalize(text);g=normalize(gold)
            full[mode]={"answer":text,"greedy_tokens":y,"exact":z==g,"word_hit":bool(re.search(r"\b"+re.escape(g)+r"\b",z))}
        qa.append({"id":i+1,"group":"shared" if i<len(common) else "long","question":q,"gold":gold,"input_tokens":len(seq),"models":full})
    scores={}
    for group in ("shared","long"):
        cases=[x["models"] for x in qa if x["group"]==group]
        scores[group]={}
        for mode in NAMES:
            subset=[x[mode] for x in cases if mode in x]
            if not subset:continue
            both=[(x[mode],x["v2_reference"]) for x in cases if mode in x]
            scores[group][mode]={"n":len(subset),"exact":sum(x["exact"] for x in subset),
                "word_hit":sum(x["word_hit"] for x in subset),
                "same_raw_tokens_as_v2_reference":sum(x["greedy_tokens"]==y["greedy_tokens"] for x,y in both)}
    out_data={"protocol":{"passes_v2_family":2,"requested_decode_tokens_for_speed":a.decode,"timing_repeats":a.repeats,
              "warmup_per_mode":1,"clock":"synchronized wall-clock; greedy; timed speed continues after stop to keep length fixed",
              "ttft":"first argmax, including per-request KV setup and Python/GPU dispatch; model already resident",
              "cold":"new OS process to exit and response; warm filesystem/driver possible; file load/import/GPU transfer included",
              "baseline":"V1 original 512 model shape, native incremental torch path; deterministic CLI tools not used",
              "prompts":"speed: fixed public-synthetic token text; quality: 24 shared and 3 non-shared cases, bounded greedy output",
              "memory":"live KV tensor bytes and peak CUDA allocation over resident models/bank; excludes driver, reserved memory and other processes"},
              "hardware":{"gpu":torch.cuda.get_device_name(device) if device.type=="cuda" else None,
                          "gpu_bytes":torch.cuda.get_device_properties(device).total_memory if device.type=="cuda" else None,
                          "os":platform.platform(),"torch":str(torch.__version__),"cuda":torch.version.cuda,"device":str(device)},
              "resident":{"v1":actual_weights(h.v1),"v2_family":actual_weights(h.v2),
                          "v25_extra_packed_expert_bytes":h.fast.bank.nbytes if h.fast.bank else 0},
              "cold":timings,"performance":performance,"quality":scores,"raw_speed_trials":raw,"raw_quality_trials":qa}
    if a.out:
        with out.open("x",encoding="utf8") as f:json.dump(out_data,f,ensure_ascii=False,indent=2)
    print(json.dumps({"hardware":out_data["hardware"],"quality":scores,"resident":out_data["resident"]},ensure_ascii=False,indent=2))

if __name__=="__main__":main()

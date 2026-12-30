"""Bounded lexical retrieval with disjoint excerpts, not extended attention."""
import heapq
import re

def terms(text):
    return {w.casefold() for w in re.findall(r"\w+",text) if len(w)>2}

def search(chunks,question,tok,capacity=1048576,chunk=120):
    if type(question) is not str or len(question)>16000:
        raise ValueError("Некорректная длина вопроса")
    if type(capacity) is not int or not 1<=capacity<=1048576 or type(chunk) is not int or not 48<=chunk<=512:
        raise ValueError("Некорректные параметры поиска")
    query=terms(question)
    if not query:return 0,[]
    reserved={7374,7375,7376,30000,30001,30002}
    best=[]; total=offset=characters=0; buffer=[]

    def rank(window):
        text=tok.decode(window)
        score=len(query & terms(text))
        if score:
            item=(score,-offset,text)
            if len(best)<4:heapq.heappush(best,item)
            else:heapq.heappushpop(best,item)

    def consume(ids):
        nonlocal total,offset
        if any(i in reserved for i in ids):
            raise ValueError("Документ содержит недопустимый служебный токен")
        total+=len(ids)
        if total>capacity:raise ValueError("Документ превышает лимит токенов")
        buffer.extend(ids)
        stepped=0
        while stepped+chunk<=len(buffer):
            rank(buffer[stepped:stepped+chunk])
            stepped+=chunk
            offset+=chunk
        if stepped:del buffer[:stepped]

    tail=""
    for part in chunks:
        if type(part) is not str:raise ValueError("Документ должен быть текстом")
        characters+=len(part)
        if len(part)>65536 or characters>6*1024**2:raise ValueError("Документ превышает лимит размера")
        merged=tail+part
        split=max(merged.rfind(" "),merged.rfind("\n"),merged.rfind("\t"))
        if split>len(merged)-512 and split>=0:ready,tail=merged[:split+1],merged[split+1:]
        else:ready,tail=merged,""
        if ready:consume(tok.encode(ready).ids)
    if tail:consume(tok.encode(tail).ids)
    if buffer:rank(buffer)
    return total,[(-pos,text) for _,pos,text in sorted(best,reverse=True)]

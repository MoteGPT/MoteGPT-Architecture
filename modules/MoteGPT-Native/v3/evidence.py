"""Auditable evidence lookup for one user-selected local document.

No indexing other paths, following embedded links, downloading or executing content.
"""
from collections import Counter
from dataclasses import dataclass
from math import log1p
from pathlib import Path
import re
import stat
from unicodedata import normalize

MAX_BYTES=6*1024**2
CONTROL=re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u202a-\u202e\u2066-\u2069]')
WORDS=re.compile(r'[^\W_]+(?:[-_][^\W_]+)*',re.UNICODE)
ID=re.compile(r'(?<![\w-])(?=[\w-]{1,48}(?![\w-]))(?=[\w-]*\d)[\w]+(?:[-_][\w]+)*(?![\w-])')
FIELD=re.compile(r'(?<!\w)(код|номер|индекс|балл|значение|code|pin|value|score|zip|id|status|статус)\b\s*(?:(?:равен|is)\s+|[:=№#]\s*)?([\w-]{1,48})(?![\w-])',re.I)
ALIAS={'код':'code','значение':'value','индекс':'zip','балл':'score','статус':'status'}
STOP=set('в во я и на для у укажи или найди как какой какая какое каков что это по только the of to an is in what which find please a and for'.split())

def clean(text):
    return normalize('NFC',text).casefold().replace('ё','е')

def words(text):
    return [w for w in WORDS.findall(clean(text)) if w not in STOP]

def read_file(path):
    path=Path(path).expanduser()
    if not path.is_file() or path.is_symlink() or not stat.S_ISREG(path.stat().st_mode):
        raise ValueError('Нужен обычный локальный файл UTF-8.')
    with path.open('rb') as f:raw=f.read(MAX_BYTES+1)
    if len(raw)>MAX_BYTES:raise ValueError('Файл больше 6 МиБ.')
    text=raw.decode('utf-8-sig')
    if CONTROL.search(text):raise ValueError('Неподдерживаемые управляющие символы.')
    return text

@dataclass(frozen=True)
class Hit:
    line:int
    text:str
    score:float=0.

@dataclass(frozen=True)
class Finding:
    status:str
    value:str
    sources:tuple

def field_name(word):
    return ALIAS.get(word,word)

def records(text):
    # A row, or "Ticket 123. Code 456." within a row, is a record.
    # Split between consecutive records, never join evidence across rows.
    for i,line in enumerate(text.splitlines(),1):
        for row in re.split(r'(?<=[.!?;])\s+(?!(?:код|номер|индекс|балл|значение|code|pin|value|score|zip|id|status|статус)\b)',line,flags=re.I):
            row=row.strip()
            if row and len(row)<=1024:yield i,row

class Document:
    def __init__(self,text):
        if not isinstance(text,str) or len(text.encode('utf8'))>MAX_BYTES or CONTROL.search(text):
            raise ValueError('Некорректный документ.')
        self.text=text
        self.chunks=[]
        self.df=Counter()
        self.by_id={}
        for ln,row in records(text):
            if len(self.by_id)>=150000:raise ValueError('Слишком много ID.')
            if len(row)>512:continue
            for key in set(ID.findall(clean(row))):
                self.by_id.setdefault(key,[]).append((ln,row))
        for ln,line in enumerate(text.splitlines(),1):
            # Overlap windows inside long lines. Preserve original line numbers.
            for j in range(0,len(line),448):
                span=line[j:j+560].strip()
                terms=Counter(words(span))
                if not terms:continue
                if len(self.chunks)>=30000:raise ValueError('Более 30000 непустых фрагментов.')
                self.chunks.append((Hit(ln,span),terms,sum(terms.values())))
                self.df.update(terms.keys())
                if j+560>=len(line):break
        self.avg=sum(z[2] for z in self.chunks)/max(1,len(self.chunks))

    def search(self,question,k=4):
        if not 0<len(question.strip())<=16000 or not 1<=k<=8:raise ValueError('Вопрос или число результатов вне диапазона.')
        terms=set(words(question))
        query_ids=set(ID.findall(clean(question)))
        hits=[]
        n=len(self.chunks)
        for hit,freq,size in self.chunks:
            common=terms.intersection(freq)
            if not common:continue
            if query_ids and not query_ids.issubset(freq):continue
            weight=1.2*(.25+.75*size/self.avg)
            score=sum(log1p((n-self.df[t]+.5)/(self.df[t]+.5))*2.2*freq[t]/(freq[t]+weight) for t in sorted(common))
            hits.append(Hit(hit.line,hit.text,score))
        return sorted(hits,key=lambda h:(-h.score,h.line))[:k]

    def lookup(self,question):
        if not 0<len(question.strip())<=16000:raise ValueError('Нужен короткий запрос.')
        keys=set(ID.findall(clean(question)))
        fields={field_name(t) for t in words(question) if t in set('код номер индекс балл значение code pin value score zip status статус'.split())}
        if len(keys)!=1 or len(fields)!=1:return Finding('unsupported','',())
        key=keys.pop()
        field=fields.pop()
        answers={}
        unclear=[]
        for ln,row in self.by_id.get(key,[]):
            matches=list(FIELD.finditer(row))
            # The requested number must identify the record, not another field's value.
            if any(clean(m.group(2))==key and clean(m.group(1)) not in ('id','номер') for m in matches):continue
            found=[m for m in matches if field_name(clean(m.group(1)))==field]
            if not found:continue
            unknown=set(ID.findall(clean(row)))-{clean(m.group(2)) for m in matches}-{key}
            if unknown or len(found)!=1 or len(key)<2:
                unclear.append(Hit(ln,row))
                continue
            match=found[0]
            value=match.group(2)
            if match.start()<=clean(row).find(key) or not any(ch.isdigit() for ch in value):
                unclear.append(Hit(ln,row))
                continue
            answers.setdefault(value,Hit(ln,row))
        if unclear or len(answers)>1:
            return Finding('ambiguous','',tuple((list(answers.values())+unclear)[:4]))
        if answers:
            value,hit=next(iter(answers.items()))
            return Finding('verified',value,(hit,))
        return Finding('missing','',())

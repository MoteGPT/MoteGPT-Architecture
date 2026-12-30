"""Reproducible fictional grounding records, independent parser and train-only sampler."""
from dataclasses import dataclass
import argparse,copy,hashlib,json,os,random,re
from pathlib import Path
from . import base as frozen,state_mix,counterfactual
from .atomic import json_state
from data_contract import TOKENIZER_SHA,SPECIAL,VOCAB,validate_example,prepared

SCHEMA="nexus-grounded-record-v2"
RECIPE="grounded-budget-v2"
V3_RECIPE="grounded-budget-v3"
V3_SCHEMA="nexus-grounded-record-v3"
RECIPES=(RECIPE,V3_RECIPE)
V4_RECIPE=state_mix.RECIPE
SAMPLER_RECIPES=RECIPES+(V4_RECIPE,)
RECORD_SCHEMAS={RECIPE:SCHEMA,V3_RECIPE:V3_SCHEMA}
# N5's pinned full source hash. N6 only adds optional loss-label collection;
# data generation, width decisions, state schema and ordering stay identical.
N5_GENERATOR_SHA="51bba2a4d339e68b67cfe827e779cb5ca6834bd583cdaec4fa313729ea60ae60"
N6_GENERATOR_SHA="e651e153c510f61ea33e9cd872a54c933e5ba1bb4538f4368a7e0a1dd763690f"
N7_N8_GENERATOR_SHA="b0856926ed5bde362b4937f0f9b5b33c76aeb3609bcb56cb343ec23b0f120035"
N9_GENERATOR_SHA="eb1e8952b337c504022a53775abae0573e2f440f5d40d73a6aa5575397445280"
N9_MIXER_SHA="9c6e42596a1be11c76bd2d997961974cd5571c73d9296d02116fe5759ce16d09"
V2_COMPATIBLE_GENERATORS=(N5_GENERATOR_SHA,N6_GENERATOR_SHA,N7_N8_GENERATOR_SHA,N9_GENERATOR_SHA)
V3_COMPATIBLE_GENERATORS=(N7_N8_GENERATOR_SHA,N9_GENERATOR_SHA)
HOME=Path(__file__).resolve().parent
TRAIN=frozen.ROOT/"continuation_data"/"v2-sft"
TASKS=("extract","compose","absent","conflict-resolved","conflict-unresolved")
# Paired present/absent and resolved/equal-version conflict variants remain
# within the same namespace and scenario group before locale/template choice.
TASK_CYCLE=("extract","absent","compose","extract","conflict-resolved","compose",
            "extract","absent","extract","conflict-unresolved")
PAIR_ANCHOR={1:0,7:6,9:4}
LANGS=("en","ru")
DOMAINS={"train":("ticket","stock","guide"),"qa_only":("memo","registry")}
LABELS={"ticket":("Ticket","Заявка"),"stock":("Stock record","Складская запись"),
 "guide":("Manual","Инструкция"),"memo":("Memo","Записка"),"registry":("Register","Реестр")}
KEY=r"[A-Z0-9-]{5,40}"
VALUE=r"[a-z0-9-]{5,25}"
DOC=r"D[A-Z0-9-]{3,48}"
LONG=1024
LONG_SHARE=25
LIMIT=8192


def canonical(obj):
    return json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode("utf-8")


def digest(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()


def file_sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def b36(n):
    if n<0:raise ValueError("Negative scenario")
    chars="0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";result=""
    while n:
        n,r=divmod(n,36);result=chars[r]+result
    return result or "0"


def scenario_anchor(index):
    slot=index%len(TASK_CYCLE)
    return index-slot+PAIR_ANCHOR.get(slot,slot)


def scenario_lang(index):
    anchor=scenario_anchor(index)
    return LANGS[(anchor+anchor//len(TASK_CYCLE))%2]


def namespace(scenario,split):
    # Visible IDs must not leak the numeric scenario/task-cycle index.
    role="TR" if split=="train" else "QA"
    def opaque(kind,n):
        return hashlib.sha256(f"{scenario}:{kind}".encode()).hexdigest()[:n].upper()
    return role+opaque("entity-space",8)+"-", "D"+role+opaque("document-space",6)+"-"


def words(lang):
    if lang=="en":return "code","version","link","UNKNOWN","CONFLICT"
    if lang=="ru":return "код","версия","ссылка","НЕИЗВЕСТНО","КОНФЛИКТ"
    raise ValueError("Unknown language")


def forms(lang,recipe=RECIPE):
    if recipe not in RECIPES:raise ValueError("Unknown curriculum recipe")
    if lang=="en":
        result={
            "extract":("Use only the documents. Give the code for ",". If missing, answer UNKNOWN. Exact code only."),
            "compose":("Use only the documents. Follow the link from "," and give the linked code. If missing, answer UNKNOWN."),
            "conflict-resolved":("Use only the documents. Give the code in the highest version of ",". Exact code only."),
            "conflict-unresolved":("Use only the documents. Compare equal-version codes for ",". If conflicting, write CONFLICT: [document]=code; [document]=code, sorted by document ID.")}
        if recipe==V3_RECIPE:
            del result["conflict-resolved"],result["conflict-unresolved"]
            result["conflict-latest"]=("Use only the documents. Find the code in the highest version of ",". If highest versions disagree, write CONFLICT: [document]=code; [document]=code, sorted by document ID; otherwise only the code.")
        return result
    if lang=="ru":
        result={
            "extract":("Только по документам. Укажи код записи ",". Если нет, ответь НЕИЗВЕСТНО. Только точный код."),
            "compose":("Только по документам. Перейди по ссылке из записи "," и укажи код связанной записи. Если нет, ответь НЕИЗВЕСТНО."),
            "conflict-resolved":("Только по документам. Укажи код последней версии записи ",". Только точный код."),
            "conflict-unresolved":("Только по документам. Сравни коды одинаковых версий записи ",". При конфликте: КОНФЛИКТ: [документ]=код; [документ]=код, в порядке ID документов.")}
        if recipe==V3_RECIPE:
            del result["conflict-resolved"],result["conflict-unresolved"]
            result["conflict-latest"]=("Только по документам. Найди код последней версии записи ",". Если коды последней версии различаются: КОНФЛИКТ: [документ]=код; [документ]=код, в порядке ID документов; иначе только код.")
        return result
    raise ValueError("Unknown language")


def parse_docs(docs,lang,domain):
    if type(docs) is not list or not 1<=len(docs)<=256:
        raise ValueError("Invalid source document list")
    label=LABELS[domain][LANGS.index(lang)]
    code,version,link,_,_=words(lang)
    prefix=re.escape(label)+r" (?P<entity>"+KEY+r"); "
    codepat=re.compile(prefix+re.escape(code)+r"=(?P<value>"+VALUE+r"); "+re.escape(version)+r"=(?P<version>[1-9][0-9]{0,2})\.")
    linkpat=re.compile(prefix+re.escape(link)+r"=(?P<ref>"+KEY+r")\.")
    result=[];seen=set()
    for doc in docs:
        if type(doc) is not dict or set(doc)!={"doc_id","text"} or type(doc["doc_id"]) is not str or not re.fullmatch(DOC,doc["doc_id"]) or doc["doc_id"] in seen or type(doc["text"]) is not str:
            raise ValueError("Malformed/duplicate source document")
        seen.add(doc["doc_id"])
        match=codepat.fullmatch(doc["text"])
        if match:result.append((doc["doc_id"],"code",match))
        else:
            match=linkpat.fullmatch(doc["text"])
            if not match:raise ValueError("Unparseable source document")
            result.append((doc["doc_id"],"link",match))
    return result


def span(row,name):
    a,b=row[2].span(name)
    return dict(doc_id=row[0],char_start=a,char_end=b)


def solve(docs,question,lang,domain,recipe=RECIPE):
    """Derive answer/status/evidence from source text, never supplied gold."""
    parsed=parse_docs(docs,lang,domain);matches=[]
    for kind,(prefix,suffix) in forms(lang,recipe).items():
        m=re.fullmatch(re.escape(prefix)+r"("+KEY+r")"+re.escape(suffix),question)
        if m:matches.append((kind,m.group(1)))
    if len(matches)!=1:raise ValueError("Unsupported/malformed grounded question")
    kind,key=matches[0]
    _,_,_,unknown,conflict=words(lang)
    def rows(entity,role):
        return [r for r in parsed if r[1]==role and r[2]["entity"]==entity]
    if kind=="extract":
        selected=rows(key,"code")
        if not selected:return "absent","absent",unknown,[]
        if len(selected)!=1:raise ValueError("Extraction has ambiguous evidence")
        return "extract","present",selected[0][2]["value"],[span(selected[0],"value")]
    if kind=="compose":
        links=rows(key,"link")
        if len(links)!=1:raise ValueError("Expected one composition link")
        selected=rows(links[0][2]["ref"],"code")
        if len(selected)!=1:raise ValueError("Expected one linked target")
        return "compose","present",selected[0][2]["value"],[span(links[0],"ref"),span(selected[0],"value")]
    selected=sorted(rows(key,"code"),key=lambda row:row[0])
    if len(selected)!=2 or selected[0][2]["value"]==selected[1][2]["value"]:
        raise ValueError("Conflict requires two disagreeing documents")
    vs=[int(r[2]["version"]) for r in selected]
    evidence=[span(r,field) for r in selected for field in ("version","value")]
    if kind=="conflict-latest":
        # Same neutral question for both variants. Only source version facts
        # distinguish a supported latest code from unresolved highest tie.
        kind="conflict-resolved" if vs[0]!=vs[1] else "conflict-unresolved"
    if kind=="conflict-resolved":
        if vs[0]==vs[1]:raise ValueError("Version conflict is not resolvable")
        return kind,"present" if recipe==V3_RECIPE else "conflict",selected[vs.index(max(vs))][2]["value"],evidence
    if vs[0]!=vs[1]:raise ValueError("Equal-version conflict has unequal versions")
    answer=conflict+": "+"; ".join("["+r[0]+"]="+r[2]["value"] for r in selected)
    return kind,"conflict",answer,evidence


def validate(record,*,expected_split=None):
    required={"schema","record_id","split","lang","family","scenario_id","task",
              "docs","question","answer","source_spans","status"}
    if type(record) is not dict or set(record)!=required or record["schema"] not in RECORD_SCHEMAS.values():
        raise ValueError("Unexpected curriculum record schema")
    recipe=V3_RECIPE if record["schema"]==V3_SCHEMA else RECIPE
    split=record["split"];lang=record["lang"];family=record["family"]
    if split not in DOMAINS or (expected_split is not None and split!=expected_split) or lang not in LANGS or family not in DOMAINS[split]:
        raise ValueError("Split/language/template namespace mismatch")
    if type(record["scenario_id"]) is not str:
        raise ValueError("Scenario split/identity mismatch")
    marker="-v3" if recipe==V3_RECIPE else ""
    match=re.fullmatch(re.escape(split+marker)+r"-([0-9a-f]{12})-([0-9]+)",record["scenario_id"])
    if match is None:raise ValueError("Scenario split/identity mismatch")
    anchor=int(match.group(2));slot=anchor%len(TASK_CYCLE)
    if scenario_anchor(anchor)!=anchor or lang!=scenario_lang(anchor) or family!=DOMAINS[split][(anchor+anchor//len(TASK_CYCLE))%len(DOMAINS[split])]:
        raise ValueError("Scenario locale/template schedule mismatch")
    root,docprefix=namespace(record["scenario_id"],split)
    if any(type(record[k]) is not str for k in ("question","answer","task","status","record_id")):
        raise ValueError("Bad textual labels")
    allowed_tasks={TASK_CYCLE[slot]}|{TASK_CYCLE[k] for k,v in PAIR_ANCHOR.items() if v==slot}
    if record["task"] not in allowed_tasks:
        raise ValueError("Record task is outside its scenario variants")
    entity_pattern=re.escape(root)+r"[A-Z2-9]{6}"
    doc_pattern=re.escape(docprefix)+r"[A-Z2-9]{6}"
    if not any(re.fullmatch(re.escape(prefix)+entity_pattern+re.escape(suffix),record["question"]) for prefix,suffix in forms(lang,recipe).values()):
        raise ValueError("Question entity is outside opaque scenario namespace")
    parsed=parse_docs(record["docs"],lang,family)
    for docid,kind,row in parsed:
        if not re.fullmatch(doc_pattern,docid) or not re.fullmatch(entity_pattern,row["entity"]) or (kind=="link" and not re.fullmatch(entity_pattern,row["ref"])):
            raise ValueError("Source entity/document is outside opaque scenario namespace")
    expected=solve(record["docs"],record["question"],lang,family,recipe)
    spans=record["source_spans"]
    if type(spans) is not list or any(type(s) is not dict or set(s)!={"doc_id","char_start","char_end"} or type(s["doc_id"]) is not str or type(s["char_start"]) is not int or type(s["char_end"]) is not int for s in spans):
        raise ValueError("Invalid source-span schema")
    if (record["task"],record["status"],record["answer"],spans)!=expected:
        raise ValueError("Curriculum gold label differs from independently parsed evidence")
    if record["record_id"]!=digest({k:v for k,v in record.items() if k!="record_id"}):
        raise ValueError("Record fingerprint mismatch")
    return record


def context_text(record):
    # No gold status, answer, task, spans or IDs beyond visible document IDs.
    return "\n".join(f"[{d['doc_id']}] {d['text']}" for d in record["docs"])


def exact_span_tokens(encoding,start,end):
    selected=[(i,a,b) for i,(a,b) in zip(encoding.ids,encoding.offsets) if a<end and b>start]
    if not selected or selected[0][1]!=start or selected[-1][2]!=end or any(a<start or b>end for _,a,b in selected):
        raise ValueError("Token boundary crosses exact evidence span")
    return [i for i,_,_ in selected]


def prepare(record,width,*,qa=False):
    validate(record,expected_split="qa_only" if qa else "train")
    context=context_text(record)
    prefix=frozen.prompt(record["question"],context)
    target_encoding=frozen.TOKEN.encode(record["answer"])
    target=target_encoding.ids
    ids=prefix+target+[7376,30001]
    if not target or any(t in SPECIAL for t in target) or len(ids)-1>width or len(ids)>LIMIT+1:
        raise ValueError("Grounded row does not fit intact")
    start=len(prefix)
    if len(ids)<=2049:validate_example(ids,start)
    elif ids[0]!=30000 or ids[start-2:start]!=[7376,7374] or ids[-2:]!=[7376,30001] or any(type(t) is not int or not 0<=t<VOCAB for t in ids):
        raise ValueError("Long grounded row framing")
    if record["task"] in ("extract","compose","conflict-resolved"):
        relevant={s["doc_id"] for s in record["source_spans"]};found=False
        for doc in record["docs"]:
            if doc["doc_id"] not in relevant or record["answer"] not in doc["text"]:continue
            data=frozen.TOKEN.encode(f"[{doc['doc_id']}] "+doc["text"]).ids
            found=found or any(data[i:i+len(target)]==target for i in range(len(data)-len(target)+1))
        if not found:raise ValueError("BPE evidence/answer alignment failed")
        context_ids=prefix[2:prefix.index(7376)]
        if not any(context_ids[i:i+len(target)]==target for i in range(len(context_ids)-len(target)+1)):
            raise ValueError("Whole context lost exact target IDs")
    if record["task"]=="conflict-unresolved":
        # Cite bracketed document IDs. The inner opaque ID and each code must
        # have exactly the same token IDs in answer and its own source doc.
        # Plain unbracketed IDs acquire a leading-space BPE token and fail.
        parsed=parse_docs(record["docs"],record["lang"],record["family"])
        source=frozen.TOKEN.encode(context)
        docs={doc["doc_id"]:doc["text"] for doc in record["docs"]}
        evidence_ids={s["doc_id"] for s in record["source_spans"]}
        for docid,kind,m in parsed:
            if docid not in evidence_ids:continue
            if kind!="code":raise ValueError("Conflict citation must refer to a code document")
            value=m["value"]
            rendered="["+docid+"] "+docs[docid]
            off=context.index(rendered)
            answer_off=record["answer"].index("["+docid+"]="+value)
            for sa,sb,ta,tb in (
                (off+1,off+1+len(docid),answer_off+1,answer_off+1+len(docid)),
                (off+len(docid)+3+m.start("value"),off+len(docid)+3+m.end("value"),
                 answer_off+len(docid)+3,answer_off+len(docid)+3+len(value))):
                if exact_span_tokens(source,sa,sb)!=exact_span_tokens(target_encoding,ta,tb):
                    raise ValueError("Conflict citation/code BPE alignment failed")
    return ids,start


def make_record(seed,index,width,split="train",*,recipe=RECIPE):
    """Build paired fictional worlds before selecting a requested variant.

    IDs, version winner, document order and distractor occupancy are
    independently randomized from an opaque scenario. Both variants fit the
    same width with identical distractors/order; absent removes only evidence.
    """
    if recipe not in RECIPES or split not in DOMAINS or type(seed) is not int or type(index) is not int or index<0 or type(width) is not int or not 256<=width<=LIMIT:
        raise ValueError("Unsupported curriculum scenario geometry")
    seedtag=hashlib.sha256(f"{recipe}:{split}:{seed}".encode()).hexdigest()[:12]
    slot=index%len(TASK_CYCLE);anchor=scenario_anchor(index)
    scenario=f"{split}{'-v3' if recipe==V3_RECIPE else ''}-{seedtag}-{anchor}"
    lang=scenario_lang(index)
    family=DOMAINS[split][(anchor+anchor//len(TASK_CYCLE))%len(DOMAINS[split])]
    task=TASK_CYCLE[slot];anchor_slot=anchor%len(TASK_CYCLE)
    root,docprefix=namespace(scenario,split)
    label=LABELS[family][LANGS.index(lang)]
    code,version,link,unknown,conflict=words(lang)
    for attempt in range(24):
        def rng_for(name):
            h=hashlib.sha256(f"{scenario}:{attempt}:{name}".encode()).digest()
            return random.Random(int.from_bytes(h[:8],"big"))
        rng=rng_for("values");entities=rng_for("entities");ids_rng=rng_for("document-ids")
        difficulty=rng_for("occupancy");winner_rng=rng_for("version-winner")
        taken=set();used_entities=set();used_ids=set()
        def fresh(rng,prefix,used):
            for _ in range(256):
                x=prefix+"".join(rng.choices("ABCDEFGHJKLMNPQRSTUVWXYZ23456789",k=6))
                if x not in used:used.add(x);return x
            raise RuntimeError("Could not allocate opaque unique identifier")
        def key():return fresh(entities,root,used_entities)
        def identifier():return fresh(ids_rng,docprefix,used_ids)
        def value():
            for _ in range(256):
                if rng.randrange(5)==0:
                    v=rng.choice(("green","amber","silver","violet","orange","north","south","orchid","delta","alpha","white","black"))
                else:
                    v="".join(rng.choices("abcdefghjkmnpqrstuvwxyz23456789",k=rng.randint(5,9)))
                    if rng.randrange(3)==0:v+="-"+''.join(rng.choices("abcdefghjkmnpqrstuvwxyz23456789",k=3))
                if v not in taken:
                    target=frozen.TOKEN.encode(v).ids
                    src=frozen.TOKEN.encode(code+"="+v+";").ids
                    if any(src[i:i+len(target)]==target for i in range(len(src)-len(target)+1)):
                        taken.add(v);return v
            raise RuntimeError("Could not construct unique BPE-compatible fictional value")
        target_key=key()
        def record_doc(entity,v,ver,docid=None):
            return {"doc_id":identifier() if docid is None else docid,
                    "text":f"{label} {entity}; {code}={v}; {version}={ver}."}
        def link_doc(entity,ref):
            return {"doc_id":identifier(),"text":f"{label} {entity}; {link}={ref}."}
        def goldspan(doc,field,val):
            a=doc["text"].index(field+"="+str(val))+len(field)+1
            return dict(doc_id=doc["doc_id"],char_start=a,char_end=a+len(str(val)))
        def question(kind):
            form="extract" if kind=="absent" else kind
            if recipe==V3_RECIPE and kind.startswith("conflict-"):form="conflict-latest"
            prefix,suffix=forms(lang,recipe)[form]
            return prefix+target_key+suffix
        variants={}
        if anchor_slot in (0,3,6,8):
            answer=value();ver=rng.randint(1,8);d=record_doc(target_key,answer,ver)
            variants["extract"]=(question("extract"),answer,"present",[goldspan(d,code,answer)],[d])
            if anchor_slot in (0,6):
                # v2 preserves exact document removal. v3 preserves count,
                # IDs/order and version/code facts; only entity changes into
                # an unrelated opaque key, making the same code a distractor.
                irrelevant=[record_doc(key(),answer,ver,d["doc_id"])] if recipe==V3_RECIPE else []
                variants["absent"]=(question("absent"),unknown,"absent",[],irrelevant)
        elif anchor_slot in (2,5):
            ref=key();answer=value()
            d1=link_doc(target_key,ref);d2=record_doc(ref,answer,rng.randint(1,8))
            variants["compose"]=(question("compose"),answer,"present",[goldspan(d1,link,ref),goldspan(d2,code,answer)],[d1,d2])
        else:
            values=(value(),value());versions=[rng.randint(1,8)]*2
            identifiers=(identifier(),identifier())
            winner=winner_rng.randrange(2)
            if recipe==V3_RECIPE:
                # Both variants/distractors use 1..8: no unique resolved-only
                # value like v2's possible 9. Choose tied high/low independently
                # of source order; only one version changes between variants.
                lo,hi=sorted(rng.sample(range(1,9),2));tie=rng.choice((lo,hi))
                resolved=[lo,lo];resolved[winner]=hi;versions=[tie,tie]
            for variant in ("conflict-resolved","conflict-unresolved"):
                v=list(versions)
                if variant=="conflict-resolved":
                    if recipe==V3_RECIPE:v=list(resolved)
                    else:v[winner]+=1
                ev=[record_doc(target_key,z,ver,docid) for z,ver,docid in zip(values,v,identifiers)]
                by_id=sorted(zip(ev,values,v),key=lambda t:t[0]["doc_id"])
                spans=[goldspan(d,field,x) for d,z,ver in by_id for field,x in ((version,ver),(code,z))]
                answer=values[winner] if variant=="conflict-resolved" else conflict+": "+"; ".join("["+d["doc_id"]+"]="+z for d,z,_ in by_id)
                variants[variant]=(question(variant),answer,"present" if recipe==V3_RECIPE and variant=="conflict-resolved" else "conflict",spans,ev)
        # Shared distractor world. Fit the worst pair's question, answer and
        # evidence, never add extra docs only to absent/shorter variant.
        distractors=[record_doc(key(),value(),rng.randint(1,8))]
        ratio=difficulty.uniform(.57,.84)
        desired=max(1,min(224,int(width*ratio/22)))
        if width<=512:desired=min(desired,8 if width==256 else 12)
        def doc_tokens(d):
            return len(frozen.TOKEN.encode(f"[{d['doc_id']}] "+d["text"]).ids)+1
        worst=max(sum(doc_tokens(d) for d in ev)+len(frozen.TOKEN.encode(q).ids)+len(frozen.TOKEN.encode(answer).ids)+8
                  for q,answer,status,spans,ev in variants.values())
        approx=worst+doc_tokens(distractors[0])
        while len(distractors)<desired and approx<int(width*ratio):
            d=record_doc(key(),value(),rng.randint(1,8))
            distractors.append(d);approx+=doc_tokens(d)
        # One independent random priority per opaque document ID, stable if a
        # doc is removed. No placement based on task, correct ID, or anchor.
        def order(doc):
            return hashlib.sha256((scenario+":order:"+doc["doc_id"]).encode()).digest()
        for drop in range(len(distractors)):
            extra=distractors[:len(distractors)-drop];verified={}
            try:
                for variant,(q,answer,status,spans,ev) in variants.items():
                    docs=sorted(ev+extra,key=order)
                    body=dict(schema=RECORD_SCHEMAS[recipe],split=split,lang=lang,family=family,scenario_id=scenario,
                        task=variant,docs=docs,question=q,answer=answer,source_spans=spans,status=status)
                    row=dict(body,record_id=digest(body))
                    verified[variant]=(row,prepare(row,width,qa=split=="qa_only"))
                if recipe==V3_RECIPE and len(verified)>1:
                    # Enforce observable same question, same document IDs and
                    # exact equal prompt token length before accepting a pair.
                    # Different answer lengths are permitted, never observed
                    # by final-prompt diagnostic at the causal query.
                    recs=list(verified.values());first= recs[0]
                    if any(r[0]["question"]!=first[0]["question"] or [d["doc_id"] for d in r[0]["docs"]]!=[d["doc_id"] for d in first[0]["docs"]] or r[1][1]!=first[1][1] for r in recs[1:]):
                        raise ValueError("V3 paired prompt geometry differs")
            except ValueError:
                continue
            return verified[task]
    raise RuntimeError(f"No intact verified curriculum scenario {scenario} fits context {width}")


def manifest(source_sha,source_count,width,seed,real_share,*,fixture=False,recipe=RECIPE):
    if not fixture and source_sha!=frozen.TRAIN_SHA:
        raise ValueError("Only pinned natural train split may train")
    if recipe not in SAMPLER_RECIPES or type(source_count) is not int or source_count<1 or type(width) is not int or not 256<=width<=LIMIT or type(real_share) is not int or not 45<=real_share<=80 or type(seed) is not int:
        raise ValueError("Invalid curriculum specification")
    body=dict(schema="nexus-curriculum-manifest-v4" if recipe==V4_RECIPE else "nexus-curriculum-manifest-v2",recipe=recipe,split="train",
        source_sha=source_sha,source_count=source_count,source_path="continuation_data/v2-sft/train.jsonl",
        source_version="v2-sft",source_license="See local v2-sft manifest; no new license assumed",
        synthetic_provenance="Fictional procedural data; no external sources",tokenizer_sha=TOKENIZER_SHA,
        generator_sha=file_sha(Path(__file__)),seed=seed,context=width,real_target_share=real_share,
        real_epochs=1,synthetic_repeats=1,synthetic_schema=RECORD_SCHEMAS[V3_RECIPE if recipe==V4_RECIPE else recipe],task_cycle=list(TASK_CYCLE),
        pair_anchor={str(k):v for k,v in PAIR_ANCHOR.items()},paired_width_pinned=True,
        long_prompt_threshold=LONG,long_prompt_target_pct=LONG_SHARE,long_quota_active=width>=1536,fixture=fixture)
    if recipe==V4_RECIPE:
        body.update(state_mix.manifest_fields())
        body["state_mixer_sha"]=file_sha(Path(state_mix.__file__))
        body["grounded_seed_policy"]="salted-v4-to-v3"
    return dict(body,sha256=digest(body))


def expected_counts(n):
    # The task period is 10 and paired locale period is 20; O(20) validation.
    tasks={k:0 for k in TASKS};langs={k:0 for k in LANGS}
    full,rem=divmod(n,2*len(TASK_CYCLE))
    for i in range(2*len(TASK_CYCLE)):
        count=full+(i<rem)
        tasks[TASK_CYCLE[i%len(TASK_CYCLE)]]+=count
        langs[scenario_lang(i)]+=count
    return tasks,langs


def pending_anchors(n):
    group,slot=divmod(n,len(TASK_CYCLE))
    return {str(group*len(TASK_CYCLE)+anchor) for partner,anchor in PAIR_ANCHOR.items() if anchor<slot<=partner}


@dataclass(frozen=True)
class Plan:
    rows:tuple
    state:dict
    previous:str
    targets:int
    state_digest:str
    rows_digest:str
    annotations:tuple=()
    annotations_digest:str=""
    nll_only:tuple=()
    nll_only_digest:str=""
    counterfactual_annotations:tuple=()
    counterfactual_digest:str=""


class Sampler:
    """Target-token deficit sampler, one-pass natural rows, fresh synthetic.

    Planning is pure. Commit occurs only after successful optimizer.step.
    Checkpoints store cursor, cumulative counts and a record-ID chain.
    Fresh warm-start can inherit state across context lengths without replay.
    """
    def __init__(self,source,source_sha,width,seed,real_share=60,*,fixture=False,recipe=RECIPE):
        self.source=source;self.recipe=recipe
        self.grounded_recipe=V3_RECIPE if recipe==V4_RECIPE else recipe
        self.grounded_seed=int(digest([V4_RECIPE,"v3-worlds",seed])[:15],16) if recipe==V4_RECIPE else seed
        self.manifest=manifest(source_sha,len(source),width,seed,real_share,fixture=fixture,recipe=recipe)
        self.width=width;self.seed=seed;self.real_share=real_share
        for ids,start in source:validate_example(ids,start)
        ordered=list(range(len(source)));random.Random(seed).shuffle(ordered)
        self.eligible=[i for i in ordered if len(source[i][0])-1<=width]
        if not self.eligible:raise ValueError("No verified train rows fit curriculum context")
        self.state=dict(schema="nexus-sampler-state-v4" if recipe==V4_RECIPE else "nexus-sampler-state-v2",manifest_sha=self.manifest["sha256"],used_real=[],next_synth=0,pair_widths={},
            real_targets=0,synthetic_targets=0,real_prompt_tokens=0,synthetic_prompt_tokens=0,long_prompt_tokens=0,synthetic_prompt_max=0,
            task_counts={k:0 for k in TASKS},lang_counts={k:0 for k in LANGS},
            task_targets={k:0 for k in TASKS},lang_targets={k:0 for k in LANGS},run_targets=0,run_steps=0,chain="0"*64)
        self.state_mixer=None;self._cf_verified_key=None
        if recipe==V4_RECIPE:
            self.state["reasoning"]=state_mix.initial()
            self.state_mixer=state_mix.StateMixer(seed,width)

    def adopt_compatible_manifest(self,previous):
        """Narrow historical source aliases within exact v2/v3 recipes.

        V4 may alias only the exact archived N9 generator AND mixer source
        (N10 adds optional loss-only metadata, not changed data). Different
        recipes never silently inherit; all other fields/fingerprint match.
        """
        if self.state["run_steps"] or self.state["used_real"] or self.state["next_synth"] or self.state.get("reasoning",{}).get("next",0):
            raise ValueError("Cannot change a used sampler manifest")
        if previous==self.manifest:return
        compatible=V2_COMPATIBLE_GENERATORS if self.recipe==RECIPE else (V3_COMPATIBLE_GENERATORS if self.recipe==V3_RECIPE else (N9_GENERATOR_SHA,))
        ignored={"sha256","generator_sha"}
        if self.recipe==V4_RECIPE:
            if type(previous) is not dict or previous.get("generator_sha")!=N9_GENERATOR_SHA or previous.get("state_mixer_sha")!=N9_MIXER_SHA:
                raise ValueError("V4 state mixer/recipe differs from exact archived N9 alias")
            ignored.add("state_mixer_sha")
        if type(previous) is not dict or previous.get("generator_sha") not in compatible or previous.get("sha256")!=digest({k:v for k,v in previous.items() if k!="sha256"}) or {k:v for k,v in previous.items() if k not in ignored}!={k:v for k,v in self.manifest.items() if k not in ignored}:
            raise ValueError("Curriculum manifest source/recipe differs")
        self.manifest=copy.deepcopy(previous)
        self.state["manifest_sha"]=self.manifest["sha256"]

    def validate_state(self,state,step,targets):
        if type(state) is not dict or set(state)!=set(self.state) or state["schema"]!=self.state["schema"] or state["manifest_sha"]!=self.manifest["sha256"]:
            raise ValueError("Sampler manifest/state mismatch")
        numbers=("next_synth","real_targets","synthetic_targets","real_prompt_tokens","synthetic_prompt_tokens","long_prompt_tokens","synthetic_prompt_max","run_targets","run_steps")
        if any(type(state[k]) is not int or state[k]<0 for k in numbers):
            raise ValueError("Invalid sampler counter")
        used=state["used_real"]
        if type(used) is not list or any(type(i) is not int or not 0<=i<len(self.source) for i in used) or len(set(used))!=len(used):
            raise ValueError("Invalid real train consumption cursor")
        if state["real_targets"]!=sum(len(self.source[i][0])-self.source[i][1] for i in used) or state["real_prompt_tokens"]!=sum(self.source[i][1] for i in used):
            raise ValueError("Real target/prompt cursor differs from pinned train")
        for key,allowed,total in (("task_counts",TASKS,state["next_synth"]),("lang_counts",LANGS,state["next_synth"]),
                                  ("task_targets",TASKS,state["synthetic_targets"]),("lang_targets",LANGS,state["synthetic_targets"])):
            counts=state[key]
            if type(counts) is not dict or set(counts)!=set(allowed) or any(type(n) is not int or n<0 for n in counts.values()) or sum(counts.values())!=total:
                raise ValueError("Invalid synthetic accounting")
        n=state["next_synth"]
        task_counts,lang_counts=expected_counts(n)
        if state["task_counts"]!=task_counts or state["lang_counts"]!=lang_counts:
            raise ValueError("Synthetic counts do not match exact deterministic cursor cycle")
        if (any(state["task_targets"][k]<3*task_counts[k] or (task_counts[k]==0 and state["task_targets"][k]!=0) for k in TASKS)
            or any(state["lang_targets"][k]<3*lang_counts[k] or (lang_counts[k]==0 and state["lang_targets"][k]!=0) for k in LANGS)
            or state["synthetic_prompt_tokens"]<5*n or (n>0 and state["synthetic_prompt_max"]<5)
            or state["synthetic_prompt_max"]>min(state["synthetic_prompt_tokens"],LIMIT)
            or state["synthetic_prompt_tokens"]>n*state["synthetic_prompt_max"]
            or (n==0 and any(state[k] for k in ("synthetic_targets","synthetic_prompt_tokens","synthetic_prompt_max")))):
            raise ValueError("Synthetic cursor has impossible target/prompt counts")
        pairs=state["pair_widths"]
        if type(pairs) is not dict or set(pairs)!=pending_anchors(n) or any(type(w) is not int or not 256<=w<=self.width for w in pairs.values()):
            raise ValueError("Pending counterfactual pair width/cursor mismatch")
        reason_targets=reason_prompts=0
        if self.recipe==V4_RECIPE:
            reason=state_mix.validate(state["reasoning"],self.width,state["real_prompt_tokens"]+state["synthetic_prompt_tokens"])
            reason_targets=reason["targets"];reason_prompts=reason["prompt_tokens"]
            if reason["pending_width"] is not None and 100*state["real_targets"]<45*(state["real_targets"]+state["synthetic_targets"]+reason_targets+reason["pairs"][-1]["targets"]):
                raise ValueError("Pending chronology mate violates reserved real-target floor")
        if state["run_steps"]!=step or state["run_targets"]!=targets or targets<3*step or (step==0 and targets!=0) or targets>state["real_targets"]+state["synthetic_targets"]+reason_targets or state["long_prompt_tokens"]>state["real_prompt_tokens"]+state["synthetic_prompt_tokens"]+reason_prompts or not isinstance(state["chain"],str) or not re.fullmatch(r"[0-9a-f]{64}",state["chain"]):
            raise ValueError("Sampler step/target accounting mismatch")
        return state

    def snapshot(self):
        return copy.deepcopy(self.state)

    def restore(self,state,step,targets,*,verify_receipts=True,stop=None):
        validated=self.validate_state(state,step,targets)
        if self.state_mixer is not None and verify_receipts:
            self.state_mixer.verify_receipts(validated["reasoning"],stop=stop)
        self.state=copy.deepcopy(validated);self._cf_verified_key=None

    def inherit(self,manifest_before,state,step,targets,*,stop=None):
        if self.state["run_steps"]!=0 or self.state["used_real"] or self.state["next_synth"] or self.state.get("reasoning",{}).get("next",0):
            raise ValueError("Cannot inherit into a used sampler")
        if manifest_before.get("recipe")!=self.recipe:raise ValueError("Cannot inherit a different curriculum recipe")
        prior=Sampler(self.source,self.manifest["source_sha"],manifest_before["context"],self.seed,manifest_before["real_target_share"],fixture=self.manifest["fixture"],recipe=self.recipe)
        prior.adopt_compatible_manifest(manifest_before)
        prior.restore(state,step,targets,stop=stop)
        inherited=prior.snapshot()
        if any(w>self.width for w in inherited["pair_widths"].values()) or (inherited.get("reasoning",{}).get("pending_width") or 0)>self.width:
            raise ValueError("Warm-start context too small for a pending counterfactual pair")
        inherited["manifest_sha"]=self.manifest["sha256"]
        inherited["run_targets"]=inherited["run_steps"]=0
        self.restore(inherited,0,0,verify_receipts=False)

    def pick_width(self,state):
        index=state["next_synth"]
        rng=random.Random(self.seed+index*100003+991)
        total=state["real_prompt_tokens"]+state["synthetic_prompt_tokens"]+state.get("reasoning",{}).get("prompt_tokens",0)
        long=[x for x in (1536,2048,3072,4096,6144,self.width) if 1536<=x<=self.width]
        short=[x for x in (256,384,512,self.width) if 256<=x<=min(512,self.width)]
        medium=[x for x in (640,768,1024,1280,self.width) if 513<=x<=min(1535,self.width)]
        if long and 100*state["long_prompt_tokens"]<LONG_SHARE*max(1,total):
            choices=long
        elif medium and rng.randrange(2)==0:
            choices=medium
        else:
            choices=short+medium
        return rng.choice(list(dict.fromkeys(choices)))

    def plan(self,batch,step,annotator=None,*,counterfactual_enabled=False):
        if type(batch) is not int or not 1<=batch<=16 or step!=self.state["run_steps"]+1:
            raise ValueError("Invalid sampler logical step")
        if type(counterfactual_enabled) is not bool or (counterfactual_enabled and self.recipe!=V4_RECIPE):
            raise ValueError("Counterfactual plan requires explicit strict V4 recipe")
        state=self.snapshot();previous=digest(state);used=set(state["used_real"])
        remaining=[i for i in self.eligible if i not in used]
        available=iter(remaining);left=len(remaining)
        rows=[];targets=0;annotations=[] if annotator is not None else None
        pure=[] if self.recipe==V4_RECIPE else None
        cf=[] if counterfactual_enabled else None
        for _ in range(batch):
            annotation=cf_label=None
            reason=state.get("reasoning")
            total=state["real_targets"]+state["synthetic_targets"]+(reason["targets"] if reason is not None else 0)
            pending_reason=reason is not None and reason["pending_width"] is not None
            need_real=not pending_reason and (total==0 or 100*state["real_targets"]<self.real_share*total)
            if need_real:
                i=next(available,None)
                if i is None:break # one real pass; no synthetic-only endless replay
                row=self.source[i];state["used_real"].append(i);left-=1
                source="real";rid=digest([i,row[0],row[1]])
            else:
                choice=None
                if reason is not None and (reason["pending_width"] is not None or 100*reason["targets"]<state_mix.TARGET_SHARE*total):
                    choice=self.state_mixer.choose(reason,state["real_prompt_tokens"]+state["synthetic_prompt_tokens"])
                if choice is not None:
                    count=len(choice.row[0])-choice.row[1]
                    # Reserve both siblings' target budget under the hard real
                    # floor before first admission. Complete pending mate on
                    # the next available row, even across a saved stage.
                    reserve=count*(2 if choice.variant==0 else 1)
                    if 100*state["real_targets"]<45*(total+reserve):
                        if choice.variant==1:raise ValueError("Pending state pair real-target reservation changed")
                        choice=None  # defer without consuming the candidate
                if choice is not None:
                    row=choice.row;count=len(row[0])-row[1]
                    self.state_mixer.accept(reason,choice)
                    source="reasoning";rid=choice.row_id
                    if counterfactual_enabled:cf_label=counterfactual.annotate(choice)
                    # Deliberately no grounding/status annotation: computed
                    # answer is not copied fact or answerability label.
                else:
                    index=state["next_synth"];anchor=str(scenario_anchor(index));pairs=state["pair_widths"]
                    slot=index%len(TASK_CYCLE)
                    if slot in PAIR_ANCHOR:
                        if anchor not in pairs:raise ValueError("Missing pending pair width")
                        width=pairs[anchor]
                    else:
                        width=self.pick_width(state)
                    record,row=make_record(self.grounded_seed,index,width,"train") if self.grounded_recipe==RECIPE else make_record(self.grounded_seed,index,width,"train",recipe=self.grounded_recipe)
                    count=len(row[0])-row[1]
                    # After the natural pass, don't add a final synthetic example
                    # that would leave less than 45% actual real supervised tokens.
                    if left==0 and 100*state["real_targets"]<45*(total+count):break
                    if slot in PAIR_ANCHOR:
                        del pairs[anchor]
                    elif slot in PAIR_ANCHOR.values():
                        pairs[anchor]=width
                    state["next_synth"]+=1;state["task_counts"][record["task"]]+=1;state["lang_counts"][record["lang"]]+=1
                    state["synthetic_prompt_max"]=max(state["synthetic_prompt_max"],row[1])
                    state["task_targets"][record["task"]]+=count;state["lang_targets"][record["lang"]]+=count
                    source="synthetic";rid=record["record_id"]
                    if annotator is not None:
                        annotation=annotator(record,row)
            ids,start=row;count=len(ids)-start
            if count<=2:raise ValueError("No supervised answer tokens")
            if source!="reasoning":state[source+"_targets"]+=count;state[source+"_prompt_tokens"]+=start
            if start>=LONG:state["long_prompt_tokens"]+=start
            state["chain"]=hashlib.sha256((state["chain"]+source+rid).encode()).hexdigest()
            targets+=count;rows.append(row)
            if annotations is not None:annotations.append(annotation)
            if pure is not None:pure.append(source=="reasoning")
            if cf is not None:cf.append(cf_label)
        if not rows:return None
        state["run_steps"]+=1;state["run_targets"]+=targets
        rows=tuple(rows)
        annotations=tuple(annotations) if annotations is not None else ()
        pure=tuple(pure) if pure is not None else ();cf=tuple(cf) if cf is not None else ()
        plan=Plan(rows,state,previous,targets,digest(state),digest(rows),annotations,digest(annotations) if annotations else "",pure,digest(pure) if pure else "",cf,digest(cf) if cf else "")
        # Every label was just constructed from StateMixer's verified actual
        # sibling rows. One disposable proof key avoids regenerating pairs
        # for the same unchanged logical plan before/after optimizer.step.
        if cf:self._cf_verified_key=self._counterfactual_key(plan)
        return plan

    @staticmethod
    def _counterfactual_key(plan):
        return digest([plan.previous,plan.state_digest,plan.rows_digest,plan.nll_only_digest,plan.counterfactual_digest])

    def verify_counterfactual_plan(self,plan):
        if not plan.counterfactual_annotations:
            if plan.counterfactual_digest:raise ValueError("Unexpected counterfactual plan digest")
            return
        if (self.recipe!=V4_RECIPE or digest(self.state)!=plan.previous or digest(plan.state)!=plan.state_digest
            or digest(plan.rows)!=plan.rows_digest or digest(plan.nll_only)!=plan.nll_only_digest
            or digest(plan.counterfactual_annotations)!=plan.counterfactual_digest):
            raise ValueError("Counterfactual plan digest/recipe differs")
        counterfactual.prepare_batch(plan.rows,plan.counterfactual_annotations,plan.nll_only)
        key=self._counterfactual_key(plan);regenerate=key!=self._cf_verified_key
        cursor=self.state["reasoning"]["next"]
        for label,flag in zip(plan.counterfactual_annotations,plan.nll_only):
            if not flag:continue
            receipt=plan.state["reasoning"]["pairs"][cursor//2];variant=cursor%2
            if label["variant"]!=variant or label["pair_id"]!=receipt["pair_id"] or label["row_id"]!=receipt["row_ids"][variant] or label["mate_id"]!=receipt["row_ids"][1-variant]:
                raise ValueError("Counterfactual label differs from verified pair receipt")
            if regenerate:
                observed,rows=self.state_mixer._pair(receipt["index"],receipt["width"],receipt["locale"])
                if observed!=receipt or counterfactual.annotate(self.state_mixer._choice(observed,rows,variant))!=label:
                    raise ValueError("Counterfactual alternate differs from deterministic sibling answer")
            cursor+=1
        if cursor!=plan.state["reasoning"]["next"]:raise ValueError("Counterfactual receipt cursor differs")
        self._cf_verified_key=key

    def commit(self,plan,count):
        if not isinstance(plan,Plan) or digest(self.state)!=plan.previous or count!=plan.targets or digest(plan.state)!=plan.state_digest or digest(plan.rows)!=plan.rows_digest or (plan.annotations and (len(plan.annotations)!=len(plan.rows) or digest(plan.annotations)!=plan.annotations_digest)) or (not plan.annotations and plan.annotations_digest):
            raise ValueError("Sampler transaction/count mismatch")
        if self.recipe==V4_RECIPE:
            if type(plan.nll_only) is not tuple or len(plan.nll_only)!=len(plan.rows) or any(type(x) is not bool for x in plan.nll_only) or digest(plan.nll_only)!=plan.nll_only_digest:
                raise ValueError("Sampler NLL-only objective mask mismatch")
            begin=self.state["reasoning"]["next"];end=plan.state["reasoning"]["next"]
            actual=tuple(self.state_mixer.rows.row_digest(*row) for row,flag in zip(plan.rows,plan.nll_only) if flag)
            if sum(plan.nll_only)!=end-begin or actual!=state_mix.consumed_row_ids(plan.state["reasoning"],begin,end) or (plan.annotations and any(flag and m is not None for flag,m in zip(plan.nll_only,plan.annotations))):
                raise ValueError("Sampler state objective rows differ from receipts/cursor or have auxiliary labels")
        elif plan.nll_only or plan.nll_only_digest:raise ValueError("Unexpected NLL-only mask in historical recipe")
        self.verify_counterfactual_plan(plan)
        # Receipt regeneration happens on external restore/inherit, not every
        # step. Here the verified planner/digest and exact counters suffice.
        self.restore(plan.state,self.state["run_steps"]+1,self.state["run_targets"]+count,verify_receipts=False)

    def summary(self):
        s=self.state
        reason=s.get("reasoning")
        prompts=s["real_prompt_tokens"]+s["synthetic_prompt_tokens"]+(reason["prompt_tokens"] if reason is not None else 0)
        ratio=100*s["long_prompt_tokens"]/max(1,prompts)
        quota="" if self.manifest["long_quota_active"] else " (quota inactive under context cap)"
        summary=("real targets "+str(s["real_targets"])+" | synthetic targets "+str(s["synthetic_targets"])+
            " | unique real rows "+str(len(s["used_real"]))+" | fresh synthetic rows "+str(s["next_synth"])+
            " | longest synthetic prompt "+str(s["synthetic_prompt_max"])+" | long prompt tokens "+
            str(s["long_prompt_tokens"])+f" ({ratio:.1f}%)"+quota)
        if reason is not None:
            total=s["real_targets"]+s["synthetic_targets"]+reason["targets"]
            summary+=f" | state rows {reason['next']} targets {reason['targets']} ({100*reason['targets']/max(1,total):.1f}% desired {state_mix.TARGET_SHARE}%) numeric {reason['numeric_targets']} | state prompt {reason['prompt_tokens']} ({100*reason['prompt_tokens']/max(1,prompts):.1f}% cap {state_mix.PROMPT_CAP}%) | state EN/RU {reason['locale_counts']['en']}/{reason['locale_counts']['ru']} | pending mate {int(reason['pending_width'] is not None)}"
        return summary


def write_catalog(name,count,width,seed,split,*,recipe=RECIPE):
    """Separate validated synthetic catalog; online trainer never reads it."""
    if recipe not in RECIPES or split not in DOMAINS or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,47}",name) or not 1<=count<=2048 or not 256<=width<=LIMIT:
        raise ValueError("Invalid catalog name/count")
    root=HOME/"curriculum_data"/split;path=root/name
    if path.resolve()!=path:raise ValueError("Unsafe catalog destination")
    path.mkdir(parents=True,exist_ok=False)
    data=path/"records.jsonl";targets=0
    with data.open("xb") as f:
        for i in range(count):
            record,row=make_record(seed,i,width,split,recipe=recipe)
            f.write(canonical(record)+b"\n")
            targets+=len(row[0])-row[1]
        f.flush();os.fsync(f.fileno())
    meta=dict(schema="nexus-synthetic-catalog-v1",recipe=recipe,record_schema=RECORD_SCHEMAS[recipe],split=split,
        usage="generated train candidates, online trainer regenerates" if split=="train" else "DO_NOT_TRAIN",
        seed=seed,context=width,examples=count,targets=targets,tokenizer_sha=TOKENIZER_SHA,
        generator_sha=file_sha(Path(__file__)),data_sha=file_sha(data))
    json_state(path/"manifest.json",meta)
    return meta


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog",help="New versioned local synthetic JSONL catalog")
    parser.add_argument("--split",choices=tuple(DOMAINS),default="train")
    parser.add_argument("--records",type=int,default=128)
    parser.add_argument("--context",type=int,default=384)
    parser.add_argument("--seed",type=int,default=20261224)
    parser.add_argument("--real-target-share",type=int,default=60)
    parser.add_argument("--recipe",choices=SAMPLER_RECIPES,default=RECIPE)
    p=parser.parse_args()
    if p.catalog:
        if p.recipe==V4_RECIPE:parser.error("V4 mixed recipe is online train-only; separate state QA audit and v3 catalogs remain isolated")
        print(json.dumps(write_catalog(p.catalog,p.records,p.context,p.seed,p.split,recipe=p.recipe),ensure_ascii=False,indent=2))
    else:
        if p.split!="train":parser.error("Actual source manifest is train-only")
        rows,sha=prepared(TRAIN,"train")
        print(json.dumps(manifest(sha,len(rows),p.context,p.seed,p.real_target_share,recipe=p.recipe),ensure_ascii=False,indent=2))

if __name__=="__main__":main()

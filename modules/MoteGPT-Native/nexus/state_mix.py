"""Transactional N9 state-reasoning pair accounting for the optional v4 sampler.

Only verified strict chronology-v2 train worlds, numeric NLL targets, one-pass
paired source rows. No status/retrieval labels or external data. The desired
target share is not a mandate to exhaust resources; whole-pair prompt cap wins.
"""
from dataclasses import dataclass
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import re

RECIPE="grounded-budget-v4-state-v1"
STATE_RECIPE="nexus-ticket-state-chronology-v2"
STATE_SPLIT_KEY="nexus-ticket-state-multiset-v2"
CURSOR_SCHEMA="nexus-state-pair-cursor-v1"
TARGET_SHARE=5
PROMPT_CAP=15
MIN_WIDTH=256
WIDTH_CAP=512
MAX_DUPLICATE_SKIP=64
# Exact verified strict-v2 source artifact; v1 is never selected/imported.
LAB_ARCHIVE_SHA="1cedabf5f2d7eff8471173407b1edfb4f40b226e2a24a52a3493d1c2f8d0be35"
LAB_RUNTIME_SHA="7db735fcf80b554ee388d3a6a0cef76891eddd70f165fcfd0ade87feb60e960c"
LAB_MODULE_SHA="2cd87e2cd2456904257a981b9375e5130ba6bebcca0e30a4adb6c82be11fc23f"
RUNTIME_FILES=("__init__.py","scenarios.py","language.py","rows.py")
MODULE_FILES=tuple(sorted(RUNTIME_FILES+("audit.py","test_state.py")))
HEX=r"[0-9a-f]{64}"


def digest(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def runtime_sha(root):
    sha=hashlib.sha256()
    for name in RUNTIME_FILES:
        with (root/name).open("rb") as f:part=hashlib.file_digest(f,"sha256").digest()
        sha.update(name.encode("ascii")+b"\0"+part)
    return sha.hexdigest()


def verified_module():
    expected=Path(__file__).resolve().parents[1]/"nexus_state"
    # Verify exact local source before importing code. No stale/site-package
    # alternatives if the reviewed module is missing or modified.
    if not expected.is_dir() or expected.resolve()!=expected or tuple(sorted(x.name for x in expected.glob("*.py")))!=MODULE_FILES:
        raise ValueError("Missing or unexpected local state generator package")
    mapped={"nexus_state/"+name:hashlib.sha256((expected/name).read_bytes()).hexdigest() for name in MODULE_FILES}
    if digest(mapped)!=LAB_MODULE_SHA or runtime_sha(expected)!=LAB_RUNTIME_SHA:
        raise ValueError("State generator source fingerprint differs")
    spec=importlib.util.find_spec("nexus_state")
    if spec is None or spec.origin is None or Path(spec.origin).resolve()!=expected/"__init__.py":
        raise ValueError("State generator import would select a different package")
    from nexus_state import rows,scenarios
    if (Path(rows.__file__).resolve().parent!=expected or Path(scenarios.__file__).resolve().parent!=expected
        or scenarios.RECIPE!=STATE_RECIPE or scenarios.SPLIT_KEY!=STATE_SPLIT_KEY or rows.MIN_CATALOG_WIDTH!=MIN_WIDTH):
        raise ValueError("Only the verified strict chronology-v2 state package may train")
    return rows,scenarios


def manifest_fields():
    # Historical V4 data/base-objective marker remains exact for resume. The
    # optional N10 margin is a separate pinned training objective, not data.
    verified_module()
    return dict(state_recipe=STATE_RECIPE,state_split_key=STATE_SPLIT_KEY,state_lab_archive_sha=LAB_ARCHIVE_SHA,
                state_runtime_sha=LAB_RUNTIME_SHA,state_module_sha=LAB_MODULE_SHA,state_target_share_pct=TARGET_SHARE,state_prompt_cap_pct=PROMPT_CAP,
                state_width_cap=WIDTH_CAP,state_cursor_schema=CURSOR_SCHEMA,state_copy_targets=False,state_objective="nll-only-no-local-anchor-no-aux")


def initial():
    return dict(schema=CURSOR_SCHEMA,next=0,next_candidate=0,targets=0,numeric_targets=0,prompt_tokens=0,max_prompt=0,
                pending_width=None,locale_counts={"en":0,"ru":0},pairs=[])


def locale_at(pair_number):
    return ("en","ru")[pair_number%2]


def world_digest(world):
    # Normalize arithmetic synonyms and relative side; do not collapse order
    # (strict chronology policy). A single concrete world cannot be replayed
    # in another pair, locale, actor naming or mirrored account labeling.
    normal={"new":"+","audit+":"+","close":"-","audit-":"-","send":">","half":"%"}
    a=[list(world.opening),[(normal[e.kind],e.src,e.count) for e in world.events],world.ask]
    b=[list(reversed(world.opening)),[(normal[e.kind],1-e.src,e.count) for e in world.events],1-world.ask]
    return min(digest([STATE_RECIPE,a]),digest([STATE_RECIPE,b]))


def int_range(v,lo,hi):return type(v) is int and lo<=v<=hi


def valid_hex(value):return type(value) is str and re.fullmatch(HEX,value) is not None


def prompt_cap_ok(state,other_prompt_tokens,extra=0):
    count=state["prompt_tokens"]+extra
    return 100*count<=PROMPT_CAP*(other_prompt_tokens+count)


def validate(state,cap,other_prompt_tokens):
    if type(state) is not dict or set(state)!=set(initial()) or state["schema"]!=CURSOR_SCHEMA:
        raise ValueError("State reasoning cursor schema differs")
    values=("next","next_candidate","targets","numeric_targets","prompt_tokens","max_prompt")
    if any(not int_range(state[k],0,2**63-1) for k in values) or not int_range(other_prompt_tokens,0,2**63-1):
        raise ValueError("Invalid state reasoning counters")
    used=state["pairs"];n=state["next"];pairs=(n+1)//2
    if type(used) is not list or len(used)!=pairs:
        raise ValueError("State reasoning pair count differs from row cursor")
    locale_counts={"en":0,"ru":0};targets=prompts=numeric=maximum=0;last=-1
    pair_ids=set();world_ids=set();row_ids=set()
    keys={"index","width","locale","pair_id","world_ids","row_ids","prompt","targets"}
    for i,pair in enumerate(used):
        if (type(pair) is not dict or set(pair)!=keys or not int_range(pair["index"],last+1,min(last+MAX_DUPLICATE_SKIP,2**31-1))
            or not int_range(pair["width"],MIN_WIDTH,WIDTH_CAP) or pair["locale"]!=locale_at(i)
            or type(pair["pair_id"]) is not str or re.fullmatch(r"ticket-pair:"+HEX,pair["pair_id"]) is None
            or not int_range(pair["prompt"],5,pair["width"]) or not int_range(pair["targets"],3,pair["width"])
            or pair["prompt"]+pair["targets"]-1>pair["width"]):
            raise ValueError("Invalid state reasoning pair receipt")
        for k in ("world_ids","row_ids"):
            if type(pair[k]) is not list or len(pair[k])!=2 or not all(valid_hex(x) for x in pair[k]) or pair[k][0]==pair[k][1]:
                raise ValueError("Invalid state reasoning world/row receipt")
        if pair["pair_id"] in pair_ids or set(pair["world_ids"])&world_ids or set(pair["row_ids"])&row_ids:
            raise ValueError("Duplicate state pair/world/token row")
        pair_ids.add(pair["pair_id"]);world_ids.update(pair["world_ids"]);row_ids.update(pair["row_ids"])
        last=pair["index"];consumed=1 if i==pairs-1 and n%2 else 2
        targets+=consumed*pair["targets"];numeric+=consumed*(pair["targets"]-2);prompts+=consumed*pair["prompt"]
        maximum=max(maximum,pair["prompt"]);locale_counts[pair["locale"]]+=consumed
    pending=used[-1]["width"] if n%2 else None
    if type(state["locale_counts"]) is not dict or set(state["locale_counts"])!={"en","ru"} or any(not int_range(v,0,2**63-1) for v in state["locale_counts"].values()):
        raise ValueError("Invalid state locale accounting")
    if (state["next_candidate"]!=last+1 or state["targets"]!=targets or state["numeric_targets"]!=numeric
        or state["prompt_tokens"]!=prompts or state["max_prompt"]!=maximum or state["locale_counts"]!=locale_counts
        or state["pending_width"]!=pending or (pending is not None and pending>cap)):
        raise ValueError("State reasoning exact receipt accounting differs")
    if not prompt_cap_ok(state,other_prompt_tokens) or (pending is not None and not prompt_cap_ok(state,other_prompt_tokens,used[-1]["prompt"])):
        raise ValueError("State reasoning prompt-share cap or reserved mate violated")
    return state


@dataclass(frozen=True)
class Choice:
    row:tuple
    receipt:dict
    variant:int
    row_id:str
    other_target:tuple=()


class StateMixer:
    """One cached deterministic pair only; receipts/decisions belong to Plan.

    Generation cache is disposable; it never consumes cursor or persists model
    examples. Rows handed to the caller are fresh lists, not cached references.
    """
    def __init__(self,seed,cap):
        self.rows,self.scenarios=verified_module()
        self.seed=int(digest([STATE_RECIPE,"v4-state-seed",seed])[:15],16)
        self.cap=cap;self.cache=None

    def _pair(self,index,width,locale):
        key=(index,width,locale)
        if self.cache is not None and self.cache[0]==key:return self.cache[1],self.cache[2]
        pair=self.rows.generate(self.seed,index,split="train",width=width)
        if pair.split!="train" or len(pair.worlds)!=2 or not pair.chronology_witnesses:
            raise ValueError("State generator returned unverified chronology pair")
        items=pair.items(locale)
        left,right=(self.rows.prepare(item,width,qa=False) for item in items)
        if left[1]!=right[1] or len(left[0])!=len(right[0]) or left[0][1]!=30002 or right[0][1]!=30002:
            raise ValueError("State pair is not equal-geometry explicit source")
        worlds=[world_digest(w) for w in pair.worlds]
        row_ids=[self.rows.row_digest(ids,start) for ids,start in (left,right)]
        if len(set(worlds))!=2 or len(set(row_ids))!=2:raise ValueError("State pair repeats a world/row")
        receipt=dict(index=index,width=width,locale=locale,pair_id=pair.pair_id,world_ids=worlds,row_ids=row_ids,
                     prompt=left[1],targets=len(left[0])-left[1])
        cached_rows=tuple((tuple(ids),start) for ids,start in (left,right))
        self.cache=(key,receipt,cached_rows)
        return receipt,cached_rows

    def verify_receipts(self,state,stop=None):
        """External resume/warm-start only; normal commits use structural QA.

        Regenerate accepted pair receipts to authenticate deterministic index,
        recorded world/row hashes and width against the pinned source recipe.
        Bounded per-pair generation, deadline checked between pairs. Do not
        repeat on every logical commit or keep all pair text in memory.
        """
        for previous in state["pairs"]:
            if stop is not None and stop():raise RuntimeError("Stopped during state receipt verification; no update")
            receipt,_=self._pair(previous["index"],previous["width"],previous["locale"])
            if receipt!=previous:raise ValueError("State reasoning receipt differs from deterministic generation")

    @staticmethod
    def _choice(receipt,rows,variant):
        ids,start=rows[variant];mate,mate_start=rows[1-variant]
        return Choice((list(ids),start),copy.deepcopy(receipt),variant,receipt["row_ids"][variant],tuple(mate[mate_start:-2]))

    def choose(self,state,other_prompt_tokens):
        if self.cap<MIN_WIDTH:raise ValueError("State reasoning context cap too small; no fallback")
        if state["pending_width"] is not None:
            previous=state["pairs"][-1]
            receipt,rows=self._pair(previous["index"],previous["width"],previous["locale"])
            if receipt!=previous or not prompt_cap_ok(state,other_prompt_tokens,receipt["prompt"]):
                raise ValueError("Pending chronology mate differs from committed reservation")
            return self._choice(receipt,rows,1)
        pair_ids={p["pair_id"] for p in state["pairs"]}
        world_ids={v for p in state["pairs"] for v in p["world_ids"]}
        row_ids={v for p in state["pairs"] for v in p["row_ids"]}
        width=min(self.cap,WIDTH_CAP);locale=locale_at(len(state["pairs"]))
        for index in range(state["next_candidate"],state["next_candidate"]+MAX_DUPLICATE_SKIP):
            receipt,rows=self._pair(index,width,locale)
            if receipt["pair_id"] in pair_ids or set(receipt["world_ids"])&world_ids or set(receipt["row_ids"])&row_ids:
                continue
            # Reserve both siblings' actual prompt costs BEFORE admitting the
            # first. Deferral consumes neither row nor candidate cursor.
            if not prompt_cap_ok(state,other_prompt_tokens,2*receipt["prompt"]):return None
            return self._choice(receipt,rows,0)
        raise ValueError("Bounded state duplicate search exhausted; no repeated/unknown data fallback")

    def accept(self,state,choice):
        r=choice.receipt;ids,start=choice.row;count=len(ids)-start
        if start!=r["prompt"] or count!=r["targets"] or self.rows.row_digest(ids,start)!=choice.row_id or choice.row_id!=r["row_ids"][choice.variant]:
            raise ValueError("State row changed after receipt")
        if choice.variant==0:
            if state["pending_width"] is not None or r["index"]<state["next_candidate"]:raise ValueError("State pair order changed")
            state["pairs"].append(copy.deepcopy(r));state["next_candidate"]=r["index"]+1;state["pending_width"]=r["width"]
        elif choice.variant==1:
            if state["pending_width"]!=r["width"] or state["pairs"][-1]!=r:raise ValueError("State mate differs from reservation")
            state["pending_width"]=None
        else:raise ValueError("Unknown state pair variant")
        state["next"]+=1;state["targets"]+=count;state["numeric_targets"]+=count-2
        state["prompt_tokens"]+=start;state["max_prompt"]=max(state["max_prompt"],start);state["locale_counts"][r["locale"]]+=1


def smoke_choice(seed,cap):
    """Verified actual strict-v2 pair member for unsaved functional smoke."""
    mixer=StateMixer(seed,cap)
    receipt,rows=mixer._pair(0,min(cap,WIDTH_CAP),locale_at(0))
    return mixer._choice(receipt,rows,0)


def smoke_row(seed,cap):
    return smoke_choice(seed,cap).row


def consumed_row_ids(state,begin,end):
    if type(begin) is not int or type(end) is not int or not 0<=begin<=end<=state["next"]:
        raise ValueError("Invalid consumed state row interval")
    return tuple(state["pairs"][i//2]["row_ids"][i%2] for i in range(begin,end))

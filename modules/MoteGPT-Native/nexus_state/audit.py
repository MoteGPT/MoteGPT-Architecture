"""Offline catalog audit. Emits counts and deterministic signatures, not performance or quality."""
import argparse
import collections
import json
from .rows import generate, prepare, text
from .scenarios import LOCALES, facts, digest, family, trace


def audit(seed, groups, width):
    summary = {}
    seen = {s:set() for s in ("train","qa_only")}
    for split in seen:
        totals = collections.Counter()
        lengths, contexts, answers = [], [], []
        chronology_counts = collections.Counter()
        counter_positions, patterns, kinds = collections.Counter(), collections.Counter(), collections.Counter()
        signatures = []
        visible = set()
        pair_ids = set()
        for i in range(groups):
            pair = generate(seed, i, split=split, width=width)
            seen[split].add(family(pair.worlds[0]))
            if pair.pair_id in pair_ids: raise ValueError("Duplicate concrete pair in audited catalog")
            pair_ids.add(pair.pair_id)
            witness=pair.chronology_witnesses
            if not witness:raise ValueError("Missing common chronology witness")
            chronology_counts[str(len(witness))]+=1
            a,b = pair.worlds
            patterns[str(len(a.events))]+=1
            for e in a.events: kinds[e.kind]+=1
            k=next(k for k,(u,v) in enumerate(zip(facts(a),facts(b))) if u!=v)
            counter_positions["opening" if k<2 else "event"]+=1
            totals["larger_answer_in_first"]+=int(trace(a)[-1][a.ask]>trace(b)[-1][b.ask])
            for lang in LOCALES:
                items=pair.items(lang)
                for item in items:
                    txt=text(item, expected_split=split)
                    row,start=prepare(item, width, qa=split=="qa_only")
                    visible_id=digest(txt[:2])
                    if visible_id in visible: raise ValueError("Duplicate visible prompt")
                    visible.add(visible_id)
                    totals["rows"]+=1
                    lengths.append(len(row)-1); contexts.append(start); answers.append(len(row)-start)
                    signatures.append(digest(row,start))
        summary[split]=dict(totals, groups=groups, abstract_families=len(seen[split]), ops_per_group=dict(patterns),
                            event_counts=dict(kinds), chronology_witness_counts=dict(chronology_counts), counterfact_at=dict(counter_positions), width_range=[min(lengths),max(lengths)],
                            target_lengths_including_end=[min(answers),max(answers)], total_targets=sum(answers),
                            catalog_sha=digest(signatures))
    if seen["train"] & seen["qa_only"]: raise ValueError("Abstract operation-role multiset crossed split")
    return summary


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--groups",type=int,default=32)
    p.add_argument("--seed",type=int,default=913701)
    p.add_argument("--width",type=int,default=512)
    a=p.parse_args()
    if not 1<=a.groups<=8192:p.error("groups must be in [1,8192]")
    print(json.dumps(audit(a.seed,a.groups,a.width),ensure_ascii=False,indent=2))

"""Adapter for Nexus's native (ids, start) examples; no optimizer, files or run-state mutations."""
from dataclasses import dataclass
import re
from .language import render, replay_text
from .scenarios import (LOCALES, NAMES, RECIPE, World, admissible, adjacent_swap, candidate, digest,
                        facts, family, integer, partition, shared_swaps, trace, world_key)

MIN_CATALOG_WIDTH = 256


@dataclass(frozen=True)
class Item:
    world: World
    split: str
    locale: str
    actors: tuple[int, int]
    style: int

    @property
    def item_id(self):
        # Record identity for accounting, not an input token or target.
        return "ticket-item:" + digest(RECIPE, self.split, self.locale, self.actors, self.style, world_key(self.world))


def row_digest(ids, start):
    """Fingerprint the exact produced causal example, including the supervised boundary."""
    return digest(RECIPE, "ids-start", ids, start)


@dataclass(frozen=True)
class Pair:
    worlds: tuple[World, World]
    split: str
    actors: tuple[int, int]
    style: int

    @property
    def group_id(self):
        return "ticket-group:" + family(self.worlds[0])

    @property
    def pair_id(self):
        # Excludes locale and branch order; metadata only. Never include in prompt.
        return "ticket-pair:" + digest(RECIPE, sorted(digest(world_key(w)) for w in self.worlds))

    @property
    def chronology_witnesses(self):
        return shared_swaps(self.worlds)

    def items(self, locale):
        if locale not in LOCALES:
            raise ValueError("Unsupported locale")
        return tuple(Item(w, self.split, locale, self.actors, self.style) for w in self.worlds)


def _verify_text_swaps(item, names, original_context, original_question, original_answer):
    """Independently replay every adjacent swap, including invalid permutations.
    Probe strings are never used as labels or delivered to the model."""
    witnesses = []
    for i in range(len(item.world.events)-1):
        alternate = adjacent_swap(item.world, i)
        try:
            aggregate = trace(alternate)
        except ValueError:
            aggregate = None
        context, question = render(alternate, item.locale, names, item.style)
        # Explicitly compare rendered facts too, not just arithmetic equality.
        # The opening + all events + question must remain verbatim except for one adjacent line swap.
        lines = original_context.split("\n")
        lines[i+1],lines[i+2]=lines[i+2],lines[i+1]
        if question!=original_question or context!="\n".join(lines):
            raise ValueError("Reordered textual/program semantics disagree: changed visible facts or question")
        try:
            answer, manual = replay_text(context, question, item.locale, item.split)
        except ValueError:
            if aggregate is not None:
                raise ValueError("Independent text oracle rejected a valid reordered trace") from None
            continue
        if aggregate != manual or (aggregate is not None and answer != str(aggregate[-1][alternate.ask])):
            raise ValueError("Reordered textual/program semantics disagree")
        if answer != original_answer:
            witnesses.append(i)
    if not witnesses:
        raise ValueError("No independently verified order-sensitive adjacency")
    return tuple(witnesses)


def text(item, *, expected_split="train"):
    """Build the only three strings the model sees. No model or gold input."""
    if type(item) is not Item or expected_split not in NAMES or item.split != expected_split:
        raise ValueError("Unexpected ticket split")
    if item.locale not in LOCALES or not integer(item.style, 0, 1) or type(item.actors) is not tuple or len(item.actors) != 2 or not all(integer(k, 0, 3) for k in item.actors) or len(set(item.actors)) != 2:
        raise ValueError("Invalid locale, actors or style")
    # trace() validates all input types, bounds, and every transition before ancillary policies.
    balances = trace(item.world)
    if not admissible(item.world) or partition(item.world) != item.split:
        raise ValueError("World is immaterial, ambiguous or in a different partition")
    names = tuple(NAMES[item.split][item.locale][k] for k in item.actors)
    context, question = render(item.world, item.locale, names, item.style)
    answer, manual = replay_text(context, question, item.locale, item.split)
    if manual != balances or answer != str(balances[-1][item.world.ask]):
        raise ValueError("Rendered language and program semantics disagree")
    _verify_text_swaps(item, names, context, question, answer)
    if answer in re.findall(r"[0-9]+", context+" "+question):
        raise ValueError("Computed answer is already a visible numeric fact")
    return context, question, answer


class CopyableAnswer(ValueError):
    """An intact numeric target is already an exact sequence in the prompt."""


def _encode(context, question, answer, width):
    from nexus import base as frozen
    from data_contract import validate_example, SPECIAL
    if not integer(width, 1, 2048):
        raise ValueError("Only intact examples fitting native context (<=2048) are supported")
    prefix = frozen.prompt(question, context)  # calls the production tokenizer and contract
    suffix = frozen.TOKEN.encode(answer).ids
    if not suffix or any(t in SPECIAL for t in suffix) or frozen.TOKEN.decode(suffix) != answer:
        raise ValueError("Unrepresentable canonical answer")
    if any(prefix[k:k+len(suffix)] == suffix for k in range(len(prefix)-len(suffix)+1)):
        raise CopyableAnswer("Computed answer is an exact BPE sequence in the model prompt")
    ids = prefix + suffix + [7376,30001]
    if len(ids)-1 > width:
        raise ValueError("Ticket row exceeds intact token budget")
    return validate_example(ids, len(prefix))


def prepare(item, width=512, *, qa=False):
    """Plain causal CE only. No copy/retrieval/status labels for a computed quantity.
    At shifted query positions start-1 through len(ids)-2 target the number and both terminators."""
    if type(qa) is not bool:
        raise ValueError("Invalid QA flag")
    return _encode(*text(item, expected_split="qa_only" if qa else "train"), width)


def generate(seed, index, *, split="train", width=512, max_tries=8192):
    """Select a complete group before exposing a locale/variant. Both splits are deterministic.
    Width is part of the recipe fingerprint: reject rather than truncate any of the four rows."""
    if not integer(seed, 0, 2**63-1) or not integer(index, 0, 2**31-1) or split not in NAMES or not integer(max_tries,1,8192) or not integer(width, MIN_CATALOG_WIDTH, 2048):
        raise ValueError("Invalid catalog parameters")
    for trial in range(max_tries):
        c = candidate(seed, index, trial, split)
        if c is None:
            continue
        worlds, actors, style = c
        pair = Pair(worlds, split, actors, style)
        if family(worlds[0]) != family(worlds[1]) or sum(a!=b for a,b in zip(facts(worlds[0]),facts(worlds[1]))) != 1 or not pair.chronology_witnesses:
            raise ValueError("Internal counterfactual invariant")
        fit = True
        for lang in LOCALES:
            left, right = pair.items(lang)
            enc = []
            for item in (left,right):
                # Prepare at native width; too-small caller budget simply excludes a candidate.
                try:
                    enc.append(prepare(item, 2048, qa=split=="qa_only"))
                except CopyableAnswer:
                    fit = False
                    break
            if not fit:
                break
            (u,i),(v,j) = enc
            if len(u)-1>width or len(v)-1>width or len(u)!=len(v) or i!=j:
                fit=False
                break
        if fit:
            return pair
    raise ValueError("No matching complete ticket pair in the bounded search; do not silently substitute/truncate")

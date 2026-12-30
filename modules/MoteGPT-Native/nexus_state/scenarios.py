"""Pure typed scenario VM. Counts, never model scores. File isolated from trainer."""
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import combinations_with_replacement, product
import hashlib
import json
import random

RECIPE = "nexus-ticket-state-chronology-v2"
SPLIT_KEY = "nexus-ticket-state-multiset-v2"  # Frozen separately from the generator recipe; do not rotate on upgrades.
KINDS = ("new", "close", "audit+", "audit-", "send", "half")
LOCALES = ("en", "ru")
NAMES = {
    "train": {"en": ("North", "South", "East", "West"), "ru": ("Север", "Юг", "Восток", "Запад")},
    "qa_only": {"en": ("Amber", "Indigo", "Coral", "Pearl"), "ru": ("Янтарь", "Индиго", "Коралл", "Жемчуг")},
}
MAX_STOCK = 512


def digest(*parts):
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def integer(v, lo, hi):
    return type(v) is int and lo <= v <= hi


@dataclass(frozen=True)
class Event:
    kind: str
    src: int
    count: int | None = None  # 'half' has no explicit count.


@dataclass(frozen=True)
class World:
    opening: tuple[int, int]
    events: tuple[Event, ...]
    ask: int


def trace(world):
    """Replay ledger counts, checking quantities, partial transfer and capacity at every step."""
    if type(world) is not World or not integer(world.ask, 0, 1) or type(world.opening) is not tuple or len(world.opening) != 2 or not all(integer(x, 0, MAX_STOCK) for x in world.opening):
        raise ValueError("Invalid opening or requested account")
    if type(world.events) is not tuple or not 1 <= len(world.events) <= 6:
        raise ValueError("Invalid number of events")  # One permitted only for deletion probes.
    state = list(world.opening)
    out = [tuple(state)]
    for e in world.events:
        if type(e) is not Event or e.kind not in KINDS or not integer(e.src, 0, 1):
            raise ValueError("Unsupported ledger event")
        if (e.kind == "half" and e.count is not None) or (e.kind != "half" and not integer(e.count, 1, MAX_STOCK)):
            raise ValueError("Invalid event quantity")
        s, d, n = e.src, 1-e.src, e.count
        if e.kind in ("send", "half"):
            n = state[s] // 2 if e.kind == "half" else n
            if n == 0:
                raise ValueError("Empty transfer")
            state[s] -= n
            state[d] += n
        elif e.kind in ("new", "audit+"):
            state[s] += n
        else:
            state[s] -= n
        if min(state) < 0 or max(state) > MAX_STOCK:
            raise ValueError("Ledger underflow or overflow")
        out.append(tuple(state))
    return tuple(out)


def adjacent_swap(world, i):
    """Produce a hypothetical reordering, never a new training row."""
    if not integer(i, 0, len(world.events)-2):
        raise ValueError("Invalid adjacent swap")
    events = world.events[:i] + (world.events[i+1], world.events[i]) + world.events[i+2:]
    return replace(world, events=events)


def changing_swaps(world):
    """Indices whose adjacent swap is VALID and changes the exact final answer.
    Invalid reorderings do not provide evidence of sensitivity."""
    answer = trace(world)[-1][world.ask]
    witnesses = []
    for i in range(len(world.events)-1):
        try:
            alt = trace(adjacent_swap(world, i))[-1][world.ask]
        except ValueError:
            continue
        if alt != answer:
            witnesses.append(i)
    return tuple(witnesses)


def shared_swaps(worlds):
    """At least the same chronologically material swap must work in both siblings."""
    if type(worlds) is not tuple or len(worlds)!=2:
        raise ValueError("Expected two worlds")
    return tuple(sorted(set(changing_swaps(worlds[0])) & set(changing_swaps(worlds[1]))))


def admissible(world):
    """Every event and both openings matter; a valid reorder must alter the answer."""
    if not 2 <= len(world.events) <= 6 or not any(e.kind == "half" for e in world.events):
        return False
    try:
        answer = trace(world)[-1][world.ask]
        if answer <= 0 or any(str(answer) in str(k) for k in facts(world) if k is not None):
            return False
        for i in range(len(world.events)):
            if trace(replace(world, events=world.events[:i]+world.events[i+1:]))[-1][world.ask] == answer:
                return False
        for i in (0, 1):
            initial = list(world.opening)
            initial[i] += 4  # Two halvings can consume a one-ticket perturbation by rounding.
            if trace(replace(world, opening=tuple(initial)))[-1][world.ask] == answer:
                return False
        return bool(changing_swaps(world))
    except ValueError:
        return False


# Canonical split grouping is deliberately stronger than sequence equivalence:
# remove order, collapse semantically identical additions/subtractions, strip
# all quantities/question/actors/locale, canonicalize global actor swap.
NORMAL = {"new": "+", "audit+": "+", "close": "-", "audit-": "-", "send": ">", "half": "%"}


def canonical_shape(dirs):
    return min(tuple(sorted(dirs)), tuple(sorted((k, 1-src) for k, src in dirs)))


def shape(world):
    return canonical_shape(tuple((NORMAL[e.kind], e.src) for e in world.events))


def shape_digest(dirs):
    return digest(SPLIT_KEY, dirs)


def family(world):
    return shape_digest(shape(world))


def possibly_order_sensitive(dirs):
    # For arithmetic state transfers to interact in time, a half transfer's
    # source count must be affected by some other event. Structurally only;
    # actual amounts, prefix validity, queried account and pair checked later.
    return any(k == "%" and (j == ">" or (j == "%" and t != s) or (j in ("+", "-") and t == s))
               for k, s in dirs for j, t in dirs)


@lru_cache(maxsize=5)
def qa_shapes(length):
    """Select held-out abstract multisets, stratified by event count.
    A pure modulo-hash split happened to yield no 2-step held-out family;
    stratification guarantees at least one held-out feasible family per size."""
    if not integer(length, 2, 6):
        raise ValueError("Unsupported multiset length")
    dirs = tuple(product(("+", "-", ">", "%"), range(2)))
    eligible = {canonical_shape(multiset)
                for multiset in combinations_with_replacement(dirs, length)
                if possibly_order_sensitive(multiset)}
    # Total order including digest tie breaker; no seed, locale or quantity.
    ranked = sorted(eligible, key=lambda group:(shape_digest(group), group))
    return frozenset(ranked[:max(1,len(ranked)//8)])


def partition(world):
    return "qa_only" if shape(world) in qa_shapes(len(world.events)) else "train"


def change(world, slot, value):
    if slot < 2:
        v = list(world.opening)
        v[slot] = value
        return replace(world, opening=tuple(v))
    ev = list(world.events)
    ev[slot-2] = replace(ev[slot-2], count=value)
    return replace(world, events=tuple(ev))


def facts(world):
    return (*world.opening, *(e.count for e in world.events))


def world_key(world):
    return [world.opening, [(e.kind, e.src, e.count) for e in world.events], world.ask]


def candidate(seed, index, trial, split):
    rng = random.Random(int(digest(RECIPE, seed, index, trial), 16))
    steps = 2 + index % 5
    halfway = rng.randrange(steps)
    ev = []
    for i in range(steps):
        kind = "half" if i == halfway else rng.choice(KINDS)
        ev.append(Event(kind, rng.randrange(2), None if kind == "half" else rng.randrange(2, 20)))
    world = World((rng.randrange(17, 81), rng.randrange(17, 81)), tuple(ev), rng.randrange(2))
    if partition(world) != split or not admissible(world):
        return None
    choices = [(s, k) for s, k in enumerate(facts(world)) if k is not None]
    rng.shuffle(choices)
    for slot, old in choices:
        n = old + rng.choice((-4, -3, -2, -1, 1, 2, 3, 4))
        if n <= 0 or len(str(old)) != len(str(n)):
            continue
        alternate = change(world, slot, n)
        if admissible(alternate) and trace(world)[-1][world.ask] != trace(alternate)[-1][world.ask] and shared_swaps((world, alternate)):
            # Random order independent of the direction of answer change.
            pair = (world, alternate) if rng.getrandbits(1) else (alternate, world)
            a, b = rng.sample(range(4), 2)
            return pair, (a, b), rng.randrange(2)
    return None

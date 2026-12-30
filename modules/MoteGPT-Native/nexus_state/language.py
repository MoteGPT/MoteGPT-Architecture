"""Rendering plus independent natural-language replay using physical ticket identities."""
import re
from .scenarios import NAMES, MAX_STOCK

QUESTION = {
    "en": ('How many open tickets does team {name} have now? Apply the updates in the listed order. Give just the number.',
           'What is the final number of open tickets assigned to team {name}? Apply the updates in the listed order. Answer with one integer.'),
    "ru": ('Сколько открытых заявок теперь у команды «{name}»? Учитывай события в указанном порядке. Ответь одним числом.',
           'Сколько открытых заявок в итоге числится за командой «{name}»? Учитывай события в указанном порядке. Укажи только число.'),
}
OPEN = {
    "en": ('Open tickets at the start: team {a} had {x}; team {b} had {y}.',
           'At the beginning, the open ticket counts were {x} for team {a} and {y} for team {b}.'),
    "ru": ('Открытые заявки в начале: у команды «{a}» — {x}, у команды «{b}» — {y}.',
           'В начале за командой «{a}» числилось открытых заявок: {x}; за командой «{b}»: {y}.'),
}
TEXT = {
    "en": {
        "new": 'New tickets assigned to team {s}: {n}.',
        "close": 'Tickets closed by team {s}: {n}.',
        "audit+": 'An audit added previously unrecorded tickets to the open count for team {s}: {n}.',
        "audit-": 'An audit removed duplicate entries from the open count for team {s}: {n}.',
        "send": 'Team {s} reassigned tickets to team {d}: {n}.',
        "half": 'Team {s} reassigned half its current open tickets to team {d}, rounding down the number moved.',
    },
    "ru": {
        "new": 'Команде «{s}» назначили новые заявки: {n} шт.',
        "close": 'Команда «{s}» закрыла заявки: {n} шт.',
        "audit+": 'При проверке нашли ранее неучтённые открытые заявки команды «{s}» и добавили их в учёт: {n} шт.',
        "audit-": 'Проверка исключила из открытых заявок команды «{s}» дубликаты: {n} шт.',
        "send": 'Команда «{s}» передала команде «{d}» заявки: {n} шт.',
        "half": 'Команда «{s}» передала команде «{d}» половину своих открытых заявок. При нечётном количестве лишняя заявка осталась у отправителя.',
    },
}


def render(w, lang, names, style):
    a, b = names
    pieces = [OPEN[lang][style].format(a=a, b=b, x=w.opening[0], y=w.opening[1])]
    for e in w.events:
        pieces.append(TEXT[lang][e.kind].format(s=names[e.src], d=names[1-e.src], n=e.count))
    return "\n".join(pieces), QUESTION[lang][style].format(name=names[w.ask])


# These regex grammars are deliberately hand-authored, not compiled from renderer
# templates or Event objects: incorrect role/amount semantics must be caught.
OPEN_RE = {
    "en": (r"Open tickets at the start: team (?P<a>\w+) had (?P<x>\d+); team (?P<b>\w+) had (?P<y>\d+)\.",
           r"At the beginning, the open ticket counts were (?P<x>\d+) for team (?P<a>\w+) and (?P<y>\d+) for team (?P<b>\w+)\."),
    "ru": (r"Открытые заявки в начале: у команды «(?P<a>\w+)» — (?P<x>\d+), у команды «(?P<b>\w+)» — (?P<y>\d+)\.",
           r"В начале за командой «(?P<a>\w+)» числилось открытых заявок: (?P<x>\d+); за командой «(?P<b>\w+)»: (?P<y>\d+)\."),
}
Q_RE = {
    "en": (r"How many open tickets does team (\w+) have now\? Apply the updates in the listed order\. Give just the number\.",
           r"What is the final number of open tickets assigned to team (\w+)\? Apply the updates in the listed order\. Answer with one integer\."),
    "ru": (r"Сколько открытых заявок теперь у команды «(\w+)»\? Учитывай события в указанном порядке\. Ответь одним числом\.",
           r"Сколько открытых заявок в итоге числится за командой «(\w+)»\? Учитывай события в указанном порядке\. Укажи только число\."),
}
OPS_RE = {
    "en": (
        ("add", r"New tickets assigned to team (\w+): (\d+)\."),
        ("add", r"An audit added previously unrecorded tickets to the open count for team (\w+): (\d+)\."),
        ("pop", r"Tickets closed by team (\w+): (\d+)\."),
        ("pop", r"An audit removed duplicate entries from the open count for team (\w+): (\d+)\."),
        ("transfer", r"Team (\w+) reassigned tickets to team (\w+): (\d+)\."),
        ("deal", r"Team (\w+) reassigned half its current open tickets to team (\w+), rounding down the number moved\."),
    ),
    "ru": (
        ("add", r"Команде «(\w+)» назначили новые заявки: (\d+) шт\."),
        ("add", r"При проверке нашли ранее неучтённые открытые заявки команды «(\w+)» и добавили их в учёт: (\d+) шт\."),
        ("pop", r"Команда «(\w+)» закрыла заявки: (\d+) шт\."),
        ("pop", r"Проверка исключила из открытых заявок команды «(\w+)» дубликаты: (\d+) шт\."),
        ("transfer", r"Команда «(\w+)» передала команде «(\w+)» заявки: (\d+) шт\."),
        ("deal", r"Команда «(\w+)» передала команде «(\w+)» половину своих открытых заявок\. При нечётном количестве лишняя заявка осталась у отправителя\."),
    ),
}


def matched(patterns, line):
    for p in patterns:
        m = re.fullmatch(p, line)
        if m is not None:
            return m
    raise ValueError("Text did not match the ticket grammar")


def amount(s, low=1):
    if not 1 <= len(s) <= 3 or not re.fullmatch(r"0|[1-9][0-9]*", s) or not low <= int(s) <= MAX_STOCK:
        raise ValueError("Invalid visible count")
    return int(s)


def replay_text(context, question, lang, split):
    """Solve ONLY from rendered strings, using discrete ticket objects rather than balance formulas.
    Returns the answer and count snapshots for cross-checking each aggregate VM prefix."""
    if lang not in Q_RE or split not in NAMES or not isinstance(context,str) or len(context) > 4000 or not isinstance(question,str) or len(question) > 300:
        raise ValueError("Invalid ticket text")
    lines = context.split("\n")
    if not 3 <= len(lines) <= 7:
        raise ValueError("Expected 2–6 recorded events")
    m = matched(OPEN_RE[lang], lines[0])
    names = (m["a"], m["b"])
    if names[0] == names[1] or not set(names) <= set(NAMES[split][lang]):
        raise ValueError("Unknown or repeated account")
    x, y = amount(m["x"], 0), amount(m["y"], 0)
    # List items have unique IDs. To move half, deal every second ticket, preserving the odd leftover.
    boxes = {names[0]: list(range(x)), names[1]: list(range(x,x+y))}
    serial = x+y
    def state():
        return tuple(len(boxes[n]) for n in names)
    snapshots = [state()]
    for line in lines[1:]:
        for op, pattern in OPS_RE[lang]:
            m = re.fullmatch(pattern, line)
            if m:
                break
        else:
            raise ValueError("Invalid ticket event text")
        s = m[1]
        if s not in boxes:
            raise ValueError("Missing source account")
        if op in ("add", "pop"):
            n = amount(m[2])
            if op == "add":
                boxes[s].extend(range(serial, serial+n))
                serial += n
            else:
                if n > len(boxes[s]):
                    raise ValueError("Removed nonexistent ticket")
                del boxes[s][-n:]
        else:
            d = m[2]
            if d not in boxes or s == d:
                raise ValueError("Invalid receiving account")
            before = set(boxes[s]) | set(boxes[d])
            if op == "deal":
                parcel = boxes[s][1::2]
                boxes[s] = boxes[s][::2]
                if not parcel:
                    raise ValueError("Empty ticket parcel")
            else:
                n = amount(m[3])
                if n > len(boxes[s]):
                    raise ValueError("Sent nonexistent ticket")
                parcel = [boxes[s].pop() for _ in range(n)]
            boxes[d].extend(parcel)
            if before != (set(boxes[s]) | set(boxes[d])) or set(boxes[s]) & set(boxes[d]):
                raise ValueError("Transfer did not conserve individual tickets")
        if max(state()) > MAX_STOCK:
            raise ValueError("Too many tickets")
        snapshots.append(state())
    name = matched(Q_RE[lang], question)[1]
    if name not in boxes:
        raise ValueError("Question names unknown team")
    return str(len(boxes[name])), tuple(snapshots)

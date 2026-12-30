"""Opt-in routing. Learned ordering is separate from restricted arithmetic."""

import ast, re
from .assist import calculation, WORDS, CALL, SUFFIX
from .expressions import expression, Unsupported
from .ranker import load, order
from .span_reader import Index, load as load_reader

PREFIX = WORDS | set(
    "программы программа одним числом числа покажи запиши код фрагмент консоль экране give write just number below this on code value only following evaluate printed an integer the".split()
)


PREFIX.update(
    "помоги разобраться увижу терминале после запуска я отобразится консоли экран при запуске покажет программа what will see terminal when run this script".split()
)


def substitute(q):
    # One literal integer list and a single use in print. Never compile or run it.
    if q.count("\n") + q.count(";") != 1:
        return
    first, last = re.split("[;\n]", q)
    match = re.fullmatch(r"\s*([a-zA-Z]\w{0,30})\s*=\s*(\[[\d,+\- ]+\])\s*", first)
    if not match or not last.strip().startswith("print("):
        return
    name, values = match.groups()
    if name in (
        "print",
        "min",
        "max",
        "len",
        "sorted",
        "sum",
        "range",
        "abs",
    ) or re.search(r"""['"#]""", last):
        return
    try:
        nums = ast.literal_eval(values)
        if (
            type(nums) != list
            or len(nums) > 64
            or any(type(v) != int or abs(v) > 10**12 for v in nums)
        ):
            return
        result, count = re.subn(r"\b" + re.escape(name) + r"\b", values, last)
        if count == 1:
            return result.strip()
    except (SyntaxError, ValueError, RecursionError):
        return


def source(question):
    if not 0 < len(question) <= 620 or not question.isprintable():
        return
    match = CALL.search(question)
    if not match:
        return
    prefix = question[: match.start()]
    if prefix and (
        not re.fullmatch(r"[\w.,:? ]+", prefix)
        or set(re.findall(r"\w+", prefix.casefold())) - PREFIX
    ):
        return
    end = question.rfind(")")
    if end < match.end() or not SUFFIX.fullmatch(question[end + 1 :]):
        return
    return question[match.start() : end + 1]


def layout(s):
    try:
        node = ast.parse(s, mode="eval").body

        def call(x, name):
            return (
                isinstance(x, ast.Call)
                and not x.keywords
                and isinstance(x.func, ast.Name)
                and x.func.id == name
            )

        if call(node, "print") and len(node.args) == 1:
            node = node.args[0]
        idx = None
        if isinstance(node, ast.Subscript):
            idx = ast.literal_eval(node.slice)
            if type(idx) != int:
                return
            node = node.value
        name = next((k for k in ("min", "max", "sorted") if call(node, k)), None)
        if not name or idx is not None and name != "sorted":
            return
        args = [ast.literal_eval(a) for a in node.args]
        if len(args) == 1 and type(args[0]) in (list, tuple):
            nums = list(args[0])
        elif len(args) > 1 and name != "sorted":
            nums = args
        else:
            return
        if not 1 <= len(nums) <= 64 or any(
            type(v) != int or abs(v) > 10**12 for v in nums
        ):
            return
        if idx is not None and not -len(nums) <= idx < len(nums):
            return
        return nums, {"min": 0, "max": -1, "sorted": idx}[name]
    except (SyntaxError, TypeError, ValueError, RecursionError, OverflowError):
        return


class Experts:
    def __init__(self):
        self.reader = None
        self.rank = None
        self.index = None

    def compute(self, q):
        if len(q) > 620:
            return None
        # Accept a single expression on a separate line after a question.
        if q.count("\n") == 1 and q.partition("\n")[0].strip().endswith(
            (":", ".", "?")
        ):
            q = q.replace("\n", " ")
        s = source(substitute(q) or q)
        if s:
            form = layout(s)
            if form:
                if self.rank is None:
                    self.rank = load()
                nums, idx = form
                ordered = order(self.rank, nums)
                if ordered is not None:
                    return "Нейросеть · порядок", str(
                        ordered if idx is None else ordered[idx]
                    )
            try:
                return "Вычисление", expression(s)
            except Unsupported:
                return None
        value = calculation(q)
        if value is not None:
            return "Вычисление", value

    def lookup(self, text, q):
        if self.index is None or self.index.text is not text:
            self.index = Index(text)
        if self.reader is None:
            self.reader = load_reader()
        return self.index.read(self.reader, q)

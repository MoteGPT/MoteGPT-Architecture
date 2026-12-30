"""Conservative optional routing. Plain generation never calls these tools."""
import re
from .expressions import Unsupported,expression

CALL=re.compile(r'(?<![\w.])(?:print|sum|abs|len|min|max|sorted|range)\s*\(')
WORDS=set('''python 3 что какое какой каков чему будет получится даст напиши укажи
выведи выведет вывод итог значение результат вернёт вернет выражения равно результата
напечатает вычисли только кода при вычислении в what is the of output result
does print return calculate by printed'''.split())
SUFFIX=re.compile(r'(?:[.?!,\s]|в python|только число|только ответ|напиши число|ответь числом|in python|just the number)*',re.I)
ARITHMETIC=re.compile(
    r'(?:(?:сколько будет|вычисли|чему равно|посчитай|what is|calculate)\s+)?'
    r'(-?\d{1,12})\s*(плюс|минус|умножить на|plus|minus|times|[+*×−-])\s*(-?\d{1,12})[?.!]*',re.I)

def calculation(question):
    if not 0<len(question)<=620 or not question.isprintable():return None
    trimmed=question.strip()
    if not trimmed:return None
    pair=ARITHMETIC.fullmatch(trimmed)
    if pair:
        left,word,right=pair.groups()
        op=word.casefold()
        symbol='+' if op in ('+','плюс','plus') else '-' if op in ('-','−','минус','minus') else '*'
        try:
            return expression(f'{int(left)}{symbol}{int(right)}')
        except Unsupported:
            return None
    match=CALL.search(trimmed)
    if not match:return None
    prefix=trimmed[:match.start()]
    if prefix and (not re.fullmatch(r'[\w.,:? ]+',prefix) or
                   set(re.findall(r'\w+',prefix.casefold()))-WORDS):return None
    end=trimmed.rfind(')')
    if end<match.end() or not SUFFIX.fullmatch(trimmed[end+1:]):return None
    source=trimmed[match.start():end+1]
    try:
        return expression(source)
    except Unsupported:
        return None
